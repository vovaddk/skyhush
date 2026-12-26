"""Training of the baseline and the CNN, calibration, threshold choice and ONNX export."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import onnx
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from skyhush.audio import WINDOW, FloatArray, frame
from skyhush.detector import GateConfig, ModelCard, OnnxModel
from skyhush.features import LogMel
from skyhush.manifest import Recording, check_no_leakage, read_manifest
from skyhush.metrics import average_precision, threshold_for_rate
from skyhush.models import DeployedModel, DroneCNN, summary_features
from skyhush.store import AudioStore, MixConfig, WindowSampler

Scorer = Callable[[FloatArray], FloatArray]
SHORT_CLIP_WINDOWS = 20


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    steps: int = 1200
    batch: int = 64
    width: int = 16
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    eval_every: int = 100
    val_windows: int = 1500
    baseline_windows: int = 6000
    target_per_hour: float = 1.0
    threads: int = 6
    mix: MixConfig = field(default_factory=MixConfig)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002 - scikit-learn falls back to the global generator
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def score(scorer: Scorer, windows: FloatArray, *, batch: int = 256) -> FloatArray:
    if not len(windows):
        return np.zeros(0, dtype=np.float32)
    parts = [scorer(windows[i : i + batch]) for i in range(0, len(windows), batch)]
    return np.concatenate(parts)


def score_recordings(scorer: Scorer, store: AudioStore) -> list[np.ndarray]:
    """Window scores of every recording, in store order."""
    return [score(scorer, frame(store.audio(i))) for i in range(len(store))]


def negative_streams(store: AudioStore, scores: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    """Scores of every drone-free recording, by category, in recording order.

    Clips shorter than about ten seconds are joined into one stream per category. On their own
    they would end before the gate can open and would quietly lower the false-alarm rate.
    """
    streams: dict[str, list[np.ndarray]] = {}
    short: dict[str, list[np.ndarray]] = {}
    for i in store.indices(0):
        logits = scores[i]
        bucket = streams if len(logits) >= SHORT_CLIP_WINDOWS else short
        bucket.setdefault(store.rows[i].category, []).append(logits)
    for category, parts in short.items():
        streams.setdefault(category, []).append(np.concatenate(parts))
    return streams


def _augment(log_mel: Tensor, generator: torch.Generator) -> Tensor:
    """Random spectral tilt (a different microphone) and one time and one frequency mask."""
    n, _, mels, frames = log_mel.shape
    tilt = torch.randn(n, 1, 1, 1, generator=generator) * 0.8
    out = log_mel + tilt * torch.linspace(-1, 1, mels).view(1, 1, mels, 1)
    for size, limit, shape in ((mels, 10, (n, 1, mels, 1)), (frames, 10, (n, 1, 1, frames))):
        start = torch.randint(0, size, (n, 1), generator=generator)
        width = torch.randint(0, limit + 1, (n, 1), generator=generator)
        position = torch.arange(size).unsqueeze(0)
        masked = (position >= start) & (position < start + width)
        out = out.masked_fill(masked.view(shape), 0.0)
    return out


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Slope and offset that turn raw scores into log-odds on validation audio."""
    model = LogisticRegression(alpha=1e-3).fit(logits.reshape(-1, 1), labels.astype(int))
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        raise RuntimeError("validation scores are not better than chance; refusing to calibrate")
    return slope, float(model.intercept_[0])


@dataclass(frozen=True)
class Baseline:
    """Logistic regression on band statistics, folded into one weight vector."""

    weights: FloatArray
    bias: float

    def __call__(self, windows: FloatArray) -> FloatArray:
        with torch.inference_mode():
            x = summary_features(_FRONTEND(torch.from_numpy(windows))).numpy()
        return (x @ self.weights + self.bias).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, weights=self.weights, bias=self.bias)

    @classmethod
    def load(cls, path: Path) -> "Baseline":
        with np.load(path) as raw:
            return cls(raw["weights"], float(raw["bias"]))


_FRONTEND = LogMel().eval()


def _fit_baseline(
    train: AudioStore, val_x: FloatArray, val_y: FloatArray, config: TrainConfig
) -> Baseline:
    windows, labels = WindowSampler(train, config.mix, config.seed + 1).draw(
        config.baseline_windows
    )
    with torch.inference_mode():
        x = torch.cat(
            [summary_features(_FRONTEND(b)) for b in torch.from_numpy(windows).split(256)]
        )
    scaler = StandardScaler().fit(x.numpy())
    model = LogisticRegression(alpha=10.0, max_iter=2000).fit(
        scaler.transform(x.numpy()), labels.astype(int)
    )
    weights = model.coef_[0] / scaler.scale_
    bias = float(model.intercept_[0]) - float(weights @ scaler.mean_)
    raw = Baseline(weights.astype(np.float32), bias)
    slope, offset = fit_platt(score(raw, val_x), val_y)
    return Baseline((weights * slope).astype(np.float32), bias * slope + offset)


def _fit_cnn(
    train: AudioStore, val_x: FloatArray, val_y: FloatArray, config: TrainConfig
) -> tuple[DroneCNN, list[dict[str, float]]]:
    cnn = DroneCNN(config.width)
    optimiser = torch.optim.AdamW(
        cnn.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=config.learning_rate, total_steps=config.steps
    )
    loss_fn = nn.BCEWithLogitsLoss()
    sampler = WindowSampler(train, config.mix, config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    best_ap, best_state = -1.0, {k: v.clone() for k, v in cnn.state_dict().items()}
    history: list[dict[str, float]] = []
    running = 0.0
    for step in range(1, config.steps + 1):
        cnn.train()
        windows, labels = sampler.draw(config.batch)
        with torch.no_grad():
            image = _augment(_FRONTEND(torch.from_numpy(windows)), generator)
        loss = loss_fn(cnn(image), torch.from_numpy(labels))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        running += float(loss.detach())
        if step % config.eval_every == 0 or step == config.steps:
            ap = average_precision(val_y, score(torch_scorer(cnn), val_x))
            since = (step - 1) % config.eval_every + 1
            history.append({"step": step, "loss": running / since, "val_ap": ap})
            print(f"step {step:5d}  loss {running / since:.4f}  val AP {ap:.4f}", flush=True)
            running = 0.0
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.clone() for k, v in cnn.state_dict().items()}
    cnn.load_state_dict(best_state)
    return cnn.eval(), history


def torch_scorer(cnn: DroneCNN) -> Scorer:
    def run(windows: FloatArray) -> FloatArray:
        cnn.eval()
        with torch.inference_mode():
            return cnn(_FRONTEND(torch.from_numpy(windows))).numpy()

    return run


def export_onnx(model: DeployedModel, path: Path) -> None:
    """One self-contained file with a dynamic batch dimension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(
        model.eval(),
        (torch.zeros(2, WINDOW),),
        input_names=["wave"],
        output_names=["logit"],
        dynamic_shapes={"wave": {0: torch.export.Dim("batch")}},
        dynamo=True,
        verbose=False,
    )
    if program is None:
        raise RuntimeError("ONNX export returned nothing")
    program.save(str(path), external_data=False)
    strip_debug_info(path)


def strip_debug_info(path: Path) -> None:
    """Drop the exporter's stack traces: they hold absolute paths of the training machine."""
    proto = onnx.load(str(path))
    for node in proto.graph.node:
        del node.metadata_props[:]
    onnx.save(proto, str(path))


def _describe(rows: list[Recording]) -> tuple[str, bool]:
    synthetic = all(r.synthetic for r in rows)
    sources = ", ".join(sorted({r.source for r in rows if r.split == "train"}))
    return ("synthetic audio only" if synthetic else sources), synthetic


def train(manifest: Path, out: Path, config: TrainConfig) -> ModelCard:
    started = time.perf_counter()
    torch.set_num_threads(config.threads)
    seed_everything(config.seed)
    rows = read_manifest(manifest)
    check_no_leakage(rows)
    out.mkdir(parents=True, exist_ok=True)
    train_store = AudioStore(manifest.parent, rows, "train")
    val_store = AudioStore(manifest.parent, rows, "val")
    # One fixed validation draw, used for model selection and for calibration.
    val_x, val_y = WindowSampler(val_store, config.mix, 10_000).draw(config.val_windows)

    baseline = _fit_baseline(train_store, val_x, val_y, config)
    baseline.save(out / "baseline.npz")
    cnn, history = _fit_cnn(train_store, val_x, val_y, config)
    slope, offset = fit_platt(score(torch_scorer(cnn), val_x), val_y)
    deployed = DeployedModel(cnn, slope=slope, offset=offset)
    torch.save(deployed.state_dict(), out / "model.pt")
    export_onnx(deployed, out / "model.onnx")

    exported = OnnxModel(out / "model.onnx", threads=config.threads)
    streams = [
        s
        for group in negative_streams(val_store, score_recordings(exported, val_store)).values()
        for s in group
    ]
    trained_on, synthetic = _describe(rows)
    card = ModelCard(
        name=f"skyhush-cnn-{'synthetic' if synthetic else 'field'}-seed{config.seed}",
        trained_on=trained_on,
        synthetic=synthetic,
        gate=GateConfig.at(threshold_for_rate(streams, config.target_per_hour)),
    )
    card.save(out / "model.onnx")
    summary = {
        "config": asdict(config),
        "parameters": sum(p.numel() for p in cnn.parameters()),
        "calibration": {"slope": slope, "offset": offset},
        "history": history,
        "torch": torch.__version__,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return card
