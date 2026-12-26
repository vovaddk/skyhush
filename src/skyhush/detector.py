"""Streaming detection: ONNX inference plus a hysteresis gate. NumPy and onnxruntime only."""

import json
import math
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import onnxruntime as ort

from skyhush.audio import HOP, HOP_S, WINDOW, WINDOW_S, FloatArray


@dataclass(frozen=True)
class GateConfig:
    """Open after `need` of the last `of` windows reach `enter`; close after `release` windows
    in a row stay below `exit`. Both levels are calibrated logits."""

    enter: float
    exit: float
    need: int = 3
    of: int = 4
    release: int = 6

    def __post_init__(self) -> None:
        if not 1 <= self.need <= self.of:
            raise ValueError("need must be between 1 and of")
        if self.exit > self.enter:
            raise ValueError("exit must not be above enter")
        if self.release < 1:
            raise ValueError("release must be at least 1")

    @classmethod
    def at(cls, enter: float, *, margin: float = 1.0) -> "GateConfig":
        return cls(enter=enter, exit=enter - margin)


class HysteresisGate:
    """Turns a sequence of window scores into alarm on/off. Evaluation uses this same class."""

    def __init__(self, config: GateConfig) -> None:
        self.config = config
        self.active = False
        self._recent: deque[bool] = deque(maxlen=config.of)
        self._quiet = 0

    def update(self, logit: float) -> Literal["opened", "closed"] | None:
        if not self.active:
            self._recent.append(logit >= self.config.enter)
            if sum(self._recent) >= self.config.need:
                self.active = True
                self._quiet = 0
                return "opened"
            return None
        self._quiet = self._quiet + 1 if logit < self.config.exit else 0
        if self._quiet >= self.config.release:
            self.active = False
            self._recent.clear()
            return "closed"
        return None


@dataclass(frozen=True)
class Alarm:
    """Window indices: `opened` raised the alarm, `closed` ended it (or the stream ended)."""

    opened: int
    closed: int


def find_alarms(logits: Sequence[float] | np.ndarray, config: GateConfig) -> list[Alarm]:
    gate = HysteresisGate(config)
    alarms: list[Alarm] = []
    opened = 0
    for i, logit in enumerate(np.asarray(logits, dtype=np.float64).tolist()):
        change = gate.update(logit)
        if change == "opened":
            opened = i
        elif change == "closed":
            alarms.append(Alarm(opened, i))
    if gate.active:
        alarms.append(Alarm(opened, len(logits) - 1))
    return alarms


def sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


@dataclass(frozen=True)
class ModelCard:
    """Sidecar JSON next to the ONNX file: what the node must know to use the model."""

    name: str
    trained_on: str
    synthetic: bool
    gate: GateConfig

    def save(self, onnx_path: Path) -> None:
        text = json.dumps(asdict(self), indent=2) + "\n"
        onnx_path.with_suffix(".json").write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, onnx_path: Path) -> "ModelCard":
        raw = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(
            name=raw["name"],
            trained_on=raw["trained_on"],
            synthetic=raw["synthetic"],
            gate=GateConfig(**raw["gate"]),
        )


class OnnxModel:
    """Waveform windows in, calibrated logits out."""

    def __init__(self, path: Path, *, threads: int = 1) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, windows: FloatArray) -> FloatArray:
        outputs = cast(list[Any], self._session.run(["logit"], {"wave": windows}))
        logits = np.asarray(outputs[0], dtype=np.float32)
        if not np.isfinite(logits).all():
            # NaN compares false with any threshold, so it would look like "no drone" forever.
            raise FloatingPointError("the model returned a score that is not a number")
        return logits


@dataclass(frozen=True)
class WindowScore:
    start_s: float
    end_s: float
    logit: float
    active: bool
    change: Literal["opened", "closed"] | None

    @property
    def probability(self) -> float:
        return sigmoid(self.logit)


class StreamingDetector:
    """Accepts audio in chunks of any size and scores a window every HOP samples."""

    def __init__(self, model: OnnxModel, gate: GateConfig) -> None:
        self._model = model
        self._gate = HysteresisGate(gate)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._index = 0

    def push(self, chunk: FloatArray) -> Iterator[WindowScore]:
        self._buffer = np.concatenate([self._buffer, chunk.astype(np.float32, copy=False)])
        while len(self._buffer) >= WINDOW:
            window = self._buffer[None, :WINDOW]
            self._buffer = self._buffer[HOP:]  # first, so one bad window cannot block the rest
            logit = float(self._model(window)[0])
            change = self._gate.update(logit)
            start = self._index * HOP_S
            self._index += 1
            yield WindowScore(start, start + WINDOW_S, logit, self._gate.active, change)
