import json
from pathlib import Path

import numpy as np
import pytest
import torch

from skyhush.audio import SAMPLE_RATE, WINDOW
from skyhush.detector import ModelCard, OnnxModel
from skyhush.evaluate import evaluate
from skyhush.features import N_FRAMES, N_MELS, LogMel, mel_filterbank
from skyhush.models import DeployedModel, DroneCNN
from skyhush.report import markdown
from skyhush.synth import GENERATORS
from skyhush.training import Baseline, TrainConfig, train


def realistic_windows() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.stack([make(rng, WINDOW) for make in GENERATORS.values()])


def test_filterbank_has_no_empty_or_broken_bands() -> None:
    bank = mel_filterbank()
    assert bank.shape[0] == N_MELS
    np.testing.assert_allclose(bank.sum(axis=1), 1.0)
    assert (np.diff(bank.argmax(axis=1)) >= 0).all()


def test_front_end_matches_a_reference_fft() -> None:
    wave = realistic_windows()[:1]
    x = wave[0].astype(np.float64)
    x = (x - x.mean()) / x.std()
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)
    frames = np.stack([x[s : s + 1024] * hann for s in range(0, WINDOW - 1023, 256)])
    power = np.abs(np.fft.rfft(frames)) ** 2 / 1024
    expected = np.log(mel_filterbank() @ power.T + 1e-6)
    expected -= expected.mean()
    actual = LogMel()(torch.from_numpy(wave))[0, 0].numpy()
    assert actual.shape == (N_MELS, N_FRAMES)
    np.testing.assert_allclose(actual, expected, atol=2e-2)


def test_microphone_gain_does_not_change_the_features() -> None:
    wave = torch.from_numpy(realistic_windows())
    torch.testing.assert_close(LogMel()(wave), LogMel()(wave * 0.05), atol=1e-2, rtol=0)


def test_a_tone_lights_up_the_right_band() -> None:
    t = torch.arange(WINDOW) / SAMPLE_RATE
    image = LogMel()(torch.sin(2 * torch.pi * 1000 * t)[None])[0, 0].mean(dim=1)
    centres = mel_filterbank().argmax(axis=1) * SAMPLE_RATE / 1024
    assert centres[int(image.argmax())] == pytest.approx(1000, abs=40)


def test_onnx_matches_pytorch(tiny_run: Path) -> None:
    model = DeployedModel(DroneCNN(width=8))
    model.load_state_dict(torch.load(tiny_run / "model.pt", weights_only=True))
    noise = np.random.default_rng(1).standard_normal((3, WINDOW)).astype(np.float32)
    silence = np.zeros((1, WINDOW), dtype=np.float32)
    windows = np.concatenate([realistic_windows(), noise, noise * 1e-3, silence])
    with torch.inference_mode():
        expected = model.eval()(torch.from_numpy(windows)).numpy()
    onnx = OnnxModel(tiny_run / "model.onnx")
    np.testing.assert_allclose(onnx(windows), expected, atol=1e-3)
    one_by_one = np.concatenate([onnx(w[None]) for w in windows])
    np.testing.assert_allclose(one_by_one, expected, atol=1e-3)


def test_exported_file_does_not_name_the_training_machine(tiny_run: Path) -> None:
    exported = (tiny_run / "model.onnx").read_bytes()
    assert b"stack_trace" not in exported
    assert b"training.py" not in exported and b"features.py" not in exported


def test_same_seed_gives_the_same_model(tiny_manifest: Path, tmp_path: Path) -> None:
    config = TrainConfig(
        steps=24, batch=16, width=4, eval_every=12, val_windows=100, baseline_windows=80, threads=1
    )
    windows = realistic_windows()
    for name in ("a", "b"):
        train(tiny_manifest, tmp_path / name, config)
    a, b = (OnnxModel(tmp_path / n / "model.onnx")(windows) for n in ("a", "b"))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(
        Baseline.load(tmp_path / "a/baseline.npz").weights,
        Baseline.load(tmp_path / "b/baseline.npz").weights,
    )


def test_evaluation_reports_every_promised_number(tiny_manifest: Path, tiny_run: Path) -> None:
    result = evaluate(tiny_manifest, tiny_run)
    assert result["synthetic"] is True
    assert ModelCard.load(tiny_run / "model.onnx").trained_on == "synthetic audio only"
    json.dumps(result, allow_nan=False)
    for model in result["models"].values():
        assert 0 <= model["windows"]["average_precision"] <= 1
        for point in model["operating_points"]:
            assert point["false_alarms"]["low"] <= point["false_alarms"]["per_hour"]
            assert set(point["by_snr"]) == {"-20", "-15", "-10", "-5", "0", "5", "10"}
        hours = sum(c["hours"] for c in model["hard_negatives"].values())
        assert model["operating_points"][0]["noise_only"]["recordings"] > 0
        assert hours == pytest.approx(model["operating_points"][0]["false_alarms"]["hours"])
    assert "synthetic audio" in markdown(result)
