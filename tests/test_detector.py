from pathlib import Path

import numpy as np
import pytest

from skyhush.audio import HOP, WINDOW, FloatArray, frame
from skyhush.detector import (
    Alarm,
    GateConfig,
    ModelCard,
    OnnxModel,
    StreamingDetector,
    find_alarms,
)

GATE = GateConfig(enter=2.0, exit=1.0, need=3, of=4, release=3)


def test_one_loud_window_does_not_raise_an_alarm() -> None:
    assert find_alarms([-5, -5, 9, -5, -5, -5, 9, -5, -5], GATE) == []


def test_alarm_opens_on_the_third_hit_and_survives_a_short_dip() -> None:
    #         0  1  2  3   4  5   6   7  8   9  10  11
    stream = [0, 3, 0, 3, 3, 3, 0, 0, 1.5, 0, 0, 0, 0]
    assert find_alarms(stream, GATE) == [Alarm(opened=4, closed=11)]


def test_levels_between_exit_and_enter_hold_the_alarm_but_never_open_it() -> None:
    assert find_alarms([1.5] * 20, GATE) == []
    assert find_alarms([3, 3, 3] + [1.5] * 20, GATE) == [Alarm(2, 22)]


def test_gate_needs_fresh_evidence_after_closing() -> None:
    assert len(find_alarms([3, 3, 3, 0, 0, 0, 3, 3], GATE)) == 1


@pytest.mark.parametrize("bad", [{"exit": 3.0}, {"need": 5}, {"need": 0}, {"release": 0}])
def test_impossible_gates_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        GateConfig(**{"enter": 2.0, "exit": 1.0, **bad})  # pyright: ignore[reportArgumentType]


class Loudness:
    """Stand-in for the ONNX model: the logit is the first sample of the window."""

    def __call__(self, windows: FloatArray) -> FloatArray:
        return windows[:, 0]


@pytest.mark.parametrize("chunk", [1000, HOP, WINDOW, 50_000])
def test_streaming_matches_offline_windows_for_any_chunk_size(chunk: int) -> None:
    audio = np.random.default_rng(0).standard_normal(WINDOW * 4 + 123).astype(np.float32)
    detector = StreamingDetector(Loudness(), GATE)  # pyright: ignore[reportArgumentType]
    scores = [s for i in range(0, len(audio), chunk) for s in detector.push(audio[i : i + chunk])]
    np.testing.assert_allclose([s.logit for s in scores], frame(audio)[:, 0])
    assert [s.start_s for s in scores[:3]] == [0.0, 0.5, 1.0]


def test_one_unusable_window_is_reported_and_does_not_block_the_stream() -> None:
    class Strict:
        def __call__(self, windows: FloatArray) -> FloatArray:
            if not np.isfinite(windows).all():
                raise FloatingPointError("bad window")
            return windows[:, 0]

    detector = StreamingDetector(Strict(), GATE)  # pyright: ignore[reportArgumentType]
    audio = np.zeros(WINDOW + 2 * HOP, dtype=np.float32)
    audio[0] = np.nan
    with pytest.raises(FloatingPointError):
        list(detector.push(audio))
    assert len(list(detector.push(np.zeros(HOP, dtype=np.float32)))) == 3


def test_model_card_round_trip(tmp_path: Path) -> None:
    card = ModelCard("m", "synthetic audio only", True, GATE)
    card.save(tmp_path / "model.onnx")
    assert ModelCard.load(tmp_path / "model.onnx") == card


def test_shipped_model_knows_it_is_synthetic() -> None:
    path = Path(__file__).parents[1] / "models" / "synthetic" / "model.onnx"
    assert ModelCard.load(path).synthetic
    assert OnnxModel(path)(np.zeros((1, WINDOW), dtype=np.float32)).shape == (1,)
