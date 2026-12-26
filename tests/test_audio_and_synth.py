import numpy as np
import pytest

from skyhush.audio import SAMPLE_RATE, WINDOW, frame, mix_at_snr, resample, rms, window_starts
from skyhush.synth import GENERATORS, make_clip


def tone(hz: float, seconds: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.1 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


@pytest.mark.parametrize("snr", [-15.0, 0.0, 12.0])
def test_mix_hits_the_requested_snr(snr: float) -> None:
    rng = np.random.default_rng(0)
    signal = tone(440, 1)
    noise = rng.standard_normal(len(signal)).astype(np.float32) * 0.003
    mixed = mix_at_snr(signal, noise, snr)
    # Peak limiting scales both parts, so recover the common gain from the tone's projection.
    gain = float(mixed @ signal / (signal @ signal))
    residual = mixed / gain - signal
    assert 20 * np.log10(rms(signal) / rms(residual)) == pytest.approx(snr, abs=0.6)


def test_resampling_keeps_low_tones_and_removes_what_would_alias() -> None:
    kept = resample(tone(1000, 1, 44_100), 44_100)
    removed = resample(tone(15_000, 1, 44_100), 44_100)
    assert len(kept) == SAMPLE_RATE
    assert rms(kept) == pytest.approx(rms(tone(1000, 1)), rel=0.02)
    assert rms(removed) < 0.01 * rms(kept)


def test_windows_overlap_by_half_and_drop_the_tail() -> None:
    assert window_starts(WINDOW * 2 + 5) == [0, WINDOW // 2, WINDOW]
    assert frame(np.zeros(WINDOW - 1, dtype=np.float32)).shape == (0, WINDOW)


@pytest.mark.parametrize("category", sorted(GENERATORS))
def test_generators_are_seeded_finite_and_not_clipped(category: str) -> None:
    first = make_clip(np.random.default_rng(5), category, 2).audio
    again = make_clip(np.random.default_rng(5), category, 2).audio
    other = make_clip(np.random.default_rng(6), category, 2).audio
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert np.isfinite(first).all() and np.abs(first).max() <= 1.0
