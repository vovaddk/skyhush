"""Audio primitives shared by training, evaluation and the listening node."""

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
WINDOW_S = 1.0
HOP_S = 0.5
WINDOW = int(SAMPLE_RATE * WINDOW_S)
HOP = int(SAMPLE_RATE * HOP_S)

FloatArray = npt.NDArray[np.float32]
Int16Array = npt.NDArray[np.int16]

_EPS = 1e-12


def resample(x: FloatArray, sr: int) -> FloatArray:
    """Polyphase resampling to SAMPLE_RATE; the built-in FIR low-pass prevents aliasing."""
    if sr == SAMPLE_RATE:
        return x.astype(np.float32, copy=False)
    g = int(np.gcd(sr, SAMPLE_RATE))
    return np.asarray(resample_poly(x, SAMPLE_RATE // g, sr // g), dtype=np.float32)


def load_audio(path: Path, *, channel: int | None = None) -> FloatArray:
    """Read any soundfile-supported file as mono float32 at SAMPLE_RATE."""
    raw, sr = sf.read(path, dtype="float32", always_2d=True)
    data = cast(FloatArray, raw)
    mono = data[:, channel] if channel is not None else data.mean(axis=1)
    return resample(mono.astype(np.float32), int(sr))


def to_int16(x: FloatArray) -> Int16Array:
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def to_float(x: Int16Array) -> FloatArray:
    return x.astype(np.float32) / 32767.0


def save_wav(path: Path, x: FloatArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, to_int16(x), SAMPLE_RATE, subtype="PCM_16")


def rms(x: FloatArray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + _EPS))


def dbfs(x: FloatArray) -> float:
    return 20.0 * float(np.log10(rms(x) + _EPS))


def peak_limit(x: FloatArray, ceiling: float = 0.99) -> FloatArray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return x if peak <= ceiling else (x * (ceiling / peak)).astype(np.float32)


def mix_at_snr(signal: FloatArray, noise: FloatArray, snr_db: float) -> FloatArray:
    """Add `noise` to `signal` so that broadband RMS(signal)/RMS(noise) equals `snr_db`.

    The signal keeps its level and the noise is scaled. `signal` is a whole recording with its own
    background in it, so the true ratio of drone to everything else is lower than the stated SNR.
    It is also broadband: wind at -15 dB leaves most of a drone's band free, an engine does not.
    """
    if signal.shape != noise.shape:
        raise ValueError(f"shape mismatch: {signal.shape} vs {noise.shape}")
    gain = rms(signal) / rms(noise) / 10.0 ** (snr_db / 20.0)
    return peak_limit((signal + noise * gain).astype(np.float32))


def window_starts(n_samples: int, *, window: int = WINDOW, hop: int = HOP) -> list[int]:
    """Start offsets of full windows. A trailing partial window is dropped, never padded."""
    return list(range(0, n_samples - window + 1, hop))


def frame(x: FloatArray, *, window: int = WINDOW, hop: int = HOP) -> FloatArray:
    starts = window_starts(len(x), window=window, hop=hop)
    if not starts:
        return np.zeros((0, window), dtype=np.float32)
    return np.stack([x[s : s + window] for s in starts]).astype(np.float32)
