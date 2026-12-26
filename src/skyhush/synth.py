"""Seeded synthetic audio: rotor-like sounds and the machines most often confused with them.

These signals exist to test the pipeline and to run the demo without a download. They are a
cartoon of the physics (blade-pass harmonics, engine firing pulses, coloured noise), so a score
on them says that the code works and says nothing about real drones.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from skyhush.audio import SAMPLE_RATE, FloatArray, mix_at_snr, rms

Rng = np.random.Generator


def _normalise(x: np.ndarray, level: float = 0.1) -> FloatArray:
    y = np.asarray(x, dtype=np.float32)
    return (y * (level / rms(y))).astype(np.float32)


def _coloured_noise(rng: Rng, n: int, exponent: float) -> np.ndarray:
    """Noise with a 1/f^exponent power spectrum (0 white, 1 pink, 2 brown)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    freqs[0] = freqs[1]
    return np.fft.irfft(spectrum * np.maximum(freqs, 20.0) ** (-exponent / 2), n)


def _slow_walk(rng: Rng, n: int, *, rate_hz: float, depth: float) -> np.ndarray:
    """Smooth random modulation around 1.0, used for speed drift and gusts."""
    knots = max(4, int(n / SAMPLE_RATE * rate_hz) + 2)
    values = rng.standard_normal(knots)
    x = np.linspace(0, knots - 1, n)
    return 1.0 + depth * np.interp(x, np.arange(knots), values)


def _harmonics(
    rng: Rng, f0: np.ndarray, *, count: int, decay: float, jitter: float = 0.3
) -> np.ndarray:
    """Sum of harmonics of a time-varying fundamental, silent above Nyquist."""
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    out = np.zeros_like(phase)
    for k in range(1, count + 1):
        amp = k**-decay * float(np.exp(jitter * rng.standard_normal()))
        audible = f0 * k < SAMPLE_RATE / 2 * 0.95
        out += amp * audible * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    return out


def _lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    sos = butter(2, cutoff_hz, btype="low", fs=SAMPLE_RATE, output="sos")
    return np.asarray(sosfilt(sos, x))


def drone(rng: Rng, n: int) -> FloatArray:
    """Four slightly detuned two-blade rotors, motor whine and prop wash, dulled by distance."""
    base = rng.uniform(110, 260)
    out = np.zeros(n)
    for _ in range(4):
        speed = base * rng.uniform(0.94, 1.06) * _slow_walk(rng, n, rate_hz=3, depth=0.015)
        out += _harmonics(rng, speed, count=28, decay=0.9)
    whine = _harmonics(
        rng, base * 7 * _slow_walk(rng, n, rate_hz=3, depth=0.01), count=3, decay=1.0
    )
    wash = _coloured_noise(rng, n, 0.6)
    mix = out / np.std(out) + 0.25 * whine / np.std(whine) + 0.35 * wash / np.std(wash)
    # Air absorbs high frequencies first, so a distant drone sounds duller.
    return _normalise(_lowpass(mix, rng.uniform(1800, 7000)))


def _engine(
    rng: Rng, n: int, *, firing_hz: np.ndarray, rough: float, cutoff_hz: float
) -> FloatArray:
    tone = _harmonics(rng, firing_hz, count=40, decay=0.8, jitter=0.5)
    # Combustion noise is gated by the firing cycle; that amplitude modulation is the "putt".
    cycle = 0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(firing_hz) / SAMPLE_RATE)
    hiss = _coloured_noise(rng, n, 0.8) * cycle**3
    return _normalise(_lowpass(tone / np.std(tone) + rough * hiss / np.std(hiss), cutoff_hz))


def motorcycle(rng: Rng, n: int) -> FloatArray:
    """Low firing rate that climbs and drops through gear changes."""
    t = np.arange(n) / SAMPLE_RATE
    gear_s = rng.uniform(1.5, 3.5)
    sweep = ((t + rng.uniform(0, gear_s)) % gear_s) / gear_s
    f0 = rng.uniform(35, 60) * (1 + rng.uniform(0.6, 1.4) * sweep)
    return _engine(rng, n, firing_hz=f0, rough=0.8, cutoff_hz=3500)


def generator(rng: Rng, n: int) -> FloatArray:
    """Governed engine: 25 Hz firing rate and mains hum, both very steady."""
    engine = _engine(rng, n, firing_hz=np.full(n, 25.0), rough=1.0, cutoff_hz=2500)
    hum = _harmonics(rng, np.full(n, 50.0), count=12, decay=0.7)
    return _normalise(engine / rms(engine) + 0.5 * hum / np.std(hum))


def lawnmower(rng: Rng, n: int) -> FloatArray:
    """Engine near 3000 rpm plus a blade tone, the closest cartoon to a rotor."""
    drift = _slow_walk(rng, n, rate_hz=1.5, depth=0.02)
    engine = _engine(rng, n, firing_hz=rng.uniform(22, 28) * drift, rough=1.4, cutoff_hz=5000)
    blade = _harmonics(rng, rng.uniform(90, 110) * drift, count=10, decay=1.1)
    return _normalise(engine / rms(engine) + 0.6 * blade / np.std(blade))


def wind(rng: Rng, n: int) -> FloatArray:
    gusts = np.clip(_slow_walk(rng, n, rate_hz=1.2, depth=0.5), 0.1, None)
    return _normalise(_coloured_noise(rng, n, 2.0) * gusts)


def ambience(rng: Rng, n: int) -> FloatArray:
    """Neutral outdoor bed: noise between white and brown with slow level changes."""
    bed = _coloured_noise(rng, n, rng.uniform(0.7, 1.5))
    return _normalise(bed * np.clip(_slow_walk(rng, n, rate_hz=0.5, depth=0.2), 0.3, None))


GENERATORS: dict[str, Callable[[Rng, int], FloatArray]] = {
    "drone": drone,
    "motorcycle": motorcycle,
    "generator": generator,
    "lawnmower": lawnmower,
    "wind": wind,
    "ambience": ambience,
}


@dataclass(frozen=True)
class SynthClip:
    category: str
    audio: FloatArray
    snr_db: float | None


def make_clip(rng: Rng, category: str, seconds: float) -> SynthClip:
    """One recording: the named source over a fresh ambience bed at a random SNR."""
    n = int(seconds * SAMPLE_RATE)
    source = GENERATORS[category](rng, n)
    if category == "ambience":
        return SynthClip(category, source, None)
    snr = float(rng.uniform(0, 20))
    return SynthClip(category, mix_at_snr(source, ambience(rng, n), snr), snr)
