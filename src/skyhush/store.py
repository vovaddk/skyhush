"""Recordings of one split in memory, and the seeded sampler that mixes training windows."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf

from skyhush.audio import (
    SAMPLE_RATE,
    WINDOW,
    FloatArray,
    Int16Array,
    mix_at_snr,
    to_float,
)
from skyhush.manifest import Recording, Split


class AudioStore:
    """Holds int16 audio for one split only, so a sampler cannot reach another split."""

    def __init__(self, root: Path, rows: Sequence[Recording], split: Split) -> None:
        self.split = split
        self.rows = [r for r in rows if r.split == split]
        self._audio = [_read_int16(root / r.path) for r in self.rows]
        short = [r.path for r, a in zip(self.rows, self._audio, strict=True) if len(a) < WINDOW]
        if short:
            raise ValueError(f"recordings shorter than one window: {short[:5]}")

    def __len__(self) -> int:
        return len(self.rows)

    def audio(self, index: int) -> FloatArray:
        return to_float(self._audio[index])

    def indices(self, label: int) -> list[int]:
        return [i for i, r in enumerate(self.rows) if r.label == label]

    def random_segment(self, rng: np.random.Generator, index: int, n: int) -> FloatArray:
        """A random stretch of one recording, looped if the recording is too short."""
        audio = self._audio[index]
        if len(audio) < n:
            return to_float(np.resize(audio, n))
        start = int(rng.integers(0, len(audio) - n + 1))
        return to_float(audio[start : start + n])


def _read_int16(path: Path) -> Int16Array:
    data, sr = sf.read(path, dtype="int16")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} is {sr} Hz; run the prepare step first")
    return cast(Int16Array, data)


@dataclass(frozen=True)
class MixConfig:
    """How often and how loudly another drone-free sound is added to a window.

    One setting for both classes. If drone windows were mixed more often or more gently, "sounds
    like a mix" would be a clue to the label.
    """

    probability: float = 0.7
    snr_db: tuple[float, float] = (-10.0, 25.0)


class WindowSampler:
    """Draws half drone, half other, balanced over sources and categories."""

    def __init__(self, store: AudioStore, mix: MixConfig, seed: int) -> None:
        self._store = store
        self._mix = mix
        self._rng = np.random.default_rng(seed)
        self._strata: dict[int, list[list[int]]] = {}
        for label in (0, 1):
            strata: dict[tuple[str, str], list[int]] = defaultdict(list)
            for i in store.indices(label):
                strata[store.rows[i].source, store.rows[i].category].append(i)
            if not strata:
                raise ValueError(f"split {store.split!r} has no recordings with label {label}")
            self._strata[label] = [strata[k] for k in sorted(strata)]

    def _pick(self, label: int) -> FloatArray:
        strata = self._strata[label]
        members = strata[int(self._rng.integers(len(strata)))]
        index = members[int(self._rng.integers(len(members)))]
        return self._store.random_segment(self._rng, index, WINDOW)

    def draw(self, n: int) -> tuple[FloatArray, FloatArray]:
        windows = np.empty((n, WINDOW), dtype=np.float32)
        labels = (np.arange(n) % 2).astype(np.float32)
        for i, label in enumerate(labels.astype(int).tolist()):
            window = self._pick(label)
            if self._rng.random() < self._mix.probability:
                snr = float(self._rng.uniform(*self._mix.snr_db))
                window = mix_at_snr(window, self._pick(0), snr)
            windows[i] = window
        return windows, labels
