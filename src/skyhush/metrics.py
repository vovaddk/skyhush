"""Metrics that describe an alarm rather than a classifier. NumPy and SciPy only."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from skyhush.audio import HOP_S
from skyhush.detector import GateConfig, find_alarms

LONG_ALARM_S = 30.0


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = pr_curve(labels, scores)
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def pr_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and threshold, one point per distinct score, highest score first."""
    order = np.argsort(-scores, kind="stable")
    ranked, truth = scores[order], labels[order].astype(np.float64)
    last_of_tie = np.append(np.diff(ranked) != 0, True)
    hits = np.cumsum(truth)[last_of_tie]
    flagged = (np.arange(len(truth)) + 1)[last_of_tie]
    return hits / flagged, hits / max(truth.sum(), 1.0), ranked[last_of_tie]


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random positive outscores a random negative, ties counting half."""
    positive = np.sort(scores[labels == 1])
    negative = np.sort(scores[labels == 0])
    if not len(positive) or not len(negative):
        return math.nan
    below = np.searchsorted(negative, positive, side="left")
    not_above = np.searchsorted(negative, positive, side="right")
    return float((below + not_above).sum() / 2 / len(positive) / len(negative))


@dataclass(frozen=True)
class Calibration:
    brier: float
    ece: float
    bin_confidence: list[float]
    bin_frequency: list[float]
    bin_count: list[int]


def calibration(labels: np.ndarray, probabilities: np.ndarray, *, bins: int = 10) -> Calibration:
    """Brier score and expected calibration error over equal-width probability bins."""
    which = np.minimum((probabilities * bins).astype(int), bins - 1)
    confidence, frequency, count = [], [], []
    ece = 0.0
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        if n == 0:
            continue
        c, f = float(probabilities[mask].mean()), float(labels[mask].mean())
        confidence.append(c)
        frequency.append(f)
        count.append(n)
        ece += n / len(labels) * abs(c - f)
    brier = float(np.mean((probabilities - labels) ** 2))
    return Calibration(brier, float(ece), confidence, frequency, count)


@dataclass(frozen=True)
class FalseAlarms:
    count: int
    hours: float
    low: float
    high: float

    @property
    def per_hour(self) -> float:
        return self.count / self.hours


def poisson_interval(count: int, *, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson count. Zero events still have an upper bound.

    It assumes independent alarms. Alarms that come in bursts make the true interval wider.
    """
    tail = (1 - level) / 2
    low = float(chi2.ppf(tail, 2 * count)) / 2 if count else 0.0
    return low, float(chi2.ppf(1 - tail, 2 * count + 2)) / 2


def count_false_alarms(streams: Sequence[np.ndarray], gate: GateConfig) -> int:
    """Alarms raised on drone-free audio.

    An alarm that stays on counts once per started 30 seconds. Otherwise a detector stuck in the
    alarm state would score a single false alarm.
    """
    per_alarm = LONG_ALARM_S / HOP_S
    return sum(
        math.ceil((alarm.closed - alarm.opened + 1) / per_alarm)
        for stream in streams
        for alarm in find_alarms(stream, gate)
    )


def false_alarms(streams: Sequence[np.ndarray], gate: GateConfig) -> FalseAlarms:
    count = count_false_alarms(streams, gate)
    hours = sum(len(s) for s in streams) * HOP_S / 3600
    low, high = poisson_interval(count)
    return FalseAlarms(count, hours, low / hours, high / hours)


def threshold_for_rate(
    streams: Sequence[np.ndarray], target_per_hour: float, *, steps: int = 200
) -> float:
    """Lowest entry logit whose false-alarm rate meets the target, on validation audio.

    The rate is not monotonic in the threshold, so this walks down from the top and stops at the
    first violation instead of searching for any threshold that happens to pass.
    """
    scores = np.concatenate(list(streams))
    hours = len(scores) * HOP_S / 3600
    top = float(scores.max()) + 1e-3
    grid = np.linspace(top, float(np.quantile(scores, 0.5)), steps)
    best = top
    for enter in grid.tolist():
        if count_false_alarms(streams, GateConfig.at(enter)) / hours > target_per_hour:
            break
        best = enter
    return best


def first_alarm_s(stream: np.ndarray, gate: GateConfig) -> float | None:
    """Seconds from the start of a recording to the end of the window that raised the alarm."""
    alarms = find_alarms(stream, gate)
    return None if not alarms else alarms[0].opened * HOP_S + 1.0


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """Interval for a proportion that stays sensible at 0 and 100 percent."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def grouped_bootstrap(
    groups: Sequence[str],
    statistic: Callable[[np.ndarray], float],
    *,
    seed: int = 0,
    rounds: int = 300,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval for `statistic(indices)`, resampling whole groups.

    Windows of one recording are near copies of each other. Resampling windows one by one would
    treat them as independent evidence and give an interval that is far too narrow.
    """
    members: dict[str, list[int]] = {}
    for i, group in enumerate(groups):
        members.setdefault(group, []).append(i)
    blocks = [np.asarray(v) for v in members.values()]
    rng = np.random.default_rng(seed)
    draws = [
        statistic(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]))
        for _ in range(rounds)
    ]
    tail = (1 - level) / 2
    return float(np.nanquantile(draws, tail)), float(np.nanquantile(draws, 1 - tail))
