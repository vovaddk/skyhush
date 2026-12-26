import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from skyhush.detector import GateConfig
from skyhush.metrics import (
    average_precision,
    calibration,
    count_false_alarms,
    false_alarms,
    first_alarm_s,
    grouped_bootstrap,
    poisson_interval,
    roc_auc,
    threshold_for_rate,
    wilson_interval,
)


@pytest.mark.parametrize("decimals", [1, 6])
def test_ranking_metrics_agree_with_scikit_learn_including_ties(decimals: int) -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    scores = np.round(rng.standard_normal(500) + labels, decimals)
    assert average_precision(labels, scores) == pytest.approx(
        average_precision_score(labels, scores)
    )
    assert roc_auc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_poisson_interval_matches_published_values() -> None:
    assert poisson_interval(0) == (0.0, pytest.approx(3.689, abs=1e-3))
    assert poisson_interval(5) == (pytest.approx(1.623, abs=1e-3), pytest.approx(11.668, abs=1e-3))


def test_wilson_interval_does_not_claim_certainty() -> None:
    low, high = wilson_interval(20, 20)
    assert low == pytest.approx(0.839, abs=1e-3) and high == 1.0


def test_false_alarm_rate_uses_the_length_of_the_audio() -> None:
    gate = GateConfig.at(0.0)
    quiet, noisy = np.full(3600, -5.0), np.full(3600, -5.0)
    noisy[100:110] = 5.0
    result = false_alarms([quiet, noisy], gate)
    assert (result.count, result.hours, result.per_hour) == (1, 1.0, 1.0)


def test_a_stuck_alarm_is_not_counted_as_one() -> None:
    assert count_false_alarms([np.full(600, 5.0)], GateConfig.at(0.0)) == 10


def test_threshold_meets_the_target_and_is_not_needlessly_high() -> None:
    rng = np.random.default_rng(1)
    streams = [rng.standard_normal(1800) for _ in range(8)]
    for target in (1.0, 5.0, 20.0):
        enter = threshold_for_rate(streams, target)
        assert false_alarms(streams, GateConfig.at(enter)).per_hour <= target
    assert threshold_for_rate(streams, 20.0) < threshold_for_rate(streams, 1.0)


def test_time_to_alarm_includes_the_whole_window() -> None:
    stream = np.array([-5, 5, 5, 5, 5.0])
    assert first_alarm_s(stream, GateConfig.at(0.0)) == 2.5  # window 3 covers 1.5 s to 2.5 s
    assert first_alarm_s(-np.abs(stream), GateConfig.at(0.0)) is None


def test_calibration_of_honest_and_overconfident_probabilities() -> None:
    rng = np.random.default_rng(2)
    p = rng.random(20_000)
    labels = (rng.random(20_000) < p).astype(int)
    assert calibration(labels, p).ece < 0.02
    assert calibration(labels, np.where(p > 0.5, 0.999, 0.001)).ece > 0.2


def test_bootstrap_by_group_is_wider_than_by_window() -> None:
    rng = np.random.default_rng(3)
    values = np.repeat(rng.standard_normal(12), 50)
    grouped = [f"rec{i // 50}" for i in range(600)]
    single = [str(i) for i in range(600)]

    def mean(idx: np.ndarray) -> float:
        return float(values[idx].mean())

    wide, narrow = grouped_bootstrap(grouped, mean), grouped_bootstrap(single, mean)
    assert wide[1] - wide[0] > 4 * (narrow[1] - narrow[0])
    assert not math.isnan(wide[0])
