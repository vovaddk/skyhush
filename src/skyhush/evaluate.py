"""Evaluation on the held-out splits, phrased as an alarm: how much is caught, at what cost."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from skyhush.audio import HOP_S, frame, mix_at_snr
from skyhush.detector import GateConfig, ModelCard, OnnxModel, sigmoid
from skyhush.manifest import Split, check_no_leakage, read_manifest
from skyhush.metrics import (
    average_precision,
    calibration,
    false_alarms,
    first_alarm_s,
    grouped_bootstrap,
    pr_curve,
    roc_auc,
    threshold_for_rate,
    wilson_interval,
)
from skyhush.store import AudioStore, MixConfig, WindowSampler
from skyhush.training import Baseline, Scorer, negative_streams, score, score_recordings

SNR_LEVELS_DB = (-20, -15, -10, -5, 0, 5, 10)
TARGETS_PER_HOUR = (1.0, 5.0, 20.0)
CURVE_POINTS = 200


def _recall(streams: Sequence[np.ndarray], gate: GateConfig) -> dict[str, Any]:
    # A recording with fewer windows than the gate needs cannot raise an alarm. Counting it as a
    # miss would measure clip length, so it is left out and reported.
    long_enough = [s for s in streams if len(s) >= gate.need]
    too_short, streams = len(streams) - len(long_enough), long_enough
    times = [first_alarm_s(s, gate) for s in streams]
    caught = [t for t in times if t is not None]
    low, high = wilson_interval(len(caught), len(times))
    return {
        "recordings": len(times),
        "detected": len(caught),
        "too_short": too_short,
        "recall": len(caught) / len(times) if times else None,
        "low": low,
        "high": high,
        "median_seconds_to_alarm": float(np.median(caught)) if caught else None,
    }


def _by_source(
    store: AudioStore, scores: Sequence[np.ndarray], gate: GateConfig
) -> dict[str, dict[str, Any]]:
    """Results inside each dataset.

    If one dataset holds only drones and another none, a model can score well by telling the
    datasets apart. A score inside a dataset that has both classes rules that out. It does not rule
    out other cues inside one recording session, such as the time of day.
    """
    result: dict[str, dict[str, Any]] = {}
    for source in sorted({r.source for r in store.rows}):
        members = [i for i, r in enumerate(store.rows) if r.source == source]
        labels = {store.rows[i].label for i in members}
        entry: dict[str, Any] = {"average_precision": None, "roc_auc": None, "drones": None}
        if labels == {0, 1}:
            s = np.concatenate([scores[i] for i in members])
            y = np.repeat([store.rows[i].label for i in members], [len(scores[i]) for i in members])
            entry["average_precision"] = average_precision(y, s)
            entry["roc_auc"] = roc_auc(y, s)
            entry["drone_share"] = float(y.mean())
        if 1 in labels:
            entry["drones"] = _recall([scores[i] for i in members if store.rows[i].label], gate)
        result[source] = entry
    return result


def _thin(values: np.ndarray) -> list[float]:
    keep = np.unique(np.linspace(0, len(values) - 1, CURVE_POINTS).astype(int))
    return [round(float(v), 5) for v in values[keep]]


def noise_sources(store: AudioStore, samples: int) -> list[int]:
    """Drone-free recordings that can cover `samples` without being looped.

    One second of noise on repeat is a steady texture, not a test of robustness. If nothing is long
    enough, the longest recordings are used.
    """
    lengths = {i: len(store.audio(i)) for i in store.indices(0)}
    needed = min(samples, max(lengths.values()))
    return [i for i, n in lengths.items() if n >= needed]


def evaluate_scorer(
    scorer: Scorer,
    val: AudioStore,
    test: AudioStore,
    *,
    seed: int,
    own_gate: GateConfig | None = None,
) -> dict[str, Any]:
    """All numbers for one model. Thresholds come from `val`; `test` is only measured.

    `own_gate` is the threshold stored with the model. It matters when the model was trained on
    other data than `val` comes from: picking a new threshold on `val` is already a form of tuning.
    """
    val_streams = [
        s for group in negative_streams(val, score_recordings(scorer, val)).values() for s in group
    ]
    gates = {t: GateConfig.at(threshold_for_rate(val_streams, t)) for t in TARGETS_PER_HOUR}

    scores = score_recordings(scorer, test)
    by_category = negative_streams(test, scores)
    negatives = [s for group in by_category.values() for s in group]
    drones = test.indices(1)
    drone_streams = [scores[i] for i in drones]

    s = np.concatenate(scores)
    y = np.repeat([r.label for r in test.rows], [len(v) for v in scores])
    groups = [f"{r.source}/{r.group}" for r, v in zip(test.rows, scores, strict=True) for _ in v]
    precision, recall, _ = pr_curve(y, s)

    # The same noise and offsets for every model and level, so only the level changes.
    noise_ids = {i: noise_sources(test, len(test.audio(i))) for i in drones}
    at_snr: dict[int, list[np.ndarray]] = {}
    noise_only: list[np.ndarray] = []
    for level in SNR_LEVELS_DB:
        rng = np.random.default_rng([seed, 77])
        mixed: list[np.ndarray] = []
        for i in drones:
            audio = test.audio(i)
            noise = test.random_segment(rng, int(rng.choice(noise_ids[i])), len(audio))
            if level == SNR_LEVELS_DB[0]:
                noise_only.append(score(scorer, frame(noise)))
            mixed.append(score(scorer, frame(mix_at_snr(audio, noise, level))))
        at_snr[level] = mixed

    mixed_x, mixed_y = WindowSampler(test, MixConfig(), seed + 20_000).draw(3000)
    probability = np.array([sigmoid(v) for v in score(scorer, mixed_x).tolist()])

    return {
        "windows": {
            "drone": int(y.sum()),
            "other": int(len(y) - y.sum()),
            "average_precision": average_precision(y, s),
            "average_precision_ci": grouped_bootstrap(
                groups, lambda idx: average_precision(y[idx], s[idx])
            ),
            "roc_auc": roc_auc(y, s),
            "pr_curve": {"recall": _thin(recall), "precision": _thin(precision)},
        },
        "operating_points": [
            {
                "target_per_hour": target,
                "enter_probability": sigmoid(gate.enter),
                "false_alarms": {
                    **asdict(fa := false_alarms(negatives, gate)),
                    "per_hour": fa.per_hour,
                },
                "validation": {
                    **asdict(on_val := false_alarms(val_streams, gate)),
                    "per_hour": on_val.per_hour,
                },
                "clean": _recall(drone_streams, gate),
                "noise_only": _recall(noise_only, gate),
                "by_snr": {str(k): _recall(v, gate) for k, v in at_snr.items()},
            }
            for target, gate in gates.items()
        ],
        "own_threshold": None
        if own_gate is None
        else {
            "enter_probability": sigmoid(own_gate.enter),
            "false_alarms": {
                **asdict(fa := false_alarms(negatives, own_gate)),
                "per_hour": fa.per_hour,
            },
            "clean": _recall(drone_streams, own_gate),
        },
        "by_source": _by_source(test, scores, gates[TARGETS_PER_HOUR[0]]),
        "hard_negatives": {
            category: {
                "hours": sum(len(s) for s in streams) * HOP_S / 3600,
                "recordings": sum(1 for r in test.rows if r.label == 0 and r.category == category),
                "raised_alarm": _recall(
                    [scores[i] for i in test.indices(0) if test.rows[i].category == category],
                    gates[TARGETS_PER_HOUR[0]],
                ),
                "false_alarms": {str(t): false_alarms(streams, g).count for t, g in gates.items()},
                "windows_over_threshold": float(
                    np.mean(np.concatenate(streams) >= gates[TARGETS_PER_HOUR[0]].enter)
                ),
            }
            for category, streams in sorted(by_category.items())
        },
        "calibration": asdict(calibration(mixed_y, probability)),
        "calibration_unmixed": asdict(calibration(y, np.array([sigmoid(v) for v in s.tolist()]))),
    }


def evaluate(manifest: Path, run: Path, *, split: Split = "test", seed: int = 0) -> dict[str, Any]:
    rows = read_manifest(manifest)
    check_no_leakage(rows)
    val = AudioStore(manifest.parent, rows, "val")
    test = AudioStore(manifest.parent, rows, split)
    card = ModelCard.load(run / "model.onnx")
    scorers: dict[str, Scorer] = {
        "cnn": OnnxModel(run / "model.onnx", threads=6),
        "baseline": Baseline.load(run / "baseline.npz"),
    }
    result = {
        "model": card.name,
        "trained_on": card.trained_on,
        "evaluated_on": sorted({r.source for r in test.rows}),
        "synthetic": all(r.synthetic for r in test.rows),
        "split": split,
        "thresholds_from": sorted({r.source for r in val.rows}),
        "models": {
            name: evaluate_scorer(
                scorer, val, test, seed=seed, own_gate=card.gate if name == "cnn" else None
            )
            for name, scorer in scorers.items()
        },
    }
    (run / f"metrics-{split}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result
