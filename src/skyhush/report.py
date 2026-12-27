"""Turns metrics-*.json into one figure and a Markdown table for the README."""

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"cnn": ("CNN", "#257de0"), "baseline": ("Baseline", "#f47230")}


def _frame(ax: Axes, title: str, x: str, y: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=10)
    ax.set_xlabel(x, color=MUTED, fontsize=9)
    ax.set_ylabel(y, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def _real(metrics: dict[str, Any]) -> str:
    return f"real recordings ({', '.join(metrics['evaluated_on'])})"


def figure(metrics: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), facecolor="white")
    (pr, snr), (cal, hard) = axes
    kind = "SYNTHETIC audio" if metrics["synthetic"] else _real(metrics)
    target = metrics["models"]["cnn"]["operating_points"][0]["target_per_hour"]

    _frame(pr, "Precision and recall, single windows", "Recall", "Precision")
    _frame(
        snr, f"Recordings that raise an alarm\n(at most {target:g} false alarm/h on validation)",
        "Recording to added noise, dB", "Share detected",
    )  # fmt: skip
    _frame(
        cal,
        "Calibration, half of the windows are drones",
        "Predicted probability",
        "Share that is a drone",
    )
    cal.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    _frame(hard, "Drone-free windows over the threshold", "Share of windows, %", "")

    for k, (name, (label, colour)) in enumerate(STYLE.items()):
        model = metrics["models"][name]
        curve = model["windows"]["pr_curve"]
        pr.plot(curve["recall"], curve["precision"], color=colour, linewidth=2, label=label)
        by_snr = model["operating_points"][0]["by_snr"]
        x = [int(level) for level in by_snr]
        points = list(by_snr.values())
        snr.fill_between(
            x, [p["low"] for p in points], [p["high"] for p in points],
            color=colour, alpha=0.14, linewidth=0,
        )  # fmt: skip
        snr.plot(x, [p["recall"] for p in points], color=colour, linewidth=2, marker="o")
        bins = model["calibration"]
        cal.plot(
            bins["bin_confidence"], bins["bin_frequency"], color=colour, linewidth=2, marker="o"
        )
        categories = list(model["hard_negatives"])
        values = [100 * model["hard_negatives"][c]["windows_over_threshold"] for c in categories]
        rows = [i + (k - 0.5) * 0.36 for i in range(len(categories))]
        hard.barh(rows, values, height=0.3, color=colour)
        for row, value in zip(rows, values, strict=True):
            hard.text(value, row, f" {value:.1f}", va="center", fontsize=8, color=MUTED)
        hard.set_yticks(range(len(categories)), categories)
    hard.invert_yaxis()
    hard.grid(axis="y", visible=False)
    hard.margins(x=0.15)
    pr.set_ylim(0, 1.03)
    snr.set_ylim(-0.03, 1.03)
    fig.legend(
        *pr.get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False, fontsize=9
    )
    fig.suptitle(
        f"skyhush, {metrics['split']} split: {kind}",
        x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5, w_pad=2.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _span(low: float, high: float, digits: int = 2) -> str:
    return f"{low:.{digits}f} to {high:.{digits}f}"


def markdown(metrics: dict[str, Any]) -> str:
    kind = "synthetic audio" if metrics["synthetic"] else _real(metrics)
    point = metrics["models"]["cnn"]["operating_points"][0]
    lines = [
        f"Test audio: {kind}. Drone-free audio: {point['false_alarms']['hours']:.2f} h of test, "
        f"{point['validation']['hours']:.2f} h of validation for choosing thresholds "
        f"({', '.join(metrics['thresholds_from'])}).",
        "",
        "| Metric (95% interval) | CNN | Baseline |",
        "| --- | --- | --- |",
    ]
    models = [metrics["models"]["cnn"], metrics["models"]["baseline"]]

    def row(name: str, cells: list[str]) -> None:
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lowest = f"{models[0]['operating_points'][0]['target_per_hour']:g}"
    if len(models[0]["by_source"]) > 1:
        for source, first in models[0]["by_source"].items():
            entries = [m["by_source"][source] for m in models]
            if first["drones"]:
                row(
                    f"Recordings detected in {source}, goal {lowest}/h",
                    [f"{e['drones']['detected']}/{e['drones']['recordings']}" for e in entries],
                )
            if first["average_precision"] is not None:
                row(
                    f"ROC AUC inside {source}, windows",
                    [f"{e['roc_auc']:.3f}" for e in entries],
                )
    row(
        "Average precision, windows",
        [
            f"{w['average_precision']:.3f} "
            f"({_span(w['average_precision_ci'][0], w['average_precision_ci'][1], 3)})"
            for w in (m["windows"] for m in models)
        ],
    )
    for i, point in enumerate(models[0]["operating_points"]):
        points = [m["operating_points"][i] for m in models]
        goal = f"goal {point['target_per_hour']:g}/h"
        row(
            f"Validation alarms at the threshold, {goal}",
            [str(p["validation"]["count"]) for p in points],
        )
        row(
            f"Test false alarms per hour, {goal}",
            [
                f"{p['false_alarms']['per_hour']:.1f} "
                f"({_span(p['false_alarms']['low'], p['false_alarms']['high'], 1)})"
                for p in points
            ],
        )
        row(
            f"Recordings detected, {goal}",
            [
                f"{p['clean']['detected']}/{p['clean']['recordings']} "
                f"({_span(p['clean']['low'], p['clean']['high'])})"
                for p in points
            ],
        )
    if own := models[0]["own_threshold"]:
        fa, clean = own["false_alarms"], own["clean"]
        row(
            "Test false alarms per hour, threshold stored with the model",
            [f"{fa['per_hour']:.1f} ({_span(fa['low'], fa['high'], 1)})", "not stored"],
        )
        row(
            "Recordings detected, threshold stored with the model",
            [f"{clean['detected']}/{clean['recordings']}", "not stored"],
        )
    for level in models[0]["operating_points"][0]["by_snr"]:
        cells = [m["operating_points"][0]["by_snr"][level] for m in models]
        row(
            f"Detected with noise added at {level} dB, goal 1/h",
            [f"{c['detected']}/{c['recordings']}" for c in cells],
        )
    alone = [m["operating_points"][0]["noise_only"] for m in models]
    row(
        "Alarms from that noise without any drone",
        [f"{c['detected']}/{c['recordings']}" for c in alone],
    )
    for category in models[0]["hard_negatives"]:
        cells = [m["hard_negatives"][category] for m in models]
        row(
            f"False alarms on {category}, goal {lowest}/h",
            [f"{c['false_alarms'][f'{float(lowest)}']} in {c['hours']:.2f} h" for c in cells],
        )
        if cells[0]["raised_alarm"]["recordings"]:
            row(
                f"Recordings of {category} that raise an alarm, goal {lowest}/h",
                [
                    f"{c['raised_alarm']['detected']}/{c['raised_alarm']['recordings']}"
                    for c in cells
                ],
            )
    share = models[0]["windows"]
    drone_share = share["drone"] / (share["drone"] + share["other"])
    for name, key in (
        ("half of the windows drones", "calibration"),
        (f"{drone_share:.0%} of the windows drones", "calibration_unmixed"),
    ):
        row(f"Calibration error (ECE), {name}", [f"{m[key]['ece']:.3f}" for m in models])
    return "\n".join(lines) + "\n"


def report(run: Path, split: str, figure_path: Path) -> str:
    metrics = json.loads((run / f"metrics-{split}.json").read_text(encoding="utf-8"))
    figure(metrics, figure_path)
    text = markdown(metrics)
    (run / f"report-{split}.md").write_text(text, encoding="utf-8", newline="\n")
    return text
