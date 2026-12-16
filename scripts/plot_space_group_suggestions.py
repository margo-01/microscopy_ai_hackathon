"""Create focused top-3 and top-5 coverage figures from saved results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

REPORT_DIR = Path("reports/space_group_suggestions")
RESULTS_PATH = REPORT_DIR / "results.json"


def plot_top_k_coverage() -> list[Path]:
    """Save one coverage bar chart each for top-3 and top-5 suggestions."""
    report = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    evaluations = (
        ("material_grouped_out_of_fold", "Grouped out-of-fold"),
        ("previously_used_validation", "Previously used validation"),
    )
    output_paths = []
    for k in (3, 5):
        values = [metrics[name]["top_k_coverage"][str(k)] for name, _ in evaluations]
        labels = [label for _, label in evaluations]
        figure, axis = plt.subplots(figsize=(7, 4.5))
        bars = axis.bar(labels, values, color=("#277DA1", "#90BE6D"), width=0.58)
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=5)
        axis.set_ylim(0, 1.08)
        axis.set_ylabel("Images with true group in shortlist")
        axis.set_title(f"Top-{k} space-group shortlist coverage")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        figure.text(
            0.5,
            0.015,
            "Grouped out-of-fold is primary; validation was used in earlier model comparisons.",
            ha="center",
            fontsize=8,
        )
        figure.tight_layout(rect=(0, 0.06, 1, 1))
        output_path = REPORT_DIR / f"top_{k}_coverage.png"
        figure.savefig(output_path, dpi=180)
        plt.close(figure)
        output_paths.append(output_path)
    return output_paths


if __name__ == "__main__":
    for path in plot_top_k_coverage():
        print(path)
