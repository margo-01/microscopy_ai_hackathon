"""Plot one tolerance-stable and one tolerance-sensitive training example."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

TOLERANCES = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)
CASES = (
    {
        "title": "Label-stable across sweep",
        "material": "Hf4I4S4",
        "id": "Hf4I4S4-8bfbfea3fb65_1x1x1_001",
        "space": (7, 7, 7, 7, 7, 7),
        "layer": (5, 5, 5, 5, 5, 5),
        "color": "#16865c",
    },
    {
        "title": "Label changes at 0.02 Å",
        "material": "Co2Cl6",
        "id": "Co2Cl6-bdec053d68e4_1x1x1_001",
        "space": (12, 12, 12, 162, 162, 162),
        "layer": (18, 18, 18, 71, 71, 71),
        "color": "#c44536",
    },
)


def verify_examples(report: dict[str, object]) -> None:
    """Check the plotted labels against the pinned full-audit report."""
    tolerance_sensitive = report["records_tolerance_sensitive"]
    sensitive = {record["id"]: record for record in tolerance_sensitive}
    assert CASES[0]["id"] not in sensitive
    failed = sensitive[CASES[1]["id"]]
    for tolerance, expected in zip(TOLERANCES, CASES[1]["space"], strict=True):
        assert failed["space_group_by_tolerance"][str(tolerance)] == expected
    for tolerance, expected in zip(TOLERANCES, CASES[1]["layer"], strict=True):
        assert failed["layer_group_by_tolerance"][str(tolerance)] == expected


def main() -> None:
    """Create a compact 3D-space-group/layer-group comparison figure."""
    report_path = Path("reports/dataset_symmetry_audit.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    verify_examples(report)

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True)
    figure.suptitle("Symmetry labels across the tolerance sweep", fontsize=15, y=0.98)
    for column, case in enumerate(CASES):
        for row, (key, ylabel, prefix) in enumerate(
            (("space", "3D space group", "SG"), ("layer", "2D layer group", "LG"))
        ):
            axis = axes[row, column]
            labels = case[key]
            axis.plot(
                TOLERANCES,
                labels,
                color=case["color"],
                marker="o",
                linewidth=2.2,
                markersize=6,
            )
            unique_labels = sorted(set(labels))
            axis.set_yticks(unique_labels, [f"{prefix} {label}" for label in unique_labels])
            axis.set_xscale("log")
            axis.set_xlim(0.0008, 0.13)
            axis.set_xticks(TOLERANCES, [f"{tol:g}" for tol in TOLERANCES])
            axis.grid(axis="x", alpha=0.22)
            axis.grid(axis="y", alpha=0.16)
            if row == 0:
                axis.set_title(f"{case['title']}\n{case['material']}", fontsize=11)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row == 1:
                axis.set_xlabel("symprec (Å; logarithmic axis)")
            if len(unique_labels) > 1:
                change_x = 0.02
                axis.axvline(change_x, color="#777777", linestyle="--", linewidth=1, alpha=0.7)
                axis.annotate(
                    "label changes",
                    xy=(change_x, labels[3]),
                    xytext=(0.006, labels[3]),
                    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1},
                    fontsize=8,
                    color="#444444",
                    ha="center",
                    va="bottom",
                )
    figure.text(
        0.5,
        0.015,
        "A stable label is stable under these tolerances; it is not proof of physical correctness.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.02, 0.06, 0.99, 0.93))
    figure.savefig("reports/symmetry_sweep_examples.png", dpi=180, bbox_inches="tight")
    figure.savefig("reports/symmetry_sweep_examples.svg", bbox_inches="tight")


if __name__ == "__main__":
    main()
