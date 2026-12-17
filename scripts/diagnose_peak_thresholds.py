"""Visualize peak-threshold choices on the previously used single image."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from symmetrystem.pics import detect_and_integrate_columns

DATASET = "knc6/microscopygpt-c2db-stem"
REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
IMAGE_ROW_OFFSET = 3
THRESHOLDS = (0.35, 0.25, 0.20, 0.15, 0.10)
OUTPUT_DIR = Path("reports/reconstruction_walkthrough")


def _load_image() -> np.ndarray:
    """Stream only the image column for the previously authorized example."""
    from datasets import load_dataset

    stream = load_dataset(
        DATASET,
        split="test",
        streaming=True,
        revision=REVISION,
    ).select_columns(["image"])
    rows = list(stream.skip(IMAGE_ROW_OFFSET).take(1))
    if len(rows) != 1:
        raise RuntimeError("could not read the previously used example image")
    return np.asarray(rows[0]["image"])


def run() -> list[dict[str, float | int]]:
    image = _load_image()
    records: list[dict[str, float | int]] = []
    figure, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for axis, threshold in zip(axes.flat, THRESHOLDS, strict=False):
        measured = detect_and_integrate_columns(
            image,
            threshold_fraction=threshold,
            exclude_border=False,
        )
        axis.imshow(image, cmap="gray")
        all_centers = measured.detected_centers_pixel
        complete_centers = measured.centers_pixel
        axis.scatter(
            all_centers[:, 1], all_centers[:, 0],
            s=25, facecolors="none", edgecolors="tab:red", linewidths=0.8,
            label="Detected maxima",
        )
        axis.scatter(
            complete_centers[:, 1], complete_centers[:, 0],
            s=8, color="cyan", label="Complete columns integrated for PICS",
        )
        axis.set_title(
            f"Threshold fraction {threshold:.2f}\n"
            f"{measured.detected_peak_count} detected; "
            f"{len(complete_centers)} complete for PICS"
        )
        axis.set_axis_off()
        records.append(
            {
                "threshold_fraction": threshold,
                "threshold_level_encoded_gray": float(measured.threshold_level),
                "detected_peak_count": measured.detected_peak_count,
                "complete_interior_column_count": len(complete_centers),
                "edge_discard_count": measured.discarded_edge_count,
                "exclude_border": False,
            }
        )
    axes.flat[0].legend(loc="lower right", fontsize=7)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.03, 0.95,
        "Lower threshold fractions admit dimmer maxima.\n\n"
        "Red rings show detected image peaks, including those near the frame edge.\n"
        "Cyan dots show only complete Voronoi regions used for relative column-signal integration.\n\n"
        "Edge peaks remain visible but their truncated regions are excluded from PICS.",
        va="top", fontsize=10,
    )
    figure.suptitle("Peak-detection threshold sweep on one input image", fontsize=14)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "peak_threshold_check.png", dpi=180)
    plt.close(figure)
    (OUTPUT_DIR / "peak_threshold_check.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    return records


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
