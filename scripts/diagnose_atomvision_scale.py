"""Diagnose AtomVision pixel scale from a known training structure's peak geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.reproduce_atomvision import _load_training_examples, _render
from symmetrystem.pics import align_projected_sites_to_peaks, detect_and_integrate_columns

OUTPUT_DIR = Path("reports/atomvision_reproduction")
SCALE_GRID = tuple(np.round(np.arange(0.04, 0.121, 0.005), 3))


def run() -> dict[str, object]:
    """Render one training structure over a scale grid and compare column positions."""
    _, examples = _load_training_examples(1)
    example = examples[0]
    target = np.asarray(example["target_image"], dtype=np.float64)
    target_columns = detect_and_integrate_columns(target)
    shape = target.shape
    scale_records = []
    overlays = {}

    for scale in SCALE_GRID:
        simulation, _, _ = _render(example["structure"], scale)
        simulated_columns = detect_and_integrate_columns(simulation)
        fit = align_projected_sites_to_peaks(
            simulated_columns.centers_pixel,
            target_columns.centers_pixel,
            shape,
            max_match_distance_pixel=5.0,
            angle_step_degree=10,
        )
        record = {
            "pixel_scale_angstrom_per_pixel": float(scale),
            "field_of_view_angstrom": float(scale * (shape[1] - 1)),
            "target_detected_columns": len(target_columns.centers_pixel),
            "simulation_detected_columns": len(simulated_columns.centers_pixel),
            "matched_columns": len(fit.candidate_indices),
            "geometry_f1": float(fit.f1_score),
            "target_peak_recall": float(fit.peak_recall),
            "rotation_degree": int(fit.rotation_degree),
            "reflected": bool(fit.reflected),
            "translation_pixel": list(fit.translation_pixel),
        }
        scale_records.append(record)
        if scale in (0.05, 0.085, 0.10):
            overlays[str(scale)] = {
                "centers": fit.aligned_centers_pixel.tolist(),
                "matched_candidate_indices": fit.candidate_indices.tolist(),
                "matched_peak_indices": fit.peak_indices.tolist(),
            }

    best = max(scale_records, key=lambda row: (row["geometry_f1"], row["target_peak_recall"]))
    result = {
        "dataset": "knc6/microscopygpt-c2db-stem",
        "revision": "0db756fb10712364f3f870e17dea2ae18442ee37",
        "split": "train",
        "sample_selection": "first streamed training record; known structure used for a bounded calibration diagnostic",
        "target_record_id": example["id"],
        "image_shape_pixels": list(shape),
        "paper_stated_minimum_field_of_view_angstrom": 25.0,
        "scale_needed_for_25_angstrom_field_of_view": 25.0 / (shape[1] - 1),
        "fitting_objective": "peak-center geometry F1; no pixel intensities used for alignment or scale selection",
        "threshold_fraction": 0.35,
        "peak_match_tolerance_pixel": 5.0,
        "angle_step_degree": 10,
        "best_scale_record": best,
        "scale_sweep": scale_records,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "scale_geometry_diagnostic.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(14, 9))
    target_axis = axes[0, 0]
    target_axis.imshow(target, cmap="gray")
    target_axis.scatter(
        target_columns.centers_pixel[:, 1],
        target_columns.centers_pixel[:, 0],
        s=22,
        facecolors="none",
        edgecolors="lime",
        linewidths=0.9,
    )
    target_axis.set_title(f"Training target + {len(target_columns.centers_pixel)} detected columns")
    target_axis.set_axis_off()

    for axis, scale in zip((axes[0, 1], axes[0, 2], axes[1, 0]), (0.05, 0.085, 0.10), strict=True):
        data = overlays[str(scale)]
        axis.imshow(target, cmap="gray")
        centers = np.asarray(data["centers"], dtype=np.float64)
        matches = np.asarray(data["matched_candidate_indices"], dtype=np.int64)
        axis.scatter(centers[:, 1], centers[:, 0], marker="x", s=14, c="red", linewidths=0.8)
        if len(matches):
            matched_centers = centers[matches]
            target_centers = target_columns.centers_pixel[np.asarray(data["matched_peak_indices"])]
            axis.scatter(
                target_centers[:, 1], target_centers[:, 0],
                s=26, facecolors="none", edgecolors="lime", linewidths=0.8,
            )
            for simulated_center, target_center in zip(matched_centers, target_centers, strict=True):
                axis.plot(
                    [simulated_center[1], target_center[1]],
                    [simulated_center[0], target_center[0]],
                    color="yellow", linewidth=0.45, alpha=0.6,
                )
        row = next(item for item in scale_records if item["pixel_scale_angstrom_per_pixel"] == scale)
        axis.set_title(
            f"FOV {row['field_of_view_angstrom']:.1f} Å; "
            f"sim peaks {row['simulation_detected_columns']}\n"
            f"matched {row['matched_columns']}; geometry F1={row['geometry_f1']:.2f}"
        )
        axis.set_axis_off()

    sweep_axis = axes[1, 1]
    scales = [row["pixel_scale_angstrom_per_pixel"] for row in scale_records]
    f1_values = [row["geometry_f1"] for row in scale_records]
    sweep_axis.plot(scales, f1_values, "o-", color="tab:blue")
    sweep_axis.axvline(25.0 / (shape[1] - 1), color="tab:red", linestyle="--", label="25 Å FOV threshold")
    sweep_axis.axvline(best["pixel_scale_angstrom_per_pixel"], color="tab:green", linestyle=":", label="best geometry fit")
    sweep_axis.set_xlabel("AtomVision scale (Å/pixel)")
    sweep_axis.set_ylabel("Peak geometry F1")
    sweep_axis.set_ylim(0, 1.05)
    sweep_axis.legend(fontsize=8)
    sweep_axis.set_title("Scale chosen from peak positions only")
    sweep_axis.grid(alpha=0.25)

    counts_axis = axes[1, 2]
    counts_axis.plot(
        scales,
        [row["simulation_detected_columns"] for row in scale_records],
        "o-",
        color="tab:orange",
        label="simulated interior peaks",
    )
    counts_axis.axhline(len(target_columns.centers_pixel), color="black", linestyle="--", label="target peaks")
    counts_axis.set_xlabel("AtomVision scale (Å/pixel)")
    counts_axis.set_ylabel("Detected interior column count")
    counts_axis.legend(fontsize=8)
    counts_axis.grid(alpha=0.25)
    counts_axis.set_title("Rendered density changes with FOV")

    figure.suptitle(
        "AtomVision scale diagnosis on one known training structure\n"
        "red × = aligned simulated peaks; green circles = matched target peaks",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(OUTPUT_DIR / "scale_geometry_diagnostic.png", dpi=180)
    plt.close(figure)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
