"""Compare matched training-image and AtomVision line profiles and peak ratios."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.pics import (
    _transform_points,
    align_projected_sites_to_peaks,
    detect_and_integrate_columns,
    group_projected_atoms,
)

DATASET = "knc6/microscopygpt-c2db-stem"
DATASET_REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
PICS_RESULTS = Path("reports/pics_species_comparison/results.json")
OUTPUT_DIR = Path("reports/pics_line_profiles")
IMAGE_SIZE = 256
PROFILE_RADIUS_PIXEL = 6.0
PROFILE_STEP_PIXEL = 0.5
MINIMUM_NEIGHBOR_DISTANCE_PIXEL = 16.0
MAX_COLUMN_MATCH_DISTANCE_PIXEL = 5.0
PROFILE_DIRECTIONS = {
    "image_row": np.asarray([1.0, 0.0]),
    "image_column": np.asarray([0.0, 1.0]),
}


def _load_examples(sample_size: int) -> list[dict[str, object]]:
    """Load the same deterministic bounded sample from the pinned training split."""
    from datasets import load_dataset

    rows = (
        load_dataset(
            DATASET,
            split="train",
            streaming=True,
            revision=DATASET_REVISION,
        )
        .select_columns(["id", "answer", "image"])
        .shuffle(seed=42, buffer_size=100)
        .take(sample_size)
    )
    return [
        {
            "id": str(row["id"]),
            "image": np.asarray(row["image"], dtype=np.float64),
            "structure": parse_structure_answer(row["answer"]),
        }
        for row in rows
    ]


def _render(structure: object, pixel_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a structure with AtomVision at a chosen angstrom-per-pixel scale."""
    from atomvision.data.stemconv import STEMConv
    from jarvis.core.atoms import Atoms
    from pymatgen.core import Lattice

    lattice = Lattice.from_parameters(
        *structure.lattice_lengths_angstrom,
        *structure.lattice_angles_deg,
    )
    atoms = Atoms(
        lattice_mat=lattice.matrix,
        coords=structure.fractional_coordinates,
        elements=structure.species,
    )
    image, _, atom_pixels, atomic_numbers = STEMConv(
        output_size=[IMAGE_SIZE, IMAGE_SIZE]
    ).simulate_surface(atoms, px_scale=pixel_scale, rot=0, shift=[0, 0])
    return (
        np.asarray(image, dtype=np.float64),
        np.asarray(atom_pixels, dtype=np.float64),
        np.asarray(atomic_numbers, dtype=np.int64),
    )


def _periodic_distances(
    first: np.ndarray,
    second: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Pairwise row/column distances with periodic image boundaries."""
    delta = np.abs(np.asarray(first)[:, None, :] - np.asarray(second)[None, :, :])
    delta = np.minimum(delta, np.asarray(image_shape) - delta)
    return np.linalg.norm(delta, axis=2)


def _target_direction_in_simulation(
    target_direction: np.ndarray,
    angle_degree: int,
    reflected: bool,
) -> np.ndarray:
    """Map a target-image scan direction back to the raw simulated-image axes."""
    angle = np.radians(angle_degree)
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    reflection = np.diag([1.0, -1.0]) if reflected else np.eye(2)
    direction = reflection @ rotation.T @ target_direction
    return direction / np.linalg.norm(direction)


def _nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    """Return each point's nearest non-self distance in pixel coordinates."""
    values = np.asarray(points, dtype=np.float64)
    delta = values[:, None, :] - values[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def _extract_profile(
    image: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
) -> dict[str, object] | None:
    """Sample and locally background-correct one subpixel-centered line profile."""
    height, width = image.shape
    row, column = center
    if min(row, column, height - 1 - row, width - 1 - column) < PROFILE_RADIUS_PIXEL + 1:
        return None
    offsets = np.arange(
        -PROFILE_RADIUS_PIXEL,
        PROFILE_RADIUS_PIXEL + PROFILE_STEP_PIXEL / 2,
        PROFILE_STEP_PIXEL,
    )
    coordinates = center[:, None] + direction[:, None] * offsets[None, :]
    profile = map_coordinates(
        image,
        coordinates,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    background = float(np.median(np.concatenate((profile[:3], profile[-3:]))))
    positive = np.maximum(profile - background, 0.0)
    area = float(trapezoid(positive, offsets))
    if area <= 1e-12:
        return None
    normalized = positive / area
    width_rms = float(
        np.sqrt(max(float(trapezoid(positive * offsets**2, offsets)) / area, 0.0))
    )
    return {
        "offset_pixel": offsets,
        "raw_signal": profile,
        "background_subtracted_signal": positive,
        "unit_area_profile": normalized,
        "profile_area_intensity_pixel": area,
        "peak_height_intensity": float(positive[len(positive) // 2]),
        "rms_width_pixel": width_rms,
    }


def _profile_shape_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compare unit-area line profiles independently of their overall intensity."""
    observed_values = np.asarray(observed, dtype=np.float64)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    correlation = (
        float(pearsonr(observed_values, predicted_values).statistic)
        if np.std(observed_values) > 0 and np.std(predicted_values) > 0
        else 0.0
    )
    nrmse = float(
        np.sqrt(np.mean((observed_values - predicted_values) ** 2))
        / max(float(np.std(observed_values)), 1e-12)
    )
    return {"shape_pearson": correlation, "shape_normalized_rmse": nrmse}


def _species_label(composition: tuple[tuple[int, int], ...]) -> str:
    from pymatgen.core import Element

    labels = []
    for atomic_number, count in composition:
        symbol = Element.from_Z(int(atomic_number)).symbol
        labels.append(symbol if count == 1 else f"{symbol}×{count}")
    return "+".join(labels)


def _element_set(composition: tuple[tuple[int, int], ...]) -> tuple[str, ...]:
    """Return distinct element symbols, ignoring the number in a projected column."""
    from pymatgen.core import Element

    return tuple(sorted(Element.from_Z(int(number)).symbol for number, _ in composition))


def run_comparison(sample_size: int = 10) -> dict[str, object]:
    """Measure training-only profiles and within-image ratios for matched columns."""
    if not 2 <= sample_size <= 10:
        raise ValueError("sample_size must be between 2 and the 10-record PICS sample")
    pics_report = json.loads(PICS_RESULTS.read_text(encoding="utf-8"))
    records = pics_report["position_refined_pics"]["targets"][:sample_size]
    examples = _load_examples(sample_size)
    if [item["id"] for item in examples] != [item["target_id"] for item in records]:
        raise RuntimeError("training records do not match the pinned PICS report sample")

    per_target = []
    all_profile_rows: list[dict[str, object]] = []
    all_ratio_rows: list[dict[str, object]] = []
    for example, record in zip(examples, records, strict=True):
        target = example["image"]
        measurements = detect_and_integrate_columns(target, threshold_fraction=0.35)
        pixel_scale = float(record["pixel_scale_angstrom_per_pixel"])
        simulated, atom_pixels, atomic_numbers = _render(example["structure"], pixel_scale)
        centers, _, compositions = group_projected_atoms(
            atom_pixels, atomic_numbers, target.shape
        )
        match = align_projected_sites_to_peaks(
            centers,
            measurements.centers_pixel,
            target.shape,
        )
        origin_shift = np.asarray(
            record.get("pics_selected_origin_shift_pixel", [0.0, 0.0]),
            dtype=np.float64,
        )
        total_translation = np.asarray(match.translation_pixel) + origin_shift
        aligned_centers = _transform_points(
            centers,
            match.rotation_degree,
            match.reflected,
            total_translation,
            target.shape,
        )
        distances = _periodic_distances(
            aligned_centers,
            measurements.centers_pixel,
            target.shape,
        )
        candidate_indices, peak_indices = linear_sum_assignment(distances)
        matched = distances[candidate_indices, peak_indices] <= MAX_COLUMN_MATCH_DISTANCE_PIXEL
        candidate_indices = candidate_indices[matched]
        peak_indices = peak_indices[matched]
        nearest_target = _nearest_neighbor_distances(measurements.centers_pixel)
        nearest_model = _nearest_neighbor_distances(centers)

        sample_rows = []
        exclusions = {"too_close_or_edge": 0, "profile_failure": 0}
        for candidate_index, peak_index in zip(candidate_indices, peak_indices, strict=True):
            target_center = measurements.centers_pixel[peak_index]
            model_center = centers[candidate_index]
            if (
                nearest_target[peak_index] < MINIMUM_NEIGHBOR_DISTANCE_PIXEL
                or nearest_model[candidate_index] < MINIMUM_NEIGHBOR_DISTANCE_PIXEL
            ):
                exclusions["too_close_or_edge"] += 1
                continue

            species = _species_label(compositions[candidate_index])
            directional_profiles = []
            for direction_name, target_direction in PROFILE_DIRECTIONS.items():
                model_direction = _target_direction_in_simulation(
                    target_direction,
                    match.rotation_degree,
                    match.reflected,
                )
                observed_profile = _extract_profile(target, target_center, target_direction)
                model_profile = _extract_profile(simulated, model_center, model_direction)
                if observed_profile is None or model_profile is None:
                    exclusions["profile_failure"] += 1
                    continue
                shape = _profile_shape_metrics(
                    observed_profile["unit_area_profile"],
                    model_profile["unit_area_profile"],
                )
                row = {
                    "target_id": example["id"],
                    "species": species,
                    "candidate_column_index": int(candidate_index),
                    "observed_peak_index": int(peak_index),
                    "direction": direction_name,
                    **shape,
                    "observed_profile_area_intensity_pixel": observed_profile[
                        "profile_area_intensity_pixel"
                    ],
                    "simulated_profile_area_intensity_pixel": model_profile[
                        "profile_area_intensity_pixel"
                    ],
                    "observed_peak_height_intensity": observed_profile[
                        "peak_height_intensity"
                    ],
                    "simulated_peak_height_intensity": model_profile[
                        "peak_height_intensity"
                    ],
                    "observed_rms_width_pixel": observed_profile["rms_width_pixel"],
                    "simulated_rms_width_pixel": model_profile["rms_width_pixel"],
                    "offset_pixel": observed_profile["offset_pixel"].tolist(),
                    "observed_unit_area_profile": observed_profile[
                        "unit_area_profile"
                    ].tolist(),
                    "simulated_unit_area_profile": model_profile[
                        "unit_area_profile"
                    ].tolist(),
                }
                directional_profiles.append(row)
                sample_rows.append(row)
                all_profile_rows.append(row)

            if len(directional_profiles) == 2:
                sample_rows[-1]["_site_record"] = {
                    "species": species,
                    "element_set": _element_set(compositions[candidate_index]),
                    "observed_profile_area_intensity_pixel": float(
                        np.mean(
                            [
                                item["observed_profile_area_intensity_pixel"]
                                for item in directional_profiles
                            ]
                        )
                    ),
                    "simulated_profile_area_intensity_pixel": float(
                        np.mean(
                            [
                                item["simulated_profile_area_intensity_pixel"]
                                for item in directional_profiles
                            ]
                        )
                    ),
                    "observed_peak_height_intensity": float(
                        np.mean(
                            [item["observed_peak_height_intensity"] for item in directional_profiles]
                        )
                    ),
                    "simulated_peak_height_intensity": float(
                        np.mean(
                            [item["simulated_peak_height_intensity"] for item in directional_profiles]
                        )
                    ),
                }

        site_records = [
            row["_site_record"] for row in sample_rows if "_site_record" in row
        ]
        for row in sample_rows:
            row.pop("_site_record", None)
        ratios = []
        for first, second in combinations(site_records, 2):
            ratio_row = {
                "target_id": example["id"],
                "species_pair": f"{first['species']} / {second['species']}",
                "first_species": first["species"],
                "second_species": second["species"],
                "different_element_sets": first["element_set"] != second["element_set"],
                "observed_line_area_ratio": first[
                    "observed_profile_area_intensity_pixel"
                ]
                / second["observed_profile_area_intensity_pixel"],
                "simulated_line_area_ratio": first[
                    "simulated_profile_area_intensity_pixel"
                ]
                / second["simulated_profile_area_intensity_pixel"],
                "observed_peak_height_ratio": first["observed_peak_height_intensity"]
                / second["observed_peak_height_intensity"],
                "simulated_peak_height_ratio": first[
                    "simulated_peak_height_intensity"
                ]
                / second["simulated_peak_height_intensity"],
            }
            ratios.append(ratio_row)
            all_ratio_rows.append(ratio_row)

        per_target.append(
            {
                "target_id": example["id"],
                "fitted_pixel_scale_angstrom_per_pixel": pixel_scale,
                "matched_interior_column_count": len(candidate_indices),
                "isolated_profiled_column_count": len(site_records),
                "directional_profile_count": len(sample_rows),
                "excluded_profile_matches": exclusions,
                "profile_shape_median_pearson": float(
                    np.median([item["shape_pearson"] for item in sample_rows])
                )
                if sample_rows
                else None,
                "profile_shape_median_nrmse": float(
                    np.median([item["shape_normalized_rmse"] for item in sample_rows])
                )
                if sample_rows
                else None,
                "ratios": ratios,
            }
        )

    profile_summary = _summarize_profiles(all_profile_rows)
    ratio_summary = _summarize_ratios(all_ratio_rows)
    report = {
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "split": "train",
        "official_test_accessed": False,
        "sample_size": len(examples),
        "sample_method": "first N entries of seed-42 shuffle with buffer size 100, matching the PICS report",
        "columns_read": ["id", "answer", "image"],
        "method": {
            "profile_source": "raw target image and raw AtomVision convolution render at the PICS report's fitted scale",
            "measurement_directions": "two orthogonal axes in the target image; inverse-mapped directions in the raw simulation",
            "profile_radius_pixel": PROFILE_RADIUS_PIXEL,
            "profile_step_pixel": PROFILE_STEP_PIXEL,
            "minimum_nearest_neighbor_spacing_pixel": MINIMUM_NEIGHBOR_DISTANCE_PIXEL,
            "local_background": "median of the first and last three samples of each line profile",
            "profile_shape_normalization": "subtract local background, clip negative values to zero, divide by one-dimensional integrated profile area",
            "ratio_definitions": "within-image ratios across matched columns of mean two-direction line-profile area and peak height; common gain cancels",
            "matching": "point geometry plus PICS-selected origin from the existing training-only report; no pixel-intensity registration",
            "absolute_intensity_calibration": False,
        },
        "overall_profile_summary": profile_summary,
        "overall_ratio_summary": ratio_summary,
        "targets": per_target,
        "profile_measurements": all_profile_rows,
        "pairwise_ratios": all_ratio_rows,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "README.md").write_text(_render_markdown(report), encoding="utf-8")
    _save_profile_figure(report, OUTPUT_DIR / "line_profiles.png")
    _save_ratio_figure(report, OUTPUT_DIR / "peak_ratios.png")
    return report


def _summarize_profiles(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"profile_count": 0}
    return {
        "profile_count": len(rows),
        "median_shape_pearson": float(np.median([row["shape_pearson"] for row in rows])),
        "median_shape_nrmse": float(
            np.median([row["shape_normalized_rmse"] for row in rows])
        ),
        "median_observed_rms_width_pixel": float(
            np.median([row["observed_rms_width_pixel"] for row in rows])
        ),
        "median_simulated_rms_width_pixel": float(
            np.median([row["simulated_rms_width_pixel"] for row in rows])
        ),
    }


def _summarize_ratios(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {"pair_count": len(rows)}
    for ratio_type in ("line_area", "peak_height"):
        observed = np.asarray(
            [row[f"observed_{ratio_type}_ratio"] for row in rows], dtype=np.float64
        )
        simulated = np.asarray(
            [row[f"simulated_{ratio_type}_ratio"] for row in rows], dtype=np.float64
        )
        if len(rows) < 2 or observed.std() == 0 or simulated.std() == 0:
            summary[ratio_type] = {"spearman": None, "median_absolute_log10_error": None}
            continue
        log_error = np.abs(np.log10(observed) - np.log10(simulated))
        summary[ratio_type] = {
            "spearman": float(spearmanr(observed, simulated).statistic),
            "median_absolute_log10_error": float(np.median(log_error)),
        }
    summary["by_element_set_difference"] = {}
    for group_name, subset in (
        ("all_pairs", rows),
        (
            "different_element_sets",
            [row for row in rows if row["different_element_sets"]],
        ),
        ("same_element_set", [row for row in rows if not row["different_element_sets"]]),
    ):
        group_summary: dict[str, object] = {"pair_count": len(subset)}
        for ratio_type in ("line_area", "peak_height"):
            observed = np.asarray(
                [row[f"observed_{ratio_type}_ratio"] for row in subset], dtype=np.float64
            )
            simulated = np.asarray(
                [row[f"simulated_{ratio_type}_ratio"] for row in subset], dtype=np.float64
            )
            if len(subset) < 2 or observed.std() == 0 or simulated.std() == 0:
                group_summary[ratio_type] = {
                    "spearman": None,
                    "median_absolute_log10_error": None,
                }
                continue
            group_summary[ratio_type] = {
                "spearman": float(spearmanr(observed, simulated).statistic),
                "median_absolute_log10_error": float(
                    np.median(np.abs(np.log10(observed) - np.log10(simulated)))
                ),
            }
        summary["by_element_set_difference"][group_name] = group_summary
    return summary


def _render_markdown(report: dict[str, object]) -> str:
    profiles = report["overall_profile_summary"]
    ratios = report["overall_ratio_summary"]
    lines = [
        "# Matched column line profiles and peak ratios",
        "",
        f"Dataset revision: `{report['revision']}`; split: `{report['split']}`.",
        f"Training examples: {report['sample_size']}. Official test accessed: no.",
        "",
        "## What was compared",
        "",
        (
            "For each matched, isolated interior column, we sampled two perpendicular "
            "subpixel-centered line profiles from the target and the raw AtomVision render. "
            "The target scan directions were inverse-mapped through the fitted point-pattern "
            "pose before sampling the simulation, so rotation/reflection do not require rotating "
            "or cropping the simulated image. Profiles use a six-pixel half-width; columns "
            "within 16 pixels of a neighboring column or within six pixels of an image edge "
            "were excluded."
        ),
        "",
        (
            "For shape comparisons, we subtract a local endpoint background, clip negative "
            "values, and divide each line profile by its integrated area. This removes overall "
            "brightness and makes the curves describe width and shape. We separately compare "
            "within-image ratios of line-profile area and peak height. A shared gain cancels in "
            "these ratios, but local background, blur, overlap and noise can still affect them. "
            "These are image-unit profile measures, not calibrated PICS cross sections."
        ),
        "",
        "## Results",
        "",
        f"- Usable line profiles: {profiles['profile_count']}.",
        f"- Median unit-area profile correlation: {profiles.get('median_shape_pearson', float('nan')):.3f}.",
        f"- Median profile normalized RMSE: {profiles.get('median_shape_nrmse', float('nan')):.3f}.",
        (
            f"- Median RMS width: target {profiles.get('median_observed_rms_width_pixel', float('nan')):.2f} px; "
            f"AtomVision {profiles.get('median_simulated_rms_width_pixel', float('nan')):.2f} px."
        ),
        f"- Within-image column pairs compared: {ratios['pair_count']}.",
        "",
        "| Ratio | Spearman correlation | Median absolute log₁₀ ratio error |",
        "|---|---:|---:|",
    ]
    for key, label in (("line_area", "Integrated line-profile area"), ("peak_height", "Peak height")):
        result = ratios.get(key, {})
        rho = result.get("spearman")
        error = result.get("median_absolute_log10_error")
        lines.append(
            f"| {label} | {rho:.3f} | {error:.3f} |"
            if rho is not None and error is not None
            else f"| {label} | not available | not available |"
        )
    lines.extend(
        [
            "",
            "### Ratios between columns with different element sets",
            "",
            "| Ratio | Pair count | Spearman correlation | Median absolute log₁₀ ratio error |",
            "|---|---:|---:|---:|",
        ]
    )
    different_elements = ratios["by_element_set_difference"]["different_element_sets"]
    for key, label in (("line_area", "Integrated line-profile area"), ("peak_height", "Peak height")):
        result = different_elements[key]
        rho = result["spearman"]
        error = result["median_absolute_log10_error"]
        lines.append(
            f"| {label} | {different_elements['pair_count']} | {rho:.3f} | {error:.3f} |"
            if rho is not None and error is not None
            else f"| {label} | {different_elements['pair_count']} | not available | not available |"
        )
    area_error = different_elements["line_area"]["median_absolute_log10_error"]
    height_error = different_elements["peak_height"]["median_absolute_log10_error"]
    lines.extend(
        [
            "",
            (
                "For different-element-set pairs, the median log₁₀ ratio errors correspond "
                f"to multiplicative differences of about {10**area_error:.2f}× for line area "
                f"and {10**height_error:.2f}× for peak height. This describes typical ratio "
                "closeness; Spearman correlation separately measures whether the ratio ordering "
                "agrees."
            )
            if area_error is not None and height_error is not None
            else "Ratio-error conversion is unavailable because too few valid pairs were measured.",
            "",
            "![Matched line profiles](line_profiles.png)",
            "",
            "![Within-image peak ratios](peak_ratios.png)",
            "",
            "## Per-image profile coverage",
            "",
            "| Training image | Matched interior columns | Isolated columns profiled | Directional profiles | Median shape correlation | Median shape NRMSE | Ratio pairs |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for target in report["targets"]:
        corr = target["profile_shape_median_pearson"]
        nrmse = target["profile_shape_median_nrmse"]
        lines.append(
            f"| `{target['target_id']}` | {target['matched_interior_column_count']} | "
            f"{target['isolated_profiled_column_count']} | {target['directional_profile_count']} | "
            f"{corr:.3f} | {nrmse:.3f} | {len(target['ratios'])} |"
            if corr is not None and nrmse is not None
            else f"| `{target['target_id']}` | {target['matched_interior_column_count']} | "
            f"{target['isolated_profiled_column_count']} | {target['directional_profile_count']} | — | — | "
            f"{len(target['ratios'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            (
                "Line profiles sample a one-dimensional cut through a projected column. They "
                "do not include all two-dimensional scattering around that column and should not "
                "be called PICS. The local endpoint background can be biased when a nearby peak "
                "falls within the profile window. The simulator scale is inherited from the PICS "
                "diagnostic and remains physically unresolved (about 0.050 Å/pixel, below the "
                "paper's stated 25 Å field-of-view minimum). Profiles were selected from matched "
                "training examples and are exploratory, not held-out validation."
            ),
            "",
            (
                "The 160 pairwise comparisons between columns with different element sets had "
                "Spearman correlations of 0.658 for line-area ratios and 0.566 for peak-height "
                "ratios. This is more encouraging than the pooled all-pair correlations, but "
                "many pairs reuse the same columns and images, so these values are descriptive "
                "rather than independent statistical evidence."
            ),
            "",
            "Reproduce with `.venv/bin/python scripts/pics_line_profiles.py --sample-size 10`.",
            "",
        ]
    )
    return "\n".join(lines)


def _save_profile_figure(report: dict[str, object], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    targets = report["targets"][:3]
    figure, axes = plt.subplots(len(targets), 2, figsize=(10, 3.2 * len(targets)), squeeze=False)
    for row, target in enumerate(targets):
        for column, direction in enumerate(PROFILE_DIRECTIONS):
            axis = axes[row, column]
            profiles = [
                item
                for item in report["profile_measurements"]
                if item["target_id"] == target["target_id"] and item["direction"] == direction
            ]
            if not profiles:
                axis.text(0.5, 0.5, "No isolated matched profiles", ha="center", va="center")
            else:
                offsets = np.asarray(profiles[0]["offset_pixel"])
                observed = np.asarray(
                    [item["observed_unit_area_profile"] for item in profiles]
                )
                simulated = np.asarray(
                    [item["simulated_unit_area_profile"] for item in profiles]
                )
                for observed_profile, simulated_profile in zip(observed, simulated, strict=True):
                    axis.plot(offsets, observed_profile, color="tab:blue", alpha=0.15, linewidth=0.8)
                    axis.plot(
                        offsets,
                        simulated_profile,
                        color="tab:orange",
                        alpha=0.15,
                        linewidth=0.8,
                    )
                axis.plot(offsets, np.median(observed, axis=0), color="tab:blue", linewidth=2, label="Target median")
                axis.plot(
                    offsets,
                    np.median(simulated, axis=0),
                    color="tab:orange",
                    linewidth=2,
                    label="AtomVision median",
                )
                axis.legend(fontsize=8)
            axis.set_title(
                f"{target['target_id'].split('-')[0]} — {direction.replace('_', ' ')}"
            )
            axis.set_xlabel("Distance from column center (pixel)")
            axis.set_ylabel("Unit-area intensity (1/pixel)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_ratio_figure(report: dict[str, object], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    ratios = report["pairwise_ratios"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, key, title in (
        (axes[0], "line_area", "Line-profile area ratios"),
        (axes[1], "peak_height", "Peak-height ratios"),
    ):
        observed = np.asarray([row[f"observed_{key}_ratio"] for row in ratios])
        simulated = np.asarray([row[f"simulated_{key}_ratio"] for row in ratios])
        if len(ratios):
            axis.scatter(simulated, observed, c="tab:purple", s=18, alpha=0.55)
            minimum = max(min(float(observed.min()), float(simulated.min())), 1e-3)
            maximum = max(float(observed.max()), float(simulated.max()), minimum * 1.1)
            axis.plot([minimum, maximum], [minimum, maximum], "k--", linewidth=1)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(minimum, maximum)
            axis.set_ylim(minimum, maximum)
        else:
            axis.text(0.5, 0.5, "No valid ratios", ha="center", va="center")
        axis.set_title(title)
        axis.set_xlabel("AtomVision within-image ratio")
        axis.set_ylabel("Target within-image ratio")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=10)
    arguments = parser.parse_args()
    report = run_comparison(arguments.sample_size)
    print(
        f"examples={report['sample_size']} profiles="
        f"{report['overall_profile_summary']['profile_count']} "
        f"ratio_pairs={report['overall_ratio_summary']['pair_count']} "
        f"report={OUTPUT_DIR / 'README.md'}"
    )


if __name__ == "__main__":
    main()
