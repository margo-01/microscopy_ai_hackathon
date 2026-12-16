"""Compare image-derived column-intensity distributions with training species labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.pics import (
    ColumnMeasurements,
    ProjectedColumns,
    ProjectedPeakMatch,
    align_projected_sites_to_peaks,
    compare_relative_weight_distributions,
    detect_and_integrate_columns,
    group_projected_atoms,
    projected_columns,
)

DATASET = "knc6/microscopygpt-c2db-stem"
DATASET_REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
OUTPUT_DIR = Path("reports/pics_species_comparison")
THRESHOLDS = (0.25, 0.35, 0.45)
ADDITIONAL_THRESHOLDS = (0.10, 0.20)
POSITION_SCALES_ANGSTROM = tuple(np.round(np.arange(0.04, 0.121, 0.005), 3))


def _load_examples(sample_size: int) -> tuple[list[dict[str, object]], list[ProjectedColumns]]:
    """Load a deterministic bounded sample from the official training split only."""
    from datasets import load_dataset

    stream = load_dataset(
        DATASET,
        split="train",
        streaming=True,
        revision=DATASET_REVISION,
    ).select_columns(["id", "answer", "image"])
    rows = stream.shuffle(seed=42, buffer_size=100).take(sample_size)
    examples = []
    structures = []
    for row in rows:
        structure = parse_structure_answer(row["answer"])
        examples.append(
            {
                "id": str(row["id"]),
                "image": np.asarray(row["image"]),
                "structure": structure,
            }
        )
        structures.append(projected_columns(structure))
    return examples, structures


def run_experiment(sample_size: int = 10) -> dict[str, object]:
    """Rank paired training structures using only relative integrated column weights."""
    if sample_size < 2:
        raise ValueError("sample_size must be at least two to include a decoy structure")
    started = perf_counter()
    examples, candidate_columns = _load_examples(sample_size)
    if len(examples) < 2:
        raise RuntimeError("training stream returned fewer than two examples")

    measured: dict[tuple[int, float], ColumnMeasurements | None] = {}
    failure_messages: dict[tuple[int, float], str] = {}
    for target_index, example in enumerate(examples):
        for threshold in THRESHOLDS:
            try:
                measured[(target_index, threshold)] = detect_and_integrate_columns(
                    example["image"],
                    threshold_fraction=threshold,
                )
            except ValueError as error:
                measured[(target_index, threshold)] = None
                failure_messages[(target_index, threshold)] = str(error)

    additional_threshold_results: dict[int, list[dict[str, object]]] = defaultdict(list)
    for target_index, example in enumerate(examples):
        for threshold in ADDITIONAL_THRESHOLDS:
            try:
                measurement = detect_and_integrate_columns(
                    example["image"],
                    threshold_fraction=threshold,
                )
            except ValueError as error:
                additional_threshold_results[target_index].append(
                    {
                        "threshold_fraction": threshold,
                        "detection_failed": True,
                        "failure": str(error),
                    }
                )
                continue
            additional_threshold_results[target_index].append(
                {
                    "threshold_fraction": threshold,
                    "detection_failed": False,
                    "detected_peak_count": measurement.detected_peak_count,
                    "integrated_column_count": len(measurement.integrated_signal),
                    "discarded_edge_count": measurement.discarded_edge_count,
                }
            )

    targets = []
    candidate_ids = [example["id"] for example in examples]
    for target_index, example in enumerate(examples):
        threshold_results = []
        for threshold in THRESHOLDS:
            measurement = measured[(target_index, threshold)]
            if measurement is None:
                threshold_results.append(
                    {
                        "threshold_fraction": threshold,
                        "detection_failed": True,
                        "failure": failure_messages[(target_index, threshold)],
                    }
                )
                continue

            candidate_scores = []
            for candidate_index, columns in enumerate(candidate_columns):
                score = compare_relative_weight_distributions(
                    measurement.integrated_signal,
                    columns.model_weight,
                )
                candidate_scores.append(
                    {
                        "candidate_id": candidate_ids[candidate_index],
                        "candidate_species": sorted(
                            {
                                symbol
                                for composition in columns.composition
                                for symbol, _ in composition
                            }
                        ),
                        **score,
                    }
                )
            candidate_scores.sort(key=lambda item: item["log_relative_wasserstein"])
            true_rank = next(
                rank
                for rank, result in enumerate(candidate_scores, start=1)
                if result["candidate_id"] == example["id"]
            )
            threshold_results.append(
                {
                    "threshold_fraction": threshold,
                    "detection_failed": False,
                    "detected_peak_count": measurement.detected_peak_count,
                    "integrated_column_count": len(measurement.integrated_signal),
                    "discarded_edge_count": measurement.discarded_edge_count,
                    "background_level": measurement.background_level,
                    "threshold_level": measurement.threshold_level,
                    "true_structure_rank": true_rank,
                    "candidate_order": [item["candidate_id"] for item in candidate_scores],
                    "candidate_scores": candidate_scores,
                    "observed_relative_weights": _relative_weights(measurement.integrated_signal),
                    "true_structure_relative_weights": _relative_weights(
                        next(
                            columns.model_weight
                            for candidate_id, columns in zip(
                                candidate_ids,
                                candidate_columns,
                                strict=True,
                            )
                            if candidate_id == example["id"]
                        )
                    ),
                }
            )

        valid_orders = [
            result["candidate_order"]
            for result in threshold_results
            if not result["detection_failed"]
        ]
        targets.append(
            {
                "target_id": example["id"],
                "threshold_results": threshold_results,
                "additional_peak_threshold_check": additional_threshold_results[target_index],
                "rank_stability": len(
                    {
                        next(
                            rank
                            for rank, candidate_id in enumerate(order, start=1)
                            if candidate_id == example["id"]
                        )
                        for order in valid_orders
                    }
                )
                <= 1,
            }
        )

    position_refinement, all_matched = _position_refined_pics(examples)

    report: dict[str, object] = {
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "split": "train",
        "columns_read": ["id", "answer", "image"],
        "official_test_accessed": False,
        "sample_method": "seed-42 shuffle of a bounded 100-record stream buffer",
        "sample_size": len(examples),
        "candidate_ids": candidate_ids,
        "candidate_library": "the same sampled training structures only",
        "method": {
            "image_column_detection": "local maxima on a 1.5-pixel Gaussian-smoothed image",
            "threshold_fractions": list(THRESHOLDS),
            "additional_peak_thresholds_checked": list(ADDITIONAL_THRESHOLDS),
            "minimum_peak_spacing_pixels": 8,
            "subpixel_refinement": "independent 1D parabolic refinement around each maximum",
            "column_signal": "background-subtracted intensity summed over non-edge Voronoi cells",
            "candidate_column_weight": "sum of atomic_number^1.7 for co-projected atoms",
            "candidate_score": "Wasserstein distance between log relative-weight distributions",
            "pixel_alignment_used_for_ranking": False,
            "absolute_pics_calibration": False,
        },
        "position_refined_pics": position_refinement,
        "runtime_seconds": perf_counter() - started,
        "targets": targets,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "README.md").write_text(_render_markdown(report), encoding="utf-8")
    _save_figure(report, OUTPUT_DIR / "weight_distributions.png")
    _save_species_figure(all_matched, OUTPUT_DIR / "matched_species_weights.png")
    return report


def _position_refined_pics(
    examples: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Fit projected points to image peaks, snap matches, and compare integrated weights."""
    from atomvision.data.stemconv import STEMConv
    from jarvis.core.atoms import Atoms
    from pymatgen.core import Element, Lattice
    from scipy.stats import spearmanr

    per_target = []
    all_observed_relative: list[float] = []
    all_predicted_relative: list[float] = []
    all_matched: list[dict[str, object]] = []
    for example in examples:
        structure = example["structure"]
        measurement = detect_and_integrate_columns(
            example["image"],
            threshold_fraction=0.35,
        )
        lattice = Lattice.from_parameters(
            *structure.lattice_lengths_angstrom,
            *structure.lattice_angles_deg,
        )
        atoms = Atoms(
            lattice_mat=lattice.matrix,
            coords=structure.fractional_coordinates,
            elements=structure.species,
        )
        best: tuple[tuple[float, float, float], dict[str, object]] | None = None
        for pixel_scale in POSITION_SCALES_ANGSTROM:
            _, _, atom_pixels, atomic_numbers = STEMConv(output_size=[256, 256]).simulate_surface(
                atoms,
                px_scale=float(pixel_scale),
                rot=0,
                shift=[0, 0],
            )
            centers, weights, compositions = group_projected_atoms(
                np.asarray(atom_pixels),
                np.asarray(atomic_numbers),
                example["image"].shape,
            )
            try:
                match = align_projected_sites_to_peaks(
                    centers,
                    measurement.centers_pixel,
                    example["image"].shape,
                )
            except ValueError:
                continue
            mean_distance = (
                float(match.match_distances_pixel.mean())
                if len(match.match_distances_pixel)
                else float("inf")
            )
            score = (-match.f1_score, mean_distance, -match.peak_recall)
            if best is None or score < best[0]:
                best = (
                    score,
                    {
                        "pixel_scale_angstrom_per_pixel": float(pixel_scale),
                        "centers": centers,
                        "weights": weights,
                        "compositions": compositions,
                        "match": match,
                    },
                )

        if best is None:
            per_target.append(
                {
                    "target_id": example["id"],
                    "status": "no geometry fit with at least two interior columns",
                }
            )
            continue

        fit = best[1]
        match: ProjectedPeakMatch = fit["match"]
        candidate_indices = match.candidate_indices
        peak_indices = match.peak_indices
        if len(candidate_indices) < 3:
            per_target.append(
                {
                    "target_id": example["id"],
                    "status": "fewer than three geometry-matched columns",
                    "matched_column_count": len(candidate_indices),
                    "geometry_f1": match.f1_score,
                }
            )
            continue

        predicted = fit["weights"][candidate_indices]
        observed = measurement.integrated_signal[peak_indices]
        area = measurement.cell_area_pixel[peak_indices]
        geometry_only_pics_fit = _fit_column_weights(observed, area, predicted)
        selected_origin = _select_pics_origin(
            fit["weights"], measurement, match, example["image"].shape
        )
        candidate_indices = selected_origin["candidate_indices"]
        peak_indices = selected_origin["peak_indices"]
        predicted = fit["weights"][candidate_indices]
        observed = measurement.integrated_signal[peak_indices]
        area = measurement.cell_area_pixel[peak_indices]
        pics_fit = _fit_column_weights(observed, area, predicted)
        observed_relative = observed / np.median(observed)
        predicted_relative = predicted / np.median(predicted)
        all_observed_relative.extend(observed_relative.tolist())
        all_predicted_relative.extend(predicted_relative.tolist())
        species_summary: dict[str, list[tuple[float, float]]] = defaultdict(list)
        compositions = fit["compositions"]
        for candidate_index, observed_weight, predicted_weight in zip(
            candidate_indices,
            observed_relative,
            predicted_relative,
            strict=True,
        ):
            composition = compositions[candidate_index]
            if len(composition) == 1:
                number, count = composition[0]
                label = (
                    Element.from_Z(int(number)).symbol
                    if count == 1
                    else f"{Element.from_Z(int(number)).symbol}×{count}"
                )
            else:
                label = "mixed"
            species_summary[label].append((float(observed_weight), float(predicted_weight)))
            all_matched.append(
                {
                    "species": label,
                    "observed_relative_signal": float(observed_weight),
                    "predicted_relative_weight": float(predicted_weight),
                }
            )

        species_metrics = {
            species: {
                "column_count": len(values),
                "median_observed_relative_signal": float(np.median([x[0] for x in values])),
                "median_predicted_relative_weight": float(np.median([x[1] for x in values])),
            }
            for species, values in sorted(species_summary.items())
        }
        per_target.append(
            {
                "target_id": example["id"],
                "status": "matched",
                "pixel_scale_angstrom_per_pixel": fit["pixel_scale_angstrom_per_pixel"],
                "fitted_field_of_view_angstrom": fit["pixel_scale_angstrom_per_pixel"] * 255,
                "rotation_degree": match.rotation_degree,
                "reflected": match.reflected,
                "matched_column_count": len(candidate_indices),
                "image_peak_count": len(measurement.centers_pixel),
                "geometry_f1": match.f1_score,
                "peak_recall": match.peak_recall,
                "median_position_adjustment_pixel": float(np.median(match.match_distances_pixel)),
                "geometry_only_pics_fit": geometry_only_pics_fit,
                "pics_fit": pics_fit,
                "pics_selected_origin_shift_pixel": selected_origin["translation_pixel"],
                "translation_hypotheses_tested": selected_origin["origin_count"],
                "species_metrics": species_metrics,
            }
        )

    if (
        len(all_observed_relative) >= 3
        and np.std(all_observed_relative) > 0
        and np.std(all_predicted_relative) > 0
    ):
        rho = float(spearmanr(all_predicted_relative, all_observed_relative).statistic)
        pearson = float(np.corrcoef(all_predicted_relative, all_observed_relative)[0, 1])
    else:
        rho = 0.0
        pearson = 0.0
    summary = {
        "method": "geometry-only point alignment, followed by peak-position refinement and PICS comparison",
        "registration_uses_pixel_intensities": False,
        "searched_pixel_scales_angstrom_per_pixel": list(POSITION_SCALES_ANGSTROM),
        "position_search_angle_step_degree": 10,
        "maximum_match_distance_pixel": 5.0,
        "matched_target_count": sum(result["status"] == "matched" for result in per_target),
        "total_target_count": len(examples),
        "matched_column_count": len(all_observed_relative),
        "pooled_spearman_predicted_vs_observed": rho,
        "pooled_pearson_predicted_vs_observed": pearson,
        "targets": per_target,
    }
    return summary, all_matched


def _select_pics_origin(
    weights: np.ndarray,
    measurement: ColumnMeasurements,
    match: ProjectedPeakMatch,
    image_shape: tuple[int, int],
) -> dict[str, object]:
    """Resolve geometry-equivalent translations by their relative PICS fit.

    This is an optimistic candidate-scoring diagnostic: the same measured
    intensities select the origin and score it. It must not be interpreted as
    independent validation of species prediction.
    """
    base = np.asarray(match.aligned_centers_pixel, dtype=np.float64)
    peaks = np.asarray(measurement.centers_pixel, dtype=np.float64)
    shape = np.asarray(image_shape, dtype=np.float64)
    deltas = {(0, 0)}
    for candidate in base:
        differences = peaks - candidate
        differences = (differences + shape / 2) % shape - shape / 2
        deltas.update(tuple(np.round(delta, 1)) for delta in differences)

    best: tuple[tuple[float, float, float], dict[str, object]] | None = None
    for delta in sorted(deltas):
        aligned = (base + np.asarray(delta)) % shape
        distances = cdist(aligned, peaks)
        candidate_indices, peak_indices = linear_sum_assignment(distances)
        keep = distances[candidate_indices, peak_indices] <= 5.0
        candidate_indices = candidate_indices[keep]
        peak_indices = peak_indices[keep]
        match_distances = distances[candidate_indices, peak_indices]
        count = len(candidate_indices)
        precision = count / len(base)
        recall = count / len(peaks)
        f1 = 2 * precision * recall / (precision + recall) if count else 0.0
        if count < 3 or abs(f1 - match.f1_score) > 1e-9:
            continue
        fit = _fit_column_weights(
            measurement.integrated_signal[peak_indices],
            measurement.cell_area_pixel[peak_indices],
            weights[candidate_indices],
        )
        score = (
            fit["normalized_rmse"],
            -fit["pearson_observed_vs_predicted"],
            float(match_distances.mean()),
        )
        result = {
            "candidate_indices": candidate_indices,
            "peak_indices": peak_indices,
            "translation_pixel": [float(delta[0]), float(delta[1])],
            "origin_count": len(deltas),
        }
        if best is None or score < best[0]:
            best = (score, result)
    if best is not None:
        return best[1]
    return {
        "candidate_indices": match.candidate_indices,
        "peak_indices": match.peak_indices,
        "translation_pixel": [0.0, 0.0],
        "origin_count": len(deltas),
    }


def _fit_column_weights(
    observed: np.ndarray,
    area: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Fit one image gain and area-scaled background to matched column integrals."""
    design = np.column_stack((predicted, area))
    gain, background = np.linalg.lstsq(design, observed, rcond=None)[0]
    if gain < 0:
        gain = 0.0
        background = float(observed.sum() / area.sum())
    gain = float(gain)
    fitted = gain * predicted + float(background) * area
    residual = observed - fitted
    adjusted = observed - float(background) * area
    return {
        "normalized_rmse": float(np.sqrt(np.mean(residual**2)) / max(float(observed.std()), 1e-12)),
        "pearson_observed_vs_predicted": float(np.corrcoef(adjusted, predicted)[0, 1])
        if np.std(adjusted) and np.std(predicted)
        else 0.0,
        "fitted_gain": gain,
        "fitted_background_per_pixel": float(background),
    }


def _relative_weights(values: np.ndarray) -> list[float]:
    """Normalize positive weights by their median to remove image gain."""
    positive = np.asarray(values, dtype=np.float64)
    return (positive / np.median(positive)).tolist()


def _render_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Peak-based relative column-intensity comparison",
        "",
        f"Dataset revision: `{report['revision']}`",
        f"Training examples and candidate structures: {report['sample_size']}",
        "No official test examples were accessed.",
        "",
        "## Method",
        "",
        (
            "This experiment does not compare raw pixels or render AtomVision images. It finds "
            "bright peaks directly in each grayscale training image, estimates their subpixel "
            "centers, and sums background-subtracted signal in the Voronoi region around each "
            "interior peak. For each candidate training structure, atoms sharing a projected "
            "x-y position are grouped and assigned the simplified model weight `sum(Z^1.7)`. "
            "Observed and predicted column weights are median-normalized; a Wasserstein distance "
            "between their log distributions ranks candidates. This is a species/composition "
            "screen, not a unique per-column elemental assignment."
        ),
        "",
        (
            "Peak detection uses three thresholds to expose sensitivity to missed or spurious "
            "peaks. In this distribution-only screen, image peak locations are independent of "
            "candidate structures. The separate geometry-conditioned check below uses projected "
            "candidate positions to assign image peaks."
        ),
        "",
        "## Results by target",
        "",
        "| Training image | Integrated peaks at thresholds 0.25/0.35/0.45 | True candidate ranks | Rank stable? |",
        "|---|---:|---:|---:|",
    ]
    for target in report["targets"]:
        counts = []
        ranks = []
        for item in target["threshold_results"]:
            counts.append(
                str(item["integrated_column_count"]) if not item["detection_failed"] else "fail"
            )
            ranks.append(str(item["true_structure_rank"]) if not item["detection_failed"] else "—")
        lines.append(
            f"| `{target['target_id']}` | {' / '.join(counts)} | "
            f"{' / '.join(ranks)} of {report['sample_size']} | "
            f"{'yes' if target['rank_stability'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Target and AtomVision images",
            "",
            (
                "The figure shows each target training image, the raw AtomVision render, and "
                "the target with detected peaks and PICS-selected candidate column positions "
                "overlaid. Red rings mark all detected peaks, green dots matched candidate "
                "columns, magenta crosses unmatched detected peaks, and orange plus signs unmatched "
                "candidate columns. Border peaks are shown but excluded from PICS integration "
                "because their Voronoi regions are truncated. The overlay uses point geometry "
                "and relative column signals, not pixel registration."
            ),
            "",
            "![Training targets, AtomVision renders and PICS-selected column overlays](comparisons.png)",
            "",
            "Recreate the figure with `.venv/bin/python scripts/visualize_pics_comparisons.py --sample-size 3`.",
        ]
    )
    figure_counts = []
    stable_threshold_targets = []
    for target in report["targets"][:3]:
        middle_threshold = next(
            item for item in target["threshold_results"] if item["threshold_fraction"] == 0.35
        )
        if not middle_threshold["detection_failed"]:
            figure_counts.append(
                f"{middle_threshold['detected_peak_count']} detected, "
                f"{middle_threshold['integrated_column_count']} integrated, "
                f"{middle_threshold['discarded_edge_count']} edge cells discarded"
            )
        all_threshold_results = [
            *target["additional_peak_threshold_check"],
            *target["threshold_results"],
        ]
        valid_counts = [
            item["detected_peak_count"]
            for item in all_threshold_results
            if not item["detection_failed"]
        ]
        stable_threshold_targets.append(
            bool(valid_counts) and len(set(valid_counts)) == 1
        )
    if figure_counts:
        lines.extend(
            [
                "",
                "For the first three examples, these counts are: "
                + "; ".join(figure_counts)
                + ". Detected peaks at the image border remain visible in the figure, but "
                "their truncated Voronoi regions are excluded from intensity integration. "
                + (
                    "Counts were stable over all tested thresholds from 0.10 to 0.45; the "
                    "previously hidden markers were edge peaks excluded from integration."
                    if all(stable_threshold_targets)
                    else "Peak counts varied over the tested threshold range, so use the "
                    "figure and structured threshold results to inspect sensitivity."
                ),
            ]
        )
    refined = report["position_refined_pics"]
    lines.extend(
        [
            "",
            "## Geometry-refined, species-conditioned PICS check",
            "",
            (
                "As a separate check, AtomVision's projected atomic positions were fit to the "
                "image-derived peak coordinates using binary point maps, rotation/reflection, "
                "scale search and translation. This registration used column locations, not raw "
                "image brightness. Matched projected sites were then snapped to the detected "
                "subpixel peaks. First, we score the origin from geometry alone. Then we search "
                "translations that preserve the same geometric F1 and use PICS values to select "
                "the best chemical origin. This second score is deliberately optimistic: the "
                "same intensities choose and score that origin. No CIF or atomic structure was "
                "modified; only matched positions used for the column measurement were shifted."
            ),
            "",
            "| Training image | Matched columns | Geometry F1 | Peak recall | Median adjustment (px) | Geometry-only r | PICS-selected r | Selected NRMSE | Scale (Å/px) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for target in refined["targets"]:
        if target["status"] != "matched":
            lines.append(f"| `{target['target_id']}` | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| `{target['target_id']}` | {target['matched_column_count']} | "
            f"{target['geometry_f1']:.2f} | {target['peak_recall']:.2f} | "
            f"{target['median_position_adjustment_pixel']:.2f} | "
            f"{target['geometry_only_pics_fit']['pearson_observed_vs_predicted']:.2f} | "
            f"{target['pics_fit']['pearson_observed_vs_predicted']:.2f} | "
            f"{target['pics_fit']['normalized_rmse']:.2f} | "
            f"{target['pixel_scale_angstrom_per_pixel']:.3f} |"
        )
    lines.extend(
        [
            "",
            "![Observed and true-structure relative column-weight distributions](weight_distributions.png)",
            "",
            "![Geometry-matched integrated signals by projected column species](matched_species_weights.png)",
            "",
            "## Matched line-profile follow-up",
            "",
            (
                "A ten-image follow-up measured two orthogonal line profiles through isolated "
                "matched columns. Median normalized shape correlation was 0.972; within-image "
                "line-area and peak-height ratio correlations were 0.41 and 0.33 overall, and "
                "0.66 and 0.57 for the 160 pairs between columns with different element sets. "
                "This supports similar local peak shapes and a possible inter-element intensity "
                "signal in this small sample, but pairwise measurements are dependent and remain "
                "exploratory. Full methods and plots are in "
                "`reports/pics_line_profiles/`."
            ),
            "",
            "![Matched target and AtomVision line profiles](../pics_line_profiles/line_profiles.png)",
            "",
            "![Within-image line-profile area and peak-height ratios](../pics_line_profiles/peak_ratios.png)",
            "",
            "## Interpretation and limits",
            "",
            (
                "A lower distribution distance means the image's relative integrated column "
                "signals resemble the candidate's predicted projected-weight distribution. "
                "Stable top ranks across thresholds are more credible than ranks that change "
                "when the peak threshold changes. Low-contrast images can yield many false "
                "maxima; edge columns are discarded because their integrals are truncated."
            ),
            "",
            (
                "The images are 8-bit encodings, so these are relative signal integrals, not "
                "absolute Nellist PICS cross sections. `Z^1.7` is a simplified generator/model "
                "assumption. The first distribution-only ranking ignores spatial arrangement; "
                "the second check uses structure geometry to map known training species to image "
                "peaks. The latter is a supervised diagnostic, not image-only chemical recovery. "
                "Species identity remains ambiguous for mixed projected columns, and low geometry "
                "match rates or weak PICS correlations indicate that the comparison is not reliable."
            ),
            "",
            (
                f"On this ten-image training diagnostic, the distribution-only ranking put the "
                f"correct structure first for {sum(t['threshold_results'][1]['true_structure_rank'] == 1 for t in report['targets'])}/10 images. "
                f"Geometry-only species assignments had median per-image correlation "
                f"{np.median([t['geometry_only_pics_fit']['pearson_observed_vs_predicted'] for t in refined['targets'] if t['status'] == 'matched']):.2f}; "
                f"after intensity-selected translation, median correlation was "
                f"{np.median([t['pics_fit']['pearson_observed_vs_predicted'] for t in refined['targets'] if t['status'] == 'matched']):.2f}. "
                "That increase is not independent evidence: choosing among many translations by "
                "the same intensities can overfit. The selected result shows that PICS may resolve "
                "chemical-origin ambiguity, but it does not yet establish candidate retrieval "
                "accuracy."
            ),
            "",
            "Full scores, compositions and detection counts are in `results.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def _save_figure(report: dict[str, object], output_path: Path) -> None:
    """Plot true-structure and image-derived empirical CDFs at threshold 0.35."""
    import matplotlib.pyplot as plt

    targets = report["targets"]
    columns = min(5, len(targets))
    rows = (len(targets) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3.5 * columns, 3 * rows), squeeze=False)
    for index, target in enumerate(targets):
        axis = axes[index // columns, index % columns]
        result = next(
            item for item in target["threshold_results"] if item["threshold_fraction"] == 0.35
        )
        if result["detection_failed"]:
            axis.text(0.5, 0.5, "Peak detection failed", ha="center", va="center")
        else:
            for key, label, color in (
                ("observed_relative_weights", "Image peaks", "tab:blue"),
                ("true_structure_relative_weights", "Structure model", "tab:orange"),
            ):
                values = np.sort(np.log10(result[key]))
                cumulative = np.arange(1, len(values) + 1) / len(values)
                axis.step(values, cumulative, where="post", label=label, color=color)
            axis.legend(fontsize=8)
        axis.set_title(f"Training image {index + 1}\n{target['target_id'].split('-')[0]}")
        axis.set_xlabel("log₁₀(relative column signal)")
        axis.set_ylabel("Cumulative fraction")
    for index in range(len(targets), rows * columns):
        axes[index // columns, index % columns].set_axis_off()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _save_species_figure(matches: list[dict[str, object]], output_path: Path) -> None:
    """Plot matched relative integrated signal against model weight by species label."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 5))
    species_names = sorted({str(item["species"]) for item in matches})
    for species in species_names:
        selected = [item for item in matches if item["species"] == species]
        axis.scatter(
            [item["predicted_relative_weight"] for item in selected],
            [item["observed_relative_signal"] for item in selected],
            label=species,
            alpha=0.7,
            s=24,
        )
    if matches:
        upper = max(
            max(float(item["predicted_relative_weight"]) for item in matches),
            max(float(item["observed_relative_signal"]) for item in matches),
            1.0,
        )
        axis.plot([0, upper], [0, upper], color="black", linestyle="--", linewidth=1)
    axis.set(
        xlabel="Predicted relative column weight (Z¹·⁷)",
        ylabel="Observed relative integrated signal",
        title="Matched training columns after geometric position refinement",
    )
    axis.legend(title="Projected column species", fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=10)
    args = parser.parse_args()
    report = run_experiment(args.sample_size)
    print(
        f"revision={report['revision']} examples={report['sample_size']} "
        f"report={OUTPUT_DIR / 'README.md'}"
    )


if __name__ == "__main__":
    main()
