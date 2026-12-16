"""Small CPU inference path from a STEM image to ranked structural prototypes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from pymatgen.core import Element
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from symmetrystem.features import combine_feature_groups, image_feature_groups
from symmetrystem.pics import (
    align_projected_sites_to_peaks,
    compare_relative_weight_distributions,
    detect_and_integrate_columns,
    group_projected_atoms,
)
from symmetrystem.structural_library import (
    filter_candidates_by_allowed_elements,
    query_by_space_groups,
)

DEFAULT_DATABASE = Path("artifacts/structural_library/internal_training.sqlite")
DEFAULT_SG_MODEL = Path("artifacts/model_baselines/space_group_pairwise_experiment.joblib")
DEFAULT_COUNT_MODEL = Path("artifacts/model_baselines/element_count_pairwise_experiment.joblib")
INTERNAL_TRAIN_SOURCE = "microscopygpt_c2db_stem"
PIXEL_SCALES_ANGSTROM_PER_PIXEL = (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20)


def _compare_matched_pics(
    target_signal: NDArray[np.float64],
    simulated_signal: NDArray[np.float64],
    *,
    target_reference_median: float,
    simulation_reference_median: float,
    minimum_columns: int = 3,
) -> dict[str, Any]:
    """Compare matched integrals normalized by each image's full column population."""
    observed = np.asarray(target_signal, dtype=np.float64)
    simulated = np.asarray(simulated_signal, dtype=np.float64)
    if observed.ndim != 1 or observed.shape != simulated.shape:
        raise ValueError("matched target/simulation PICS values must be equal-length vectors")
    if len(observed) < minimum_columns:
        raise ValueError(f"at least {minimum_columns} matched columns are required")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(simulated)):
        raise ValueError("PICS values must be finite")
    if np.any(observed <= 0) or np.any(simulated <= 0):
        raise ValueError("background-subtracted PICS values must be positive")
    if min(target_reference_median, simulation_reference_median) <= 0:
        raise ValueError("reference median PICS values must be positive")

    observed_relative = observed / target_reference_median
    simulated_relative = simulated / simulation_reference_median
    log_difference = np.log(observed_relative) - np.log(simulated_relative)
    correlation_result = spearmanr(observed_relative, simulated_relative)
    rank_correlation = float(correlation_result.statistic)
    return {
        "matched_column_count": len(observed),
        "median_absolute_log_ratio_error": float(np.median(np.abs(log_difference))),
        "rms_log_ratio_error": float(np.sqrt(np.mean(log_difference**2))),
        "spearman_correlation": rank_correlation if np.isfinite(rank_correlation) else None,
        "target_relative_pics": observed_relative.tolist(),
        "simulation_relative_pics": simulated_relative.tolist(),
    }


def _projected_species_by_peak(
    atom_pixels: NDArray[np.float64],
    atomic_numbers: NDArray[np.int64],
    peak_centers: NDArray[np.float64],
    image_shape: tuple[int, int],
) -> list[str]:
    """Assign a projected species signature to each AtomVision image peak."""
    centers, _, compositions = group_projected_atoms(
        atom_pixels,
        atomic_numbers,
        image_shape,
        interior_only=True,
    )
    if not len(centers):
        return ["unassigned"] * len(peak_centers)
    distances = cdist(peak_centers, centers)
    labels = []
    for row in distances:
        index = int(np.argmin(row))
        if row[index] > 5.0:
            labels.append("unassigned")
            continue
        labels.append(
            "+".join(
                Element.from_Z(number).symbol
                + (f"{count}" if count > 1 else "")
                for number, count in compositions[index]
            )
        )
    return labels


def _compare_pics_by_species(
    target_signal: NDArray[np.float64],
    simulated_signal: NDArray[np.float64],
    species_labels: list[str],
    *,
    target_reference_median: float,
    simulation_reference_median: float,
) -> list[dict[str, Any]]:
    """Summarize globally normalized matched integrals by candidate species."""
    observed_relative = target_signal / target_reference_median
    simulated_relative = simulated_signal / simulation_reference_median
    result = []
    for species in sorted(set(species_labels)):
        if species == "unassigned":
            continue
        indices = [index for index, label in enumerate(species_labels) if label == species]
        if not indices:
            continue
        target_median = float(np.median(observed_relative[indices]))
        simulated_median = float(np.median(simulated_relative[indices]))
        result.append(
            {
                "projected_species_signature": species,
                "matched_columns": len(indices),
                "target_median_relative_pics": target_median,
                "simulation_median_relative_pics": simulated_median,
                "absolute_log_ratio_error": float(abs(np.log(target_median / simulated_median))),
            }
        )
    return result


def _render_candidate(
    candidate: dict[str, Any],
    pixel_scale_angstrom_per_pixel: float,
    output_shape: tuple[int, int],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Render one prototype and return image plus its projected atoms."""
    from atomvision.data.stemconv import STEMConv
    from jarvis.core.atoms import Atoms
    from pymatgen.core import Structure

    structure = Structure.from_dict(candidate["full_structure"])
    atoms = Atoms(
        lattice_mat=structure.lattice.matrix,
        coords=structure.frac_coords,
        elements=[site.specie.symbol for site in structure],
    )
    image, _, atom_pixels, atomic_numbers = STEMConv(output_size=list(output_shape)).simulate_surface(
        atoms,
        px_scale=pixel_scale_angstrom_per_pixel,
        rot=0,
        shift=[0, 0],
    )
    return (
        np.asarray(image, dtype=np.float64),
        np.asarray(atom_pixels, dtype=np.float64),
        np.asarray(atomic_numbers, dtype=np.int64),
    )


def reconstruct_image(
    image: NDArray[np.generic],
    possible_elements: list[str] | tuple[str, ...],
    *,
    database_path: str | Path = DEFAULT_DATABASE,
    space_group_model_path: str | Path = DEFAULT_SG_MODEL,
    element_count_model_path: str | Path = DEFAULT_COUNT_MODEL,
    forward_candidate_budget: int = 8,
    pixel_scales_angstrom_per_pixel: tuple[float, ...] = PIXEL_SCALES_ANGSTROM_PER_PIXEL,
) -> dict[str, Any]:
    """Predict labels, retrieve internal prototypes and rank renders for one image.

    Only the image and user-supplied element pool enter this function. The
    prototype search uses official training structures only to avoid possible
    overlap with held-out examples from external databases.
    """
    values = np.asarray(image)
    if values.ndim != 2 or min(values.shape) < 32 or not np.all(np.isfinite(values)):
        raise ValueError("image must be a finite 2D grayscale array, at least 32 by 32")
    if forward_candidate_budget < 1:
        raise ValueError("forward_candidate_budget must be positive")
    if not pixel_scales_angstrom_per_pixel or any(scale <= 0 for scale in pixel_scales_angstrom_per_pixel):
        raise ValueError("pixel scales must be a nonempty sequence of positive values")

    features = image_feature_groups(values)
    sg_artifact = joblib.load(space_group_model_path)
    count_artifact = joblib.load(element_count_model_path)
    if sg_artifact.get("target") != "space_group" or count_artifact.get("target") != "element_count":
        raise ValueError("model artifacts must be the saved space-group and element-count models")

    sg_model = sg_artifact["model"]
    sg_features = combine_feature_groups(features, tuple(sg_artifact["feature_groups"]))
    sg_probabilities = sg_model.predict_proba(sg_features.reshape(1, -1))[0]
    sg_order = np.argsort(sg_probabilities)[::-1]
    sg_suggestions = [
        {
            "space_group": int(sg_model.classes_[index]),
            "score_uncalibrated": float(sg_probabilities[index]),
        }
        for index in sg_order[:5]
    ]

    count_model = count_artifact["model"]
    count_features = combine_feature_groups(features, tuple(count_artifact["feature_groups"]))
    count_probabilities = count_model.predict_proba(count_features.reshape(1, -1))[0]
    count_order = np.argsort(count_probabilities)[::-1]
    count_rank = {
        int(count_model.classes_[index]): rank
        for rank, index in enumerate(count_order, start=1)
    }
    count_suggestions = [
        {
            "element_count": int(count_model.classes_[index]),
            "score_uncalibrated": float(count_probabilities[index]),
        }
        for index in count_order
    ]

    ranked_groups = [
        (int(sg_model.classes_[index]), float(sg_probabilities[index]))
        for index in sg_order[:5]
    ]
    retrieved = query_by_space_groups(
        database_path,
        ranked_groups,
        source_names=[INTERNAL_TRAIN_SOURCE],
    )
    element_filtered = filter_candidates_by_allowed_elements(retrieved, possible_elements)
    for candidate in element_filtered:
        candidate["element_count_rank"] = count_rank.get(int(candidate["species_count"]), 999)
        count_matches = np.flatnonzero(count_model.classes_ == int(candidate["species_count"]))
        candidate["element_count_score"] = (
            float(count_probabilities[count_matches[0]]) if len(count_matches) else 0.0
        )
    element_filtered.sort(
        key=lambda item: (
            int(item["classifier_rank"]),
            int(item["element_count_rank"]),
            -float(item["classifier_score"]),
            -float(item["element_count_score"]),
            str(item["prototype_id"]),
        )
    )
    shortlist = element_filtered[:forward_candidate_budget]
    if not shortlist:
        raise ValueError(
            "no internal training prototype matched the top-five space groups and allowed elements"
        )

    target_columns = detect_and_integrate_columns(values)
    results = []
    for candidate in shortlist:
        best: dict[str, Any] | None = None
        for pixel_scale in pixel_scales_angstrom_per_pixel:
            simulated, atom_pixels, atomic_numbers = _render_candidate(
                candidate, pixel_scale, values.shape
            )
            try:
                simulated_columns = detect_and_integrate_columns(simulated)
                population_distribution = compare_relative_weight_distributions(
                    target_columns.integrated_signal,
                    simulated_columns.integrated_signal,
                )
                population_distribution["target_relative_pics"] = (
                    target_columns.integrated_signal
                    / float(np.median(target_columns.integrated_signal))
                ).tolist()
                population_distribution["simulation_relative_pics"] = (
                    simulated_columns.integrated_signal
                    / float(np.median(simulated_columns.integrated_signal))
                ).tolist()
                geometry = align_projected_sites_to_peaks(
                    simulated_columns.centers_pixel,
                    target_columns.centers_pixel,
                    values.shape,
                    max_match_distance_pixel=5.0,
                    angle_step_degree=10,
                )
                if len(geometry.candidate_indices) < 3:
                    continue
                target_signal = target_columns.integrated_signal[geometry.peak_indices]
                simulated_signal = simulated_columns.integrated_signal[
                    geometry.candidate_indices
                ]
                target_median = float(np.median(target_columns.integrated_signal))
                simulation_median = float(np.median(simulated_columns.integrated_signal))
                matched_pics = None
                species_comparison = []
                species_labels = []
                if len(geometry.candidate_indices) >= 3:
                    matched_pics = _compare_matched_pics(
                        target_signal,
                        simulated_signal,
                        target_reference_median=target_median,
                        simulation_reference_median=simulation_median,
                    )
                    species_labels = _projected_species_by_peak(
                        atom_pixels,
                        atomic_numbers,
                        simulated_columns.centers_pixel[geometry.candidate_indices],
                        values.shape,
                    )
                    species_comparison = _compare_pics_by_species(
                        target_signal,
                        simulated_signal,
                        species_labels,
                        target_reference_median=target_median,
                        simulation_reference_median=simulation_median,
                    )
            except ValueError:
                continue
            matched_reliable = bool(
                matched_pics is not None
                and len(geometry.candidate_indices) >= 5
                and geometry.f1_score >= 0.5
            )
            distribution_reliable = bool(
                population_distribution["observed_column_count"] >= 5
                and population_distribution["predicted_column_count"] >= 5
            )
            score_mode = (
                "matched_pics"
                if matched_reliable
                else "pics_distribution"
                if distribution_reliable
                else "geometry_fallback"
            )
            fit = {
                "pics_comparison": {
                    "population_distribution": population_distribution,
                    "matched_columns": matched_pics,
                    "by_projected_species": species_comparison,
                    "matched_projected_species_signatures": species_labels,
                },
                "geometry_f1": float(geometry.f1_score),
                "geometry_peak_recall": float(geometry.peak_recall),
                "target_interior_column_count": len(target_columns.integrated_signal),
                "simulation_interior_column_count": len(simulated_columns.integrated_signal),
                "pics_scoring_reliable": score_mode != "geometry_fallback",
                "pics_score_mode": score_mode,
                "matched_geometry_distances_pixel": geometry.match_distances_pixel.tolist(),
                "rotation_degree": int(geometry.rotation_degree),
                "reflected": bool(geometry.reflected),
                "translation_pixel": list(geometry.translation_pixel),
                "pixel_scale_angstrom_per_pixel": float(pixel_scale),
                "field_of_view_angstrom": float(pixel_scale * (values.shape[1] - 1)),
            }
            def scale_fit_key(item: dict[str, Any]) -> tuple[int, float, float]:
                mode = item["pics_score_mode"]
                if mode == "matched_pics":
                    value = item["pics_comparison"]["matched_columns"][
                        "median_absolute_log_ratio_error"
                    ]
                    priority = 0
                elif mode == "pics_distribution":
                    value = item["pics_comparison"]["population_distribution"][
                        "log_relative_wasserstein"
                    ]
                    priority = 1
                else:
                    value = -item["geometry_f1"]
                    priority = 2
                return priority, float(value), -float(item["geometry_f1"])

            if best is None or scale_fit_key(fit) < scale_fit_key(best):
                best = fit
        results.append(
            {
                "prototype_id": candidate["prototype_id"],
                "source_record_id": candidate["source_record_id"],
                "formula": candidate["formula"],
                "element_symbols": sorted(json.loads(candidate["species_counts_json"])),
                "species_count": int(candidate["species_count"]),
                "space_group": int(candidate["space_group_number"]),
                "space_group_rank": int(candidate["classifier_rank"]),
                "space_group_score_uncalibrated": float(candidate["classifier_score"]),
                "element_count_rank": int(candidate["element_count_rank"]),
                "element_count_score_uncalibrated": float(candidate["element_count_score"]),
                "forward_fit": best,
                "forward_fit_failure": (
                    None if best is not None else "too few matched positive PICS columns"
                ),
                "lattice_lengths_angstrom": candidate["lattice_geometry"]["lengths_angstrom"],
                "lattice_angles_degree": candidate["lattice_geometry"]["angles_degree"],
            }
        )
    any_matched_pics = any(
        item["forward_fit"] is not None
        and item["forward_fit"]["pics_score_mode"] == "matched_pics"
        for item in results
    )
    any_distribution_pics = any(
        item["forward_fit"] is not None
        and item["forward_fit"]["pics_score_mode"] == "pics_distribution"
        for item in results
    )
    for item in results:
        item["ranking_basis"] = (
            "matched PICS-inspired relative column intensities"
            if any_matched_pics and item["forward_fit"] is not None and item["forward_fit"]["pics_score_mode"] == "matched_pics"
            else "PICS-inspired column-intensity distribution"
            if not any_matched_pics and any_distribution_pics and item["forward_fit"] is not None and item["forward_fit"]["pics_score_mode"] == "pics_distribution"
            else "geometry-only fallback; PICS match coverage is insufficient"
        )
    results.sort(
        key=lambda item: (
            0
            if any_matched_pics
            and item["forward_fit"] is not None
            and item["forward_fit"]["pics_score_mode"] == "matched_pics"
            else 1,
            item["forward_fit"]["pics_comparison"]["matched_columns"]["median_absolute_log_ratio_error"]
            if any_matched_pics and item["forward_fit"] is not None and item["forward_fit"]["pics_score_mode"] == "matched_pics"
            else item["forward_fit"]["pics_comparison"]["population_distribution"]["log_relative_wasserstein"]
            if not any_matched_pics and any_distribution_pics and item["forward_fit"] is not None and item["forward_fit"]["pics_score_mode"] == "pics_distribution"
            else -item["forward_fit"]["geometry_f1"] if item["forward_fit"] is not None else 0.0,
            -item["forward_fit"]["geometry_f1"] if item["forward_fit"] is not None else 0.0,
            item["space_group_rank"],
        )
    )
    return {
        "suggested_space_groups": sg_suggestions,
        "suggested_element_counts": count_suggestions,
        "possible_elements_input": sorted({str(symbol).capitalize() for symbol in possible_elements}),
        "candidate_counts": {
            "space_group_retrieval_internal_only": len(retrieved),
            "after_allowed_element_pool": len(element_filtered),
            "forward_simulated": len(shortlist),
        },
        "candidate_prototype_ids_after_element_filter": [
            candidate["prototype_id"] for candidate in element_filtered
        ],
        "forward_simulation": {
            "backend": "AtomVision STEMConv convolution approximation",
            "score": "matched column-wise relative PICS when geometry registration is reliable; otherwise compare full relative PICS distributions",
            "pics_ranking_mode": "matched" if any_matched_pics else "distribution" if any_distribution_pics else "geometry fallback",
            "pics_ranking_reliable": any_matched_pics or any_distribution_pics,
            "reliability_rules": {
                "matched": "at least five matched columns and geometry F1 at least 0.5",
                "distribution": "at least five integrated columns in both input and simulation",
                "otherwise": "geometry-only fallback",
            },
            "lattice_scale_fit": True,
            "scale_values_angstrom_per_pixel": list(pixel_scales_angstrom_per_pixel),
            "registration": "detected column-center point patterns; fitted on geometry alone, without pixel intensities",
            "note": "Relative PICS-inspired values are not absolute scattering cross sections; simulator fidelity and physical image scale remain unvalidated.",
        },
        "ranked_candidates": results,
    }
