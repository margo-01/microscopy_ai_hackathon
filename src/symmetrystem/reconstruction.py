"""Small CPU inference path from a STEM image to ranked structural prototypes."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from pymatgen.core import Element
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from symmetrystem.features import combine_feature_groups, image_feature_groups
from symmetrystem.lattice_matching import pair_distance_profile_error, tiled_projected_columns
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
from symmetrystem.substitution import (
    ImageColumns,
    common_cell_pattern_correlation,
    lattice_parameters,
    measure_translation_lattice,
    prior_adjusted_score,
    screen_framework,
    strained_structure,
    substituted,
)

DEFAULT_DATABASE = Path("artifacts/structural_library/internal_training.sqlite")
DEFAULT_SG_MODEL = Path("artifacts/model_baselines/space_group_pairwise_experiment.joblib")
DEFAULT_COUNT_MODEL = Path("artifacts/model_baselines/element_count_pairwise_experiment.joblib")
INTERNAL_TRAIN_SOURCE = "microscopygpt_c2db_stem"
# None searches every source in the library: training structures plus the
# imported JARVIS-DFT-2D and 2DMatPedia records.
LIBRARY_SOURCES: tuple[str, ...] | None = None
# Frameworks for substitution come from this many top-ranked space groups (all
# groups only if none fits); the screen is cheap, and the classifier's top 5
# missed the true group in about 10% of grouped cross-validation images.
SUBSTITUTION_SPACE_GROUPS = 10
# Provisional acceptance test for calling the top candidate a known structure.
# Illustrative values from three test images; tune on validation images.
# Tuned on 240 validation images with all elements supplied, counting a top-3
# answer that contains the truth as right (the user wants top 3 when unsure);
# see DECISIONS.md and scripts/tune_validation_decision.py.
ACCEPTANCE_RULES = {
    "minimum_geometry_f1": 0.6,
    "maximum_brightness_error": 0.50,
    "maximum_pattern_error": 0.06,
}
# Weight of the cell-averaged pattern error (1 - correlation) in the final score,
# the penalty used when no pattern correlation exists, and the final-score
# margin below which a different passing structure makes the answer ambiguous.
PATTERN_WEIGHT = 50.0
MISSING_PATTERN_ERROR = 0.02
# Wide on purpose: the scores separate close candidates poorly, so a runner-up
# within 0.2 makes the answer a top 3 rather than a single structure.
AMBIGUITY_MARGIN = 0.20
TOP_GUESSES = 3
ATOMVISION_POWER_FACTOR = 1.7
# The dataset-generation settings supplied by the user specify px_scale=0.05.
# Keep the physical scale fixed; searching it was previously producing a larger,
# denser rendered field unrelated to the known image-generation setting.
PIXEL_SCALES_ANGSTROM_PER_PIXEL = (0.05,)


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
        "mean_absolute_log_ratio_error": float(np.mean(np.abs(log_difference))),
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


SCORE_MODE_PRIORITY = {"matched_pics": 0, "pics_distribution": 1, "geometry_fallback": 2}


def _forward_fit_key(fit: dict[str, Any] | None) -> tuple[int, float, float]:
    """Sort key for a forward fit: score tier, then that tier's own score.

    Each tier is compared only on its own measure (lower is better):
    matched PICS on the mean absolute log ratio, distribution PICS on the
    Wasserstein distance, geometry fallback on negative F1. Unscored candidates
    come last. Geometry F1 (higher better) breaks ties.
    """
    if fit is None:
        return 3, 0.0, 0.0
    mode = fit["pics_score_mode"]
    f1 = float(fit["geometry_f1"])
    if mode == "matched_pics":
        value = fit["pics_comparison"]["matched_columns"]["mean_absolute_log_ratio_error"]
    elif mode == "pics_distribution":
        value = fit["pics_comparison"]["population_distribution"]["log_relative_wasserstein"]
    else:
        value = -f1
    return SCORE_MODE_PRIORITY[mode], float(value), -f1


def _prescreen_error(
    candidate: dict[str, Any],
    image_columns_angstrom: NDArray[np.float64],
    field_angstrom: float,
) -> float:
    """Pair-distance profile error between image columns and a candidate (no render)."""
    from pymatgen.core import Structure

    structure = Structure.from_dict(candidate["full_structure"])
    columns = tiled_projected_columns(
        structure.lattice.matrix,
        structure.cart_coords,
        np.asarray([site.specie.Z for site in structure]),
        field_angstrom,
    )
    return pair_distance_profile_error(image_columns_angstrom, columns)


def _detect_columns_with_threshold_fallback(image: NDArray[np.float64]):
    """Detect usable columns, relaxing the peak threshold only on failure."""
    last_error: ValueError | None = None
    for threshold in (0.15, 0.12, 0.10, 0.08, 0.06):
        try:
            measured = detect_and_integrate_columns(
                image,
                threshold_fraction=threshold,
                # Locate peaks at the frame edge too; Voronoi cells touching
                # the edge are still excluded from quantitative PICS below.
                exclude_border=False,
            )
        except ValueError as error:
            last_error = error
            continue
        if len(measured.integrated_signal) >= 2:
            return measured, threshold
    if last_error is not None:
        raise last_error
    raise ValueError("peak detection did not return at least two usable columns")


def _lattice_basis_pixel(columns: Any, pixel_scale: float) -> NDArray[np.float64] | None:
    """Measured column lattice in (x, y) pixels, or None."""
    points = np.asarray(columns.detected_centers_pixel, dtype=np.float64)[:, ::-1] * pixel_scale
    basis = measure_translation_lattice(points, pixel_scale * 255.0)
    return None if basis is None else basis / pixel_scale


def _pattern_correlation(
    image: NDArray[np.float64],
    image_basis_pixel: NDArray[np.float64] | None,
    render: NDArray[np.float64],
    render_columns: Any,
    pixel_scale: float,
) -> tuple[float | None, str]:
    """Cell-averaged pattern correlation of a render with the input, and its status.

    Status: "compared"; "lattice_mismatch" when the render's lattice is not a
    sub- or supercell of the input's; "not_measured" when either lattice could
    not be measured, which says nothing against the candidate.
    """
    if image_basis_pixel is None:
        return None, "not_measured"
    render_basis = _lattice_basis_pixel(render_columns, pixel_scale)
    if render_basis is None:
        return None, "not_measured"
    return common_cell_pattern_correlation(image, image_basis_pixel, render, render_basis)


def _geometry_points(
    columns: Any, image_shape: tuple[int, int], margin_pixel: float = 2.0
) -> tuple[NDArray[np.float64], dict[int, int]]:
    """Detected column centres for registration, and a map to interior-column indices.

    Peaks within ``margin_pixel`` of the frame are clipped maxima and are left
    out. The map sends a returned point's index to its row in
    ``columns.integrated_signal`` when that column is interior.
    """
    interior_index = getattr(columns, "interior_index", None)
    if interior_index is None:
        centers = np.asarray(columns.centers_pixel, dtype=np.float64)
        return centers, {index: index for index in range(len(centers))}
    detected = np.asarray(columns.detected_centers_pixel, dtype=np.float64)
    limits = np.asarray(image_shape, dtype=np.float64) - 1 - margin_pixel
    keep = np.flatnonzero(np.all((detected >= margin_pixel) & (detected <= limits), axis=1))
    interior_row = {int(detected_index): row for row, detected_index in enumerate(interior_index)}
    mapping = {
        point: interior_row[int(detected_index)]
        for point, detected_index in enumerate(keep)
        if int(detected_index) in interior_row
    }
    return detected[keep], mapping


def _lattice_alignment_poses(
    simulated_points: NDArray[np.float64], target_points: NDArray[np.float64]
) -> list[tuple[float, bool]]:
    """Rotations (degrees, reflected) that carry the render's lattice onto the input's.

    Both point sets are in pixels (row, column). Their translation lattices are
    measured; every input lattice vector about as long as the render's shortest
    one gives an exact candidate angle, with and without the column mirror used
    by ``align_projected_sites_to_peaks``. This covers angles the 10-degree grid
    misses, such as 45 degrees.
    """
    # The lattice finder works in angstrom; directions are unchanged by scaling.
    scale = PIXEL_SCALES_ANGSTROM_PER_PIXEL[0]
    field = scale * 255.0
    render_basis = measure_translation_lattice(simulated_points * scale, field)
    input_basis = measure_translation_lattice(target_points * scale, field)
    if render_basis is None or input_basis is None:
        return []
    reference = render_basis[0]
    length = float(np.linalg.norm(reference))
    combos = np.asarray([(m, n) for m in range(-3, 4) for n in range(-3, 4) if (m, n) != (0, 0)])
    vectors = combos @ input_basis
    vectors = vectors[np.abs(np.linalg.norm(vectors, axis=1) / length - 1) < 0.1]
    poses: set[tuple[float, bool]] = set()
    for reflected in (False, True):
        source = np.asarray([reference[0], -reference[1]]) if reflected else reference
        for vector in vectors:
            angle = np.degrees(
                np.arctan2(source[0] * vector[1] - source[1] * vector[0], source @ vector)
            )
            poses.add((round(float(angle) % 360.0, 1), reflected))
    return sorted(poses)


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
    image, _, atom_pixels, atomic_numbers = STEMConv(
        output_size=list(output_shape),
        power_factor=ATOMVISION_POWER_FACTOR,
    ).simulate_surface(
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


def _substitution_shortlist(
    target_columns: Any,
    pool: list[str] | tuple[str, ...] | None,
    all_ranked_groups: list[tuple[int, float]],
    count_probability: dict[int, float],
    count_rank: dict[int, int],
    *,
    database_path: str | Path,
    library_sources: tuple[str, ...] | None,
    exclude_formulas: set[str] | frozenset[str],
    require_all_pool_elements: bool,
    budget: int,
    pixel_scale: float,
    image_shape: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Screen library frameworks with pool elements substituted in; no rendering.

    Frameworks come from the ``SUBSTITUTION_SPACE_GROUPS`` top predicted space
    groups (all groups if none fits), regardless of their own elements, with at most as many distinct
    elements as the pool. Each is strained onto the lattice measured from the
    image's columns, and every chemistry-ranked assignment of pool elements is
    scored against the image columns plus priors (see ``prior_adjusted_score``).
    Returns the rendered shortlist (best per formula and framework space group),
    the full ordered list, and a summary.
    """
    field = pixel_scale * (max(image_shape) - 1)
    points = target_columns.detected_centers_pixel[:, ::-1] * pixel_scale
    interior = target_columns.centers_pixel[:, ::-1] * pixel_scale
    basis = measure_translation_lattice(points, field)
    summary: dict[str, Any] = {"image_lattice": None, "frameworks_screened": 0, "assignments_scored": 0}
    if basis is None:
        summary["status"] = "image lattice could not be measured; substitution skipped"
        return [], [], summary
    a, b, gamma = lattice_parameters(basis)
    summary["image_lattice"] = {
        "a_angstrom": a,
        "b_angstrom": b,
        "gamma_degree": gamma,
        "meaning": "smallest cell of the visible columns; the crystal cell may be larger",
    }
    image = ImageColumns(points, interior, target_columns.integrated_signal, field, basis)
    pool_size = None if pool is None else len({str(symbol).capitalize() for symbol in pool})
    screened: list[tuple[float, dict[str, Any], dict[str, Any], Any]] = []
    from pymatgen.core import Structure

    for groups, mode in (
        (all_ranked_groups[:SUBSTITUTION_SPACE_GROUPS], "substitution_top_ranked_sg"),
        (all_ranked_groups[SUBSTITUTION_SPACE_GROUPS:], "substitution_all_ranked_sg"),
    ):
        rows = [
            row
            for row in query_by_space_groups(database_path, groups, source_names=library_sources)
            if row["formula"] not in exclude_formulas
            and (
                pool_size is None
                or (
                    int(row["species_count"]) == pool_size
                    if require_all_pool_elements
                    else int(row["species_count"]) <= pool_size
                )
            )
        ]
        for row in rows:
            structure = Structure.from_dict(row["full_structure"])
            for item in screen_framework(structure, pool, image):
                count = len(item["mapping"])
                total = prior_adjusted_score(
                    item,
                    space_group_rank=int(row["classifier_rank"]),
                    element_count_probability=count_probability.get(count, 0.0),
                    space_group_probability=float(row["classifier_score"]),
                )
                screened.append((total, row, item, structure))
        summary["frameworks_screened"] += len(rows)
        summary["mode"] = mode
        if screened:
            break
    summary["assignments_scored"] = len(screened)
    if not screened:
        summary["status"] = "no framework fits the measured lattice within 20% strain"
        return [], [], summary
    screened.sort(key=lambda entry: (entry[0], str(entry[1]["prototype_id"])))

    ordered: list[dict[str, Any]] = []
    shortlist: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for total, row, item, structure in screened:
        key = (item["formula"], int(row["space_group_number"]))
        if key in seen:
            continue
        seen.add(key)
        changes = "+".join(f"{old}>{new}" for old, new in sorted(item["mapping"].items()) if old != new)
        candidate = {
            "prototype_id": f"{row['prototype_id']}|{changes or 'unchanged'}",
            "formula": item["formula"],
            "shortlist_score": total,
        }
        ordered.append(candidate)
        if len(shortlist) >= budget:
            continue
        predicted = substituted(strained_structure(structure, item["lattice_fit"].stretch), item["mapping"])
        counts: dict[str, int] = {}
        for site in predicted:
            counts[site.specie.symbol] = counts.get(site.specie.symbol, 0) + 1
        element_count = len(counts)
        screen = item["screen"]
        candidate.update(
            {
                "source_record_id": row["source_record_id"],
                "source_name": row["source_name"],
                "species_counts_json": json.dumps(dict(sorted(counts.items()))),
                "species_count": element_count,
                "space_group_number": int(row["space_group_number"]),
                "classifier_rank": int(row["classifier_rank"]),
                "classifier_score": float(row["classifier_score"]),
                "full_structure": predicted.as_dict(),
                "lattice_geometry": {
                    "lengths_angstrom": list(predicted.lattice.abc),
                    "angles_degree": list(predicted.lattice.angles),
                },
                "element_count_tier": "substitution",
                "element_count_rank": count_rank.get(element_count, 999),
                "element_count_score": count_probability.get(element_count, 0.0),
                "count_fallback_reason": None,
                "substitution": {
                    "framework_prototype_id": row["prototype_id"],
                    "framework_formula": row["formula"],
                    "element_mapping": item["mapping"],
                    "substitution_cost": item["substitution_cost"],
                    "charge_balanced": item["charge_balanced"],
                    "max_principal_strain": item["lattice_fit"].max_principal_strain,
                    "screen_geometry_f1": screen.geometry_f1,
                    "screen_brightness_error": screen.intensity_error,
                    "screen_score": screen.score,
                    "prior_penalty": total - screen.score,
                    "prior_adjusted_score": total,
                },
            }
        )
        shortlist.append(candidate)
    summary["distinct_formula_and_space_group_candidates"] = len(ordered)
    summary["status"] = "ok"
    return shortlist, ordered, summary


def _brightness_error(item: dict[str, Any]) -> float | None:
    """Relative column-brightness error: the smaller of the two estimates.

    One estimate pairs the render's measured columns with the input's; the other
    (from the substitution screen) pairs the candidate's tiled columns, weighted
    by Z^1.7 sums, with the input's measured integrals. Pairing errors in the
    render (wrong pose, edge or spurious peaks) inflate the first: on 240
    validation images it exceeded 0.7 for a tenth of correct candidates whose
    screen error was small. Requiring both to disagree before rejecting raised
    answers containing the truth from 144 to 166 and cut wrong answers from 58
    to 48 (DECISIONS.md).
    """
    fit = item.get("forward_fit") or {}
    matched = (fit.get("pics_comparison") or {}).get("matched_columns")
    estimates = [
        matched["mean_absolute_log_ratio_error"] if matched is not None else None,
        (item.get("substitution") or {}).get("screen_brightness_error"),
    ]
    available = [float(value) for value in estimates if value is not None]
    return min(available) if available else None


def _acceptance_failures(item: dict[str, Any]) -> list[str]:
    """Reasons a ranked candidate fails ``ACCEPTANCE_RULES``; empty when it passes.

    Positions: the render's detected columns must register on the input's with
    geometry F1 at or above the minimum. Brightness: the mean absolute log
    ratio of relative column brightness must be at or below the maximum, as
    the smaller of the render-matched and screen estimates (see
    ``_brightness_error``). With neither available the candidate fails. Pattern: 1 - the
    cell-averaged correlation of render and input, on their common cell, must
    not exceed the maximum. A render whose lattice is not a sub- or supercell of
    the input's fails; a lattice that could not be measured does not count.
    """
    fit = item.get("forward_fit")
    if fit is None:
        return ["the render could not be scored"]
    reasons = []
    if fit["geometry_f1"] < ACCEPTANCE_RULES["minimum_geometry_f1"]:
        reasons.append(f"geometry F1 {fit['geometry_f1']:.2f} is below the minimum")
    brightness = _brightness_error(item)
    if brightness is None:
        reasons.append("no brightness comparison was possible")
    elif brightness > ACCEPTANCE_RULES["maximum_brightness_error"]:
        reasons.append(f"brightness error {brightness:.3f} is above the maximum")
    correlation = fit.get("pattern_correlation")
    if correlation is None:
        # Only a lattice that is not the input's counts against the candidate;
        # a lattice that could not be measured is no evidence either way.
        if fit.get("pattern_status", "lattice_mismatch") == "lattice_mismatch":
            reasons.append("the render's lattice is not a sub- or supercell of the input's")
    elif 1.0 - correlation > ACCEPTANCE_RULES["maximum_pattern_error"]:
        reasons.append(f"cell-averaged pattern error {1.0 - correlation:.4f} is above the maximum")
    return reasons


def _final_score(item: dict[str, Any]) -> float:
    """Image agreement plus chemistry/classifier priors, for ordering accepted renders.

    (1 - geometry F1) + brightness error + PATTERN_WEIGHT x pattern error +
    prior penalty; lower is better. Geometry F1 comes from the substitution
    screen when available, because it tiles the whole lattice and has no
    frame-edge losses. Brightness comes from matched render columns, else the
    screen. The pattern error is 1 - the cell-averaged correlation of render and
    input, which is the only term that sees light columns.
    """
    fit = item["forward_fit"]
    substitution = item.get("substitution") or {}
    geometry_f1 = substitution.get("screen_geometry_f1", fit["geometry_f1"])
    brightness = _brightness_error(item) or 0.0
    correlation = fit.get("pattern_correlation")
    pattern_error = MISSING_PATTERN_ERROR if correlation is None else max(0.0, 1.0 - correlation)
    return (
        (1.0 - float(geometry_f1))
        + float(brightness)
        + PATTERN_WEIGHT * pattern_error
        + float(substitution.get("prior_penalty", item["shortlist_score"]))
    )


def _filter_by_pool(
    rows: list[dict[str, Any]], pool: list[str] | None, require_all: bool = False
) -> list[dict[str, Any]]:
    """Library rows whose elements are all in the pool; every row when no pool is given.

    With ``require_all`` a row must also contain every pool element.
    """
    if pool is None:
        return list(rows)
    kept = filter_candidates_by_allowed_elements(rows, pool)
    if require_all:
        kept = [row for row in kept if int(row["species_count"]) == len(set(pool))]
    return kept


def _distinct_passing(
    results: list[dict[str, Any]], limit: int, *, require_passing: bool = True
) -> list[dict[str, Any]]:
    """Up to ``limit`` candidates in order (passing ones only, by default), one per structure."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    kept: list[tuple[dict[str, Any], Any]] = []
    for item in results:
        if require_passing and not item.get("passes_acceptance_rules"):
            continue
        structure = Structure.from_dict(item["predicted_structure"])
        if any(matcher.fit(structure, other) for _, other in kept):
            continue
        kept.append((item, structure))
        if len(kept) >= limit:
            break
    return [item for item, _ in kept]


def _guess(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "formula": item["formula"],
        "space_group": item["space_group"],
        "final_score": item.get("final_score"),
        "passes_acceptance_rules": bool(item.get("passes_acceptance_rules")),
        "predicted_structure": item["predicted_structure"],
        "framework_formula": (item.get("substitution") or {}).get("framework_formula"),
    }


def _decide(results: list[dict[str, Any]], *, always_guess: bool = False) -> dict[str, Any]:
    """Accepted, ambiguous (with the top guesses) or unknown, from the ranked renders.

    Unknown: the top render fails ``ACCEPTANCE_RULES``. Ambiguous: a different
    structure also passes with a final score within ``AMBIGUITY_MARGIN``; the
    best ``TOP_GUESSES`` distinct passing structures are returned. Accepted:
    the top render passes and no different structure comes that close.

    With ``always_guess`` (used when no elements were supplied) the decision
    is never accepted: it lists the best three distinct ranked structures,
    marked ``guesses_are_low_confidence``, as "ambiguous" when the top one
    passes the rules and "unknown" otherwise. On 240 validation images the 35
    no-element answers that would have been accepted were all wrong, because
    relative brightness fixes ratios of Z, not which elements are present.
    """
    top = results[0] if results else None
    reasons = ["no candidate was ranked"] if top is None else _acceptance_failures(top)
    rules = {
        **ACCEPTANCE_RULES,
        "ambiguity_margin": AMBIGUITY_MARGIN,
        "pattern_weight": PATTERN_WEIGHT,
    }
    if reasons:
        guesses = (
            [_guess(item) for item in _distinct_passing(results, TOP_GUESSES, require_passing=False)]
            if always_guess and results
            else []
        )
        return {
            "status": "unknown",
            "predicted_structure": None,
            "predicted_formula": None,
            "top_guesses": guesses,
            "guesses_are_low_confidence": bool(guesses),
            "margin_to_next_structure": None,
            "reasons_for_unknown": reasons,
            "rules": rules,
            "rules_are_provisional": True,
        }
    if always_guess:
        guesses = _distinct_passing(results, TOP_GUESSES, require_passing=False)
        return {
            "status": "ambiguous",
            "predicted_structure": top["predicted_structure"],
            "predicted_formula": top["formula"],
            "top_guesses": [_guess(item) for item in guesses],
            "guesses_are_low_confidence": True,
            "margin_to_next_structure": None,
            "reasons_for_unknown": [],
            "rules": rules,
            "rules_are_provisional": True,
        }
    distinct = _distinct_passing(results, TOP_GUESSES)
    margin = (
        float(distinct[1]["final_score"] - distinct[0]["final_score"]) if len(distinct) > 1 else None
    )
    ambiguous = margin is not None and margin < AMBIGUITY_MARGIN
    return {
        "status": "ambiguous" if ambiguous else "accepted",
        "predicted_structure": top["predicted_structure"],
        "predicted_formula": top["formula"],
        "top_guesses": [_guess(item) for item in (distinct if ambiguous else distinct[:1])],
        "guesses_are_low_confidence": False,
        "margin_to_next_structure": margin,
        "reasons_for_unknown": [],
        "rules": rules,
        "rules_are_provisional": True,
    }


@lru_cache(maxsize=4)
def _load_model(path: str | Path) -> dict[str, Any]:
    """Load a saved classifier once per process; loading the forest takes about 0.8 s.

    shortcut: a model file rewritten while the process runs is not reloaded; restart the process.
    """
    return joblib.load(path)


def reconstruct_image(
    image: NDArray[np.generic],
    possible_elements: list[str] | tuple[str, ...] | None,
    *,
    database_path: str | Path = DEFAULT_DATABASE,
    space_group_model_path: str | Path = DEFAULT_SG_MODEL,
    element_count_model_path: str | Path = DEFAULT_COUNT_MODEL,
    forward_candidate_budget: int = 10,
    pixel_scales_angstrom_per_pixel: tuple[float, ...] = PIXEL_SCALES_ANGSTROM_PER_PIXEL,
    library_sources: tuple[str, ...] | None = LIBRARY_SOURCES,
    allow_substitution: bool = True,
    exclude_formulas: set[str] | frozenset[str] = frozenset(),
    require_all_pool_elements: bool = True,
) -> dict[str, Any]:
    """Predict labels, retrieve internal prototypes and rank renders for one image.

    Only the image and user-supplied element pool enter this function. By
    default the prototype search covers every library source (training
    structures, JARVIS-DFT-2D and 2DMatPedia); pass ``library_sources`` to
    restrict it, e.g. ``(INTERNAL_TRAIN_SOURCE,)``.

    With ``allow_substitution`` (default), library frameworks from the
    predicted space groups are tried with pool elements substituted onto their
    sites and their cell strained to the lattice measured from the image; see
    ``_substitution_shortlist``. If that finds nothing, or is switched off,
    only library structures whose own elements are all in the pool are used:
    candidates matching the top-ranked element count form the primary tier, and
    alternate counts are considered only when that tier is empty across all
    ranked space groups. The top candidate is then accepted as a known
    structure or marked unknown by ``ACCEPTANCE_RULES``.

    ``possible_elements`` may be None or empty when the elements are not known
    at all (an exception; normally the user supplies them). Library structures
    are then fitted to the image lattice with their own elements, unchanged,
    and the decision always lists up to three guesses, flagged as low
    confidence when none passes the acceptance rules.

    ``require_all_pool_elements`` (default True, the normal mode) treats the
    pool as the exact element set: candidates must contain every pool element,
    in any stoichiometry. The challenge allows this: the user may supply all
    elements present, just not the stoichiometry. Pass False when the list
    holds only possible elements; candidates may then use any subset of it.

    ``exclude_formulas`` (reduced formulas) removes library structures from
    the search, for leave-one-out tests of unknown compounds; it never removes
    a substituted candidate made from a different source compound.
    """
    values = np.asarray(image)
    if values.ndim != 2 or min(values.shape) < 32 or not np.all(np.isfinite(values)):
        raise ValueError("image must be a finite 2D grayscale array, at least 32 by 32")
    if forward_candidate_budget < 1:
        raise ValueError("forward_candidate_budget must be positive")
    if not pixel_scales_angstrom_per_pixel or any(scale <= 0 for scale in pixel_scales_angstrom_per_pixel):
        raise ValueError("pixel scales must be a nonempty sequence of positive values")

    if isinstance(possible_elements, str):
        raise TypeError("possible_elements must be a list or tuple of element symbols, or None")
    elements_supplied = bool(possible_elements)
    pool = list(possible_elements) if elements_supplied else None
    features = image_feature_groups(values)
    sg_artifact = _load_model(space_group_model_path)
    count_artifact = _load_model(element_count_model_path)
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

    all_ranked_groups = [
        (int(sg_model.classes_[index]), float(sg_probabilities[index]))
        for index in sg_order
    ]
    target_columns, target_detection_threshold = _detect_columns_with_threshold_fallback(values)
    preferred_element_count = int(count_suggestions[0]["element_count"])
    count_probability = {
        int(item["element_count"]): float(item["score_uncalibrated"]) for item in count_suggestions
    }
    shortlist: list[dict[str, Any]] = []
    substitution_summary: dict[str, Any] = {"status": "not attempted"}
    if allow_substitution:
        shortlist, element_filtered, substitution_summary = _substitution_shortlist(
            target_columns,
            pool,
            all_ranked_groups,
            count_probability,
            count_rank,
            database_path=database_path,
            library_sources=library_sources,
            exclude_formulas=exclude_formulas,
            require_all_pool_elements=require_all_pool_elements,
            budget=forward_candidate_budget,
            pixel_scale=pixel_scales_angstrom_per_pixel[0],
            image_shape=values.shape,
        )
    if shortlist:
        retrieval_mode = substitution_summary["mode"]
        retrieved = element_filtered
        preferred_top_five = []
        preferred_all_groups_count = None
        count_fallback_used = False
        fallback_element_count = None
        candidate_pool_before_count_tiering = substitution_summary["assignments_scored"]
        field_angstrom = pixel_scales_angstrom_per_pixel[0] * (max(values.shape) - 1)
        image_columns_angstrom = target_columns.detected_centers_pixel * pixel_scales_angstrom_per_pixel[0]
        for candidate in shortlist:
            try:
                candidate["prescreen_error"] = _prescreen_error(
                    candidate, image_columns_angstrom, field_angstrom
                )
            except (ValueError, KeyError, np.linalg.LinAlgError):
                candidate["prescreen_error"] = 1.0
    else:
        ranked_groups = all_ranked_groups[:5]
        top_five_retrieved = [
            row
            for row in query_by_space_groups(database_path, ranked_groups, source_names=library_sources)
            if row["formula"] not in exclude_formulas
        ]
        top_five_element_filtered = _filter_by_pool(top_five_retrieved, pool, require_all_pool_elements)
        preferred_element_count = int(count_suggestions[0]["element_count"])
        preferred_top_five = [
            candidate
            for candidate in top_five_element_filtered
            if int(candidate["species_count"]) == preferred_element_count
        ]

        # The highest-ranked element count defines the primary candidate tier.
        # Search all SG model classes for that count before considering another
        # count, so a weak SG rank cannot silently outrank the model's count result.
        count_fallback_used = False
        fallback_element_count: int | None = None
        preferred_all_groups_count: int | None = None
        candidate_pool_before_count_tiering = len(top_five_element_filtered)
        if preferred_top_five:
            retrieved = top_five_retrieved
            element_filtered = preferred_top_five
            retrieval_mode = "top_five_sg_preferred_element_count"
        else:
            retrieved = [
                row
                for row in query_by_space_groups(
                    database_path, all_ranked_groups, source_names=library_sources
                )
                if row["formula"] not in exclude_formulas
            ]
            all_groups_element_filtered = _filter_by_pool(retrieved, pool, require_all_pool_elements)
            candidate_pool_before_count_tiering = len(all_groups_element_filtered)
            preferred_all_groups = [
                candidate
                for candidate in all_groups_element_filtered
                if int(candidate["species_count"]) == preferred_element_count
            ]
            preferred_all_groups_count = len(preferred_all_groups)
            if preferred_all_groups:
                element_filtered = preferred_all_groups
                retrieval_mode = "all_ranked_sg_preferred_element_count"
            else:
                # If no structure at the model-preferred count exists in the
                # allowed internal library, use the next ranked count that does.
                element_filtered = []
                for suggestion in count_suggestions[1:]:
                    alternate_count = int(suggestion["element_count"])
                    alternate_candidates = [
                        candidate
                        for candidate in all_groups_element_filtered
                        if int(candidate["species_count"]) == alternate_count
                    ]
                    if alternate_candidates:
                        element_filtered = alternate_candidates
                        fallback_element_count = alternate_count
                        count_fallback_used = True
                        break
                retrieval_mode = "alternate_element_count_library_fallback"

        if not element_filtered:
            # Preserve the previous no-candidate error with a more diagnostic cause.
            raise ValueError(
                "no library prototype matched any ranked space group, "
                "allowed element, or predicted element-count fallback"
            )

        for candidate in element_filtered:
            candidate["element_count_tier"] = (
                "alternate_count_fallback" if count_fallback_used else "model_preferred_count"
            )
            candidate["element_count_rank"] = count_rank.get(int(candidate["species_count"]), 999)
            count_matches = np.flatnonzero(count_model.classes_ == int(candidate["species_count"]))
            candidate["element_count_score"] = (
                float(count_probabilities[count_matches[0]]) if len(count_matches) else 0.0
            )
        # Order the tier by a cheap image-based geometry screen before rendering:
        # with the known pixel scale, compare pair distances between detected image
        # columns and each candidate's tiled projected columns. SG rank only breaks
        # ties, so the render budget is not spent on arbitrary members of one group.
        prescreen_scale = pixel_scales_angstrom_per_pixel[0]
        field_angstrom = prescreen_scale * (max(values.shape) - 1)
        image_columns_angstrom = target_columns.detected_centers_pixel * prescreen_scale
        for candidate in element_filtered:
            try:
                candidate["prescreen_error"] = _prescreen_error(
                    candidate, image_columns_angstrom, field_angstrom
                )
            except (ValueError, KeyError, np.linalg.LinAlgError):
                candidate["prescreen_error"] = 1.0
        element_filtered.sort(
            key=lambda item: (
                float(item["prescreen_error"]),
                int(item["classifier_rank"]),
                str(item["prototype_id"]),
            )
        )
        for candidate in element_filtered:
            candidate["count_fallback_reason"] = (
                "no allowed internal prototype with the model-preferred element count "
                f"({preferred_element_count}) across all ranked SGs; using next available count"
                if count_fallback_used
                else None
            )
        for candidate in element_filtered:
            candidate["shortlist_score"] = float(candidate["prescreen_error"])
        shortlist = element_filtered[:forward_candidate_budget]
        if not shortlist:
            raise ValueError(
                "no library prototype matched any ranked space group and allowed elements"
            )

    # Input lattice, for the cell-averaged pattern that compares light columns
    # single peaks cannot show (see ``common_cell_pattern_correlation``).
    image_basis_pixel = _lattice_basis_pixel(target_columns, pixel_scales_angstrom_per_pixel[0])
    results = []
    for candidate in shortlist:
        best: dict[str, Any] | None = None
        for pixel_scale in pixel_scales_angstrom_per_pixel:
            simulated, atom_pixels, atomic_numbers = _render_candidate(
                candidate, pixel_scale, values.shape
            )
            try:
                simulated_columns, simulation_detection_threshold = (
                    _detect_columns_with_threshold_fallback(simulated)
                )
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
                # Register on every detected column (edge cells included), so
                # a large lattice in the small field still has enough points;
                # brightness is compared only on pairs of interior columns.
                simulated_points, simulated_interior = _geometry_points(
                    simulated_columns, values.shape
                )
                target_points, target_interior = _geometry_points(target_columns, values.shape)
                geometry = align_projected_sites_to_peaks(
                    simulated_points,
                    target_points,
                    values.shape,
                    max_match_distance_pixel=5.0,
                    angle_step_degree=10,
                    extra_poses=_lattice_alignment_poses(simulated_points, target_points),
                )
                interior_pairs = [
                    (simulated_interior[candidate], target_interior[peak])
                    for candidate, peak in zip(
                        geometry.candidate_indices, geometry.peak_indices, strict=True
                    )
                    if candidate in simulated_interior and peak in target_interior
                ]
                simulated_matched = np.asarray([pair[0] for pair in interior_pairs], dtype=np.int64)
                target_matched = np.asarray([pair[1] for pair in interior_pairs], dtype=np.int64)
                target_signal = target_columns.integrated_signal[target_matched]
                simulated_signal = simulated_columns.integrated_signal[simulated_matched]
                target_median = float(np.median(target_columns.integrated_signal))
                simulation_median = float(np.median(simulated_columns.integrated_signal))
                matched_pics = None
                species_comparison = []
                species_labels = []
                if len(interior_pairs) >= 3:
                    matched_pics = _compare_matched_pics(
                        target_signal,
                        simulated_signal,
                        target_reference_median=target_median,
                        simulation_reference_median=simulation_median,
                    )
                    species_labels = _projected_species_by_peak(
                        atom_pixels,
                        atomic_numbers,
                        simulated_columns.centers_pixel[simulated_matched],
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
                and len(interior_pairs) >= 5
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
                "target_peak_threshold_fraction": float(target_detection_threshold),
                "simulation_peak_threshold_fraction": float(simulation_detection_threshold),
                "pics_scoring_reliable": score_mode != "geometry_fallback",
                "pics_score_mode": score_mode,
                "matched_geometry_distances_pixel": geometry.match_distances_pixel.tolist(),
                "rotation_degree": float(geometry.rotation_degree),
                "reflected": bool(geometry.reflected),
                "translation_pixel": list(geometry.translation_pixel),
                "pixel_scale_angstrom_per_pixel": float(pixel_scale),
                "field_of_view_angstrom": float(pixel_scale * (values.shape[1] - 1)),
            }
            fit["pattern_correlation"], fit["pattern_status"] = _pattern_correlation(
                values, image_basis_pixel, simulated, simulated_columns, pixel_scale
            )
            if best is None or _forward_fit_key(fit) < _forward_fit_key(best):
                best = fit
        results.append(
            {
                "prototype_id": candidate["prototype_id"],
                "source_record_id": candidate["source_record_id"],
                "source_name": candidate["source_name"],
                "formula": candidate["formula"],
                "element_symbols": sorted(json.loads(candidate["species_counts_json"])),
                "species_count": int(candidate["species_count"]),
                "space_group": int(candidate["space_group_number"]),
                "space_group_rank": int(candidate["classifier_rank"]),
                "space_group_score_uncalibrated": float(candidate["classifier_score"]),
                "element_count_rank": int(candidate["element_count_rank"]),
                "element_count_score_uncalibrated": float(candidate["element_count_score"]),
                "element_count_tier": candidate["element_count_tier"],
                "count_fallback_reason": candidate["count_fallback_reason"],
                "prescreen_pair_distance_error": float(candidate["prescreen_error"]),
                "shortlist_score": float(candidate["shortlist_score"]),
                "substitution": candidate.get("substitution"),
                "predicted_structure": candidate["full_structure"],
                "forward_fit": best,
                "forward_fit_failure": (
                    None if best is not None else "too few matched positive PICS columns"
                ),
                "lattice_lengths_angstrom": candidate["lattice_geometry"]["lengths_angstrom"],
                "lattice_angles_degree": candidate["lattice_geometry"]["angles_degree"],
            }
        )
    basis_by_mode = {
        "matched_pics": "matched PICS-inspired relative column intensities",
        "pics_distribution": "PICS-inspired column-intensity distribution",
        "geometry_fallback": "geometry-only fallback; PICS match coverage is insufficient",
    }
    for item in results:
        fit = item["forward_fit"]
        item["ranking_basis"] = (
            basis_by_mode[fit["pics_score_mode"]] if fit is not None else "not scored"
        )
    # Renders that pass the acceptance rules come first, ordered by render
    # agreement plus the chemistry and classifier priors (``_final_score``):
    # when only the heavy columns are visible, many element choices fit the
    # image equally and the priors decide. The rest follow by score tier.
    for item in results:
        item["passes_acceptance_rules"] = not _acceptance_failures(item)
        item["final_score"] = _final_score(item) if item["passes_acceptance_rules"] else None
    results.sort(
        key=lambda item: (
            (0, item["final_score"], 0.0, 0.0, 0.0)
            if item["passes_acceptance_rules"]
            else (1, *_forward_fit_key(item["forward_fit"]), item["shortlist_score"])
        )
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
    return {
        "decision": _decide(results, always_guess=not elements_supplied),
        "substitution": {**substitution_summary, "require_all_pool_elements": require_all_pool_elements},
        "suggested_space_groups": sg_suggestions,
        "suggested_element_counts": count_suggestions,
        "possible_elements_input": sorted({str(symbol).capitalize() for symbol in pool or []}),
        "elements_supplied": elements_supplied,
        "candidate_counts": {
            "retrieval_mode": retrieval_mode,
            "preferred_element_count": preferred_element_count,
            "preferred_count_candidates_in_top_five_sg": len(preferred_top_five),
            "preferred_count_candidates_across_all_ranked_sg": preferred_all_groups_count,
            "count_fallback_used": count_fallback_used,
            "fallback_element_count": fallback_element_count,
            "space_group_retrieval": len(retrieved),
            "library_sources_searched": (
                "all" if library_sources is None else list(library_sources)
            ),
            "after_allowed_element_pool": candidate_pool_before_count_tiering,
            "after_element_count_tiering": len(element_filtered),
            "forward_simulated": len(shortlist),
            "shortlist_order": (
                "substitution screen score (image fit plus chemistry and classifier priors)"
                if retrieval_mode.startswith("substitution")
                else "pair-distance pre-screen error, then space-group rank"
            ),
        },
        "candidate_count_policy": {
            "preferred_element_count": preferred_element_count,
            "alternate_counts_used_only_if_preferred_tier_is_empty": True,
            "preferred_count_score_is_calibrated_confidence": False,
            "fallback_element_count": fallback_element_count,
            "fallback_reason": (
                element_filtered[0]["count_fallback_reason"] if count_fallback_used else None
            ),
        },
        "candidate_prototype_ids_after_count_tiering": [
            candidate["prototype_id"] for candidate in element_filtered
        ],
        "forward_simulation": {
            "backend": "AtomVision STEMConv convolution approximation",
            "score": "renders passing the acceptance rules come first, ordered by render agreement plus chemistry and classifier priors; the rest follow by score tier, then that tier's measure",
            "pics_ranking_mode": "matched" if any_matched_pics else "distribution" if any_distribution_pics else "geometry fallback",
            "pics_ranking_reliable": any_matched_pics or any_distribution_pics,
            "reliability_rules": {
                "matched": "at least five matched columns and geometry F1 at least 0.5",
                "distribution": "at least five integrated columns in both input and simulation",
                "otherwise": "geometry-only fallback",
            },
            "lattice_scale_fit": False,
            "scale_values_angstrom_per_pixel": list(pixel_scales_angstrom_per_pixel),
            "registration": "detected column-center point patterns; fitted on geometry alone, without pixel intensities",
            "note": "Relative PICS-inspired values are not absolute scattering cross sections. Pixel scale is fixed to the user-provided dataset setting of 0.05 Å/pixel; simulator augmentation fidelity remains unvalidated.",
        },
        "ranked_candidates": results,
    }
