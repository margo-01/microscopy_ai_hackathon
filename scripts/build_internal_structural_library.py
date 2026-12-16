"""Build and evaluate the internal training-only structural reference library."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Structure
from train_baselines import ARTIFACT_DIR, _load_records

from symmetrystem.features import combine_feature_groups
from symmetrystem.lattice_matching import (
    estimate_reciprocal_peaks,
    score_candidate_lattice,
)
from symmetrystem.structural_library import (
    MATCHER_PARAMETERS,
    build_internal_training_library,
    count_by_space_group,
    get_library_metadata,
    parsed_to_pymatgen,
    query_by_space_groups,
    symmetry_reliability_counts,
)

REPORT_DIR = Path("reports/structural_library")
DATABASE_PATH = Path("artifacts/structural_library/internal_training.sqlite")
MODEL_PATH = ARTIFACT_DIR / "space_group_pairwise_experiment.joblib"
ELEMENT_COUNT_MODEL_PATH = ARTIFACT_DIR / "element_count_pairwise_experiment.joblib"


def _count_matches(
    target: Structure,
    candidates: list[dict[str, Any]],
    *,
    ignore_species: bool,
) -> list[str]:
    matcher_options = dict(MATCHER_PARAMETERS)
    if ignore_species:
        matcher_options["comparator"] = FrameworkComparator()
    matcher = StructureMatcher(**matcher_options)
    matched_ids = []
    for candidate in candidates:
        prototype_structure = Structure.from_dict(candidate["full_structure"])
        if matcher.fit(target, prototype_structure):
            matched_ids.append(str(candidate["prototype_id"]))
    return matched_ids


def _write_candidate_csv(
    candidates: list[dict[str, Any]],
    exact_ids: set[str],
    framework_ids: set[str],
) -> None:
    path = REPORT_DIR / "retrieved_candidates.csv"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "prototype_id",
        "formula",
        "species_count",
        "element_symbols",
        "space_group_number",
        "layer_group_number",
        "classifier_rank",
        "classifier_score",
        "element_count_rank",
        "element_count_score",
        "lattice_shape_error",
        "candidate_implied_pixels_per_angstrom",
        "projected_a_angstrom",
        "projected_b_angstrom",
        "projected_gamma_degree",
        "matched_frequency_pair_cycles_per_pixel",
        "source_record_id",
        "source_name",
        "a_angstrom",
        "b_angstrom",
        "c_angstrom",
        "alpha_degree",
        "beta_degree",
        "gamma_degree",
        "reported_space_group_number",
        "exact_structure_match_for_example",
        "framework_match_for_example",
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "prototype_id": candidate["prototype_id"],
                    "formula": candidate["formula"],
                    "species_count": candidate["species_count"],
                    "element_symbols": ";".join(
                        json.loads(candidate["species_counts_json"])
                    ),
                    "space_group_number": candidate["space_group_number"],
                    "layer_group_number": candidate["layer_group_number"],
                    "classifier_rank": candidate["classifier_rank"],
                    "classifier_score": candidate["classifier_score"],
                    "element_count_rank": candidate["element_count_rank"],
                    "element_count_score": candidate["element_count_score"],
                    "lattice_shape_error": candidate["lattice_shape_error"],
                    "candidate_implied_pixels_per_angstrom": candidate[
                        "estimated_pixels_per_angstrom"
                    ],
                    "projected_a_angstrom": candidate["projected_a_angstrom"],
                    "projected_b_angstrom": candidate["projected_b_angstrom"],
                    "projected_gamma_degree": candidate["projected_gamma_degree"],
                    "matched_frequency_pair_cycles_per_pixel": json.dumps(
                        candidate["matched_frequency_pair_cycles_per_pixel"]
                    ),
                    "source_record_id": candidate["source_record_id"],
                    "source_name": candidate["source_name"],
                    "a_angstrom": candidate["lattice_geometry"]["lengths_angstrom"][0],
                    "b_angstrom": candidate["lattice_geometry"]["lengths_angstrom"][1],
                    "c_angstrom": candidate["lattice_geometry"]["lengths_angstrom"][2],
                    "alpha_degree": candidate["lattice_geometry"]["angles_degree"][0],
                    "beta_degree": candidate["lattice_geometry"]["angles_degree"][1],
                    "gamma_degree": candidate["lattice_geometry"]["angles_degree"][2],
                    "reported_space_group_number": candidate["source_metadata"].get(
                        "reported_space_group_number"
                    ),
                    "exact_structure_match_for_example": candidate["prototype_id"]
                    in exact_ids,
                    "framework_match_for_example": candidate["prototype_id"]
                    in framework_ids,
                }
            )


def _rank_candidates_with_count_and_lattice(
    candidates: list[dict[str, Any]],
    image: np.ndarray,
    element_count_classes: np.ndarray,
    element_count_probabilities: np.ndarray,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    float,
    list[dict[str, float]],
]:
    """Add soft count and scale-free lattice evidence, retaining all candidates."""
    count_started = time.perf_counter()
    count_indices = np.argsort(element_count_probabilities)[::-1]
    count_rank = {
        int(element_count_classes[index]): rank
        for rank, index in enumerate(count_indices, start=1)
    }
    count_score = {
        int(element_count_classes[index]): float(element_count_probabilities[index])
        for index in range(len(element_count_classes))
    }
    reciprocal_peaks = estimate_reciprocal_peaks(image)
    ranked = []
    for candidate in candidates:
        item = dict(candidate)
        predicted_count = int(item["species_count"])
        item["element_count_rank"] = count_rank.get(predicted_count)
        item["element_count_score"] = count_score.get(predicted_count)
        lattice = score_candidate_lattice(
            reciprocal_peaks,
            item["lattice_geometry"]["matrix_angstrom"],
        )
        item.update(lattice)
        ranked.append(item)
    count_only = sorted(
        ranked,
        key=lambda item: (
            int(item["classifier_rank"]),
            int(item["element_count_rank"] or 999),
            -float(item["classifier_score"]),
            -float(item["element_count_score"] or 0.0),
            str(item["prototype_id"]),
        ),
    )
    ranked.sort(
        key=lambda item: (
            int(item["classifier_rank"]),
            int(item["element_count_rank"] or 999),
            (
                float(item["lattice_shape_error"])
                if item["lattice_shape_error"] is not None
                else float("inf")
            ),
            -float(item["classifier_score"]),
            -float(item["element_count_score"] or 0.0),
            str(item["prototype_id"]),
        )
    )
    elapsed = time.perf_counter() - count_started
    count_suggestions = [
        {
            "number_of_elements": int(element_count_classes[index]),
            "ranking_score_uncalibrated": float(element_count_probabilities[index]),
        }
        for index in count_indices
    ]
    return ranked, count_only, count_suggestions, elapsed, reciprocal_peaks


def _save_lattice_periodicity_figure(
    image: np.ndarray, reciprocal_peaks: list[dict[str, float]]
) -> None:
    """Visualize the image and its detected reciprocal-space peak directions."""
    values = np.asarray(image, dtype=np.float64)
    height, width = values.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    power = np.abs(np.fft.fftshift(np.fft.fft2((values - values.mean()) * window))) ** 2
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(values, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Validation STEM image")
    axes[0].set_axis_off()
    axes[1].imshow(np.log1p(power), cmap="magma", origin="upper")
    for peak in reciprocal_peaks:
        x = peak["qx_cycles_per_pixel"] * width + width / 2
        y = peak["qy_cycles_per_pixel"] * height + height / 2
        axes[1].scatter(x, y, s=22, facecolors="none", edgecolors="cyan", linewidths=0.8)
    axes[1].set_xlim(width * 0.2, width * 0.8)
    axes[1].set_ylim(height * 0.8, height * 0.2)
    axes[1].set_title(f"Raw FFT with whitened peak picks ({len(reciprocal_peaks)} directions)")
    axes[1].set_xlabel("horizontal frequency bin")
    axes[1].set_ylabel("vertical frequency bin")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "lattice_periodicity_example.png", dpi=180)
    plt.close(figure)


def _save_figures(
    image: np.ndarray,
    true_group: int,
    suggestions: list[tuple[int, float]],
    candidate_counts: dict[int, int],
    group_counts: dict[int, int],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Validation image (reference SG {true_group})")
    axes[0].set_axis_off()
    selected = suggestions[:5]
    groups = [group for group, _ in selected]
    counts = [candidate_counts.get(group, 0) for group in groups]
    bars = axes[1].bar([str(group) for group in groups], counts, color="#277DA1")
    for bar, (group, _) in zip(bars, selected, strict=True):
        if group == true_group:
            bar.set_color("#F9844A")
    axes[1].set_xlabel("Predicted space group, classifier order")
    axes[1].set_ylabel("Structure records retrieved")
    axes[1].set_title("Database candidates per suggestion")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "retrieval_example.png", dpi=180)
    plt.close(figure)

    labels = sorted(group_counts)
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.bar([str(group) for group in labels], [group_counts[group] for group in labels])
    axis.set_xlabel("Space-group number")
    axis.set_ylabel("Unique internal prototypes")
    axis.set_title("Structural library coverage by space group")
    axis.tick_params(axis="x", rotation=90)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "library_space_group_counts.png", dpi=180)
    plt.close(figure)


def run() -> dict[str, Any]:
    """Build the library, rank one validation image, and measure prototype recall."""
    partitions, metadata = _load_records()
    train_records = partitions["train"]
    validation_records = partitions["validation"]
    if not train_records or not validation_records:
        raise RuntimeError("training and validation records are required")
    if not MODEL_PATH.exists() or not ELEMENT_COUNT_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Expected previously trained space-group and element-count classifiers; "
            "retraining is disabled"
        )

    build_seconds: float | None
    if DATABASE_PATH.exists():
        library_metadata = get_library_metadata(DATABASE_PATH)
        if (
            library_metadata.get("dataset_revision") != metadata["revision"]
            or library_metadata.get("official_test_accessed") is not False
            or library_metadata.get("internal_source_record_count") != len(train_records)
        ):
            raise RuntimeError("existing library metadata does not match the approved train split")
        build_result = {
            "database_path": str(DATABASE_PATH),
            "prototype_count": library_metadata["prototype_count"],
            "source_record_count": library_metadata["internal_source_record_count"],
            "duplicate_records_collapsed": (
                library_metadata["internal_source_record_count"]
                - library_metadata["internal_prototype_count"]
            ),
            "database_reused": True,
        }
        build_seconds = None
    else:
        build_started = time.perf_counter()
        build_result = build_internal_training_library(
            train_records,
            DATABASE_PATH,
            dataset_revision=str(metadata["revision"]),
        )
        build_seconds = time.perf_counter() - build_started
        build_result["database_reused"] = False

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_groups = tuple(artifact["feature_groups"])
    if artifact.get("target") != "space_group":
        raise ValueError("saved artifact is not the space-group classifier")

    # Fixed first validation row: chosen by stream order, without inspecting its answer.
    query_record = validation_records[0]
    query_features = combine_feature_groups(query_record["features"], feature_groups)
    prediction_started = time.perf_counter()
    probabilities = model.predict_proba(query_features.reshape(1, -1))[0]
    ranking_indices = np.argsort(probabilities)[::-1]
    suggestions = [
        (int(model.classes_[index]), float(probabilities[index]))
        for index in ranking_indices[:5]
    ]
    prediction_seconds = time.perf_counter() - prediction_started
    element_count_artifact = joblib.load(ELEMENT_COUNT_MODEL_PATH)
    element_count_model = element_count_artifact["model"]
    if element_count_artifact.get("target") != "element_count":
        raise ValueError("saved artifact is not the element-count classifier")
    element_count_features = combine_feature_groups(
        query_record["features"], tuple(element_count_artifact["feature_groups"])
    )
    count_prediction_started = time.perf_counter()
    element_count_probabilities = element_count_model.predict_proba(
        element_count_features.reshape(1, -1)
    )[0]
    count_prediction_seconds = time.perf_counter() - count_prediction_started

    retrieval_started = time.perf_counter()
    candidates_top5_space_group_only = query_by_space_groups(DATABASE_PATH, suggestions)
    retrieval_seconds = time.perf_counter() - retrieval_started
    if query_record["image"] is None:
        raise RuntimeError("validation image was not retained for visualization")
    validation_image = np.asarray(query_record["image"])
    (
        candidates_top5,
        candidates_top5_count_only,
        element_count_suggestions,
        count_lattice_ranking_seconds,
        reciprocal_peaks,
    ) = _rank_candidates_with_count_and_lattice(
        candidates_top5_space_group_only,
        validation_image,
        np.asarray(element_count_model.classes_),
        element_count_probabilities,
    )
    candidates_top3 = [candidate for candidate in candidates_top5 if candidate["classifier_rank"] <= 3]
    true_group = int(query_record["space_group"])
    target_structure = parsed_to_pymatgen(query_record["structure"])

    # The true label and answer are used only after retrieval to score candidate recall.
    all_ranked_groups = [
        (int(model.classes_[index]), float(probabilities[index]))
        for index in ranking_indices
    ]
    all_prototypes = query_by_space_groups(DATABASE_PATH, all_ranked_groups)
    matching_started = time.perf_counter()
    exact_available = _count_matches(target_structure, all_prototypes, ignore_species=False)
    framework_available = _count_matches(target_structure, all_prototypes, ignore_species=True)
    exact_top3 = _count_matches(target_structure, candidates_top3, ignore_species=False)
    exact_top5 = _count_matches(target_structure, candidates_top5, ignore_species=False)
    framework_top3 = _count_matches(target_structure, candidates_top3, ignore_species=True)
    framework_top5 = _count_matches(target_structure, candidates_top5, ignore_species=True)

    def recall(hits: list[str], available: list[str]) -> float | None:
        return len(set(hits) & set(available)) / len(available) if available else None

    candidate_budget_recall = []
    for budget in (10, 25, 50, 100, 250):
        baseline_hits = _count_matches(
            target_structure,
            candidates_top5_space_group_only[:budget],
            ignore_species=True,
        )
        count_only_hits = _count_matches(
            target_structure,
            candidates_top5_count_only[:budget],
            ignore_species=True,
        )
        ranked_hits = _count_matches(
            target_structure, candidates_top5[:budget], ignore_species=True
        )
        candidate_budget_recall.append(
            {
                "candidate_budget": budget,
                "space_group_only_framework_matches": len(baseline_hits),
                "space_group_count_only_framework_matches": len(count_only_hits),
                "space_group_count_lattice_framework_matches": len(ranked_hits),
                "space_group_only_recall_of_all_library_matches": recall(
                    baseline_hits, framework_available
                ),
                "space_group_count_only_recall_of_all_library_matches": recall(
                    count_only_hits, framework_available
                ),
                "space_group_count_lattice_recall_of_all_library_matches": recall(
                    ranked_hits, framework_available
                ),
            }
        )
    matching_seconds = time.perf_counter() - matching_started
    true_group_prototypes = query_by_space_groups(DATABASE_PATH, [(true_group, 1.0)])
    true_group_framework_matches = _count_matches(
        target_structure, true_group_prototypes, ignore_species=True
    )

    counts = count_by_space_group(DATABASE_PATH)
    by_predicted_group = {group: counts.get(group, 0) for group, _ in suggestions}
    group_counts = count_by_space_group(DATABASE_PATH)
    import sqlite3

    with sqlite3.connect(DATABASE_PATH) as connection:
        source_counts = dict(
            connection.execute(
                "SELECT source_name, COUNT(*) FROM source_records GROUP BY source_name"
            ).fetchall()
        )
    _write_candidate_csv(candidates_top5, set(exact_top5), set(framework_top5))
    _save_figures(
        validation_image,
        true_group,
        suggestions,
        by_predicted_group,
        group_counts,
    )
    _save_lattice_periodicity_figure(validation_image, reciprocal_peaks)

    result: dict[str, Any] = {
        "dataset_revision": metadata["revision"],
        "official_test_accessed": False,
        "library_source": "internal official training structures plus approved external reference structures",
        "library": build_result,
        "symmetry_reliability_by_prototype": symmetry_reliability_counts(DATABASE_PATH),
        "query_id_for_audit_only": query_record["id"],
        "query_input_features": "image-derived features only",
        "classifier_retrained": False,
        "true_space_group_used_for_retrieval": False,
        "top5_space_group_suggestions": [
            {"space_group": group, "ranking_score_uncalibrated": score}
            for group, score in suggestions
        ],
        "element_count_suggestions": element_count_suggestions,
        "element_count_prediction_is_soft_ranking": True,
        "candidate_ranking_order": [
            "space_group_rank",
            "element_count_prediction_rank",
            "scale_free_projected_lattice_shape_error",
        ],
        "lattice_periodicity": {
            "estimator": "windowed 2D FFT local maxima; compare reciprocal peak-pair length ratio and acute angle with projected candidate reciprocal-cell shape",
            "peak_detector": "radial-median whitened power; 7-bin local maximum window; 5-bin non-maximum spacing; 0.1% strongest-raw-power floor; maximum 12 peaks",
            "reciprocal_peak_count": len(reciprocal_peaks),
            "reciprocal_peaks_cycles_per_pixel": reciprocal_peaks,
            "absolute_pixel_to_angstrom_scale_calibrated": False,
            "candidate_implied_scale_is_diagnostic_only": True,
            "lattice_score_used_as_hard_filter": False,
            "limitation": "FFT harmonics and motif extinctions can make peak-to-cell assignments ambiguous; score is an exploratory ranking feature and does not establish a calibrated lattice constant.",
        },
        "reference_space_group_evaluation_only": true_group,
        "candidate_count_top3": len(candidates_top3),
        "candidate_count_top5": len(candidates_top5),
        "candidate_counts_by_predicted_group": {
            str(group): count for group, count in by_predicted_group.items()
        },
        "candidate_source_record_counts": source_counts,
        "candidate_lattice_fields": "a,b,c in angstrom; alpha,beta,gamma in degrees; source cells preserved without standardization",
        "candidate_budget_framework_recall_comparison": candidate_budget_recall,
        "correct_prototype_recall": {
            "definition": "all matching prototypes in the complete training library form the denominator; matches among top-k retrieved candidates form the numerator. Exact chemical and species-agnostic framework matches are reported separately.",
            "matching_prototypes_available_exact": len(exact_available),
            "matching_prototypes_retrieved_top3_exact": len(exact_top3),
            "matching_prototypes_retrieved_top5_exact": len(exact_top5),
            "top3_exact_recall": recall(exact_top3, exact_available),
            "top5_exact_recall": recall(exact_top5, exact_available),
            "matching_prototypes_available_framework": len(framework_available),
            "matching_prototypes_retrieved_top3_framework": len(framework_top3),
            "matching_prototypes_retrieved_top5_framework": len(framework_top5),
            "top3_framework_recall": recall(framework_top3, framework_available),
            "top5_framework_recall": recall(framework_top5, framework_available),
            "framework_matches_in_true_space_group": len(true_group_framework_matches),
            "null_recall_means_no_matching_prototype_exists_in_the_internal_library": True,
        },
        "runtime_seconds": {
            "library_build_including_symmetry_diagnostics": build_seconds,
            "classifier_inference": prediction_seconds,
            "element_count_classifier_inference": count_prediction_seconds,
            "top5_database_query": retrieval_seconds,
            "element_count_and_lattice_ranking": count_lattice_ranking_seconds,
            "full_library_prototype_match_audit": matching_seconds,
        },
        "database_artifact": str(DATABASE_PATH),
        "figures": [
            str(REPORT_DIR / "retrieval_example.png"),
            str(REPORT_DIR / "library_space_group_counts.png"),
            str(REPORT_DIR / "lattice_periodicity_example.png"),
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (REPORT_DIR / "README.md").write_text(_render_readme(result), encoding="utf-8")
    return result


def _render_readme(result: dict[str, Any]) -> str:
    recall_result = result["correct_prototype_recall"]
    build_seconds = result["runtime_seconds"]["library_build_including_symmetry_diagnostics"]
    build_runtime = "reused (not timed)" if build_seconds is None else f"{build_seconds:.2f} s"
    lines = [
        "# Structural reference library and retrieval example",
        "",
        "## Beginner's guide",
        "",
        "The ML dataset teaches a model from image/label examples. The structural library stores candidate atomic arrangements. Prediction ranks space groups from image-derived features; retrieval searches the library for structures carrying those labels. A ranked label is a soft search hint, not a structural answer.",
        "",
        "All records preserve the source cell and orientation. An optional 3D primitive cell is stored beside it, not in place of it, because cell standardization can reorder axes or reduce atom counts. Labels use the classifier's spglib settings: symprec 0.01 Å, default angle tolerance, and layer aperiodic axis 2. Label tolerance sweeps measure stability, not physical truth.",
        "",
        "Internal training duplicates were collapsed using exact rounded source-cell fingerprints and a species-aware pymatgen StructureMatcher (`ltol=0.02`, `stol=0.10`, `angle_tol=1°`, primitive cells, no scaling/supercells). External source records remain separate so their reported lattice constants and angles are preserved. Validation entries are never inserted into the library.",
        "",
        "## Schema and search",
        "",
        "SQLite tables store full structures, optional 3D primitive structures and mappings, source IDs/revision/split/license status, space/layer groups and Hall metadata, tolerance-stability diagnostics, species counts, Wyckoff letters/equivalent sites, lattice matrices/lengths/angles, projected fractional columns, element occupancy matrices and relative per-column `sum(occupancy * Z^1.7)` signatures. Image positions have no calibrated angstrom/pixel scale. The Z-based signature is a model-derived descriptor, not absolute PICS.",
        "",
        "```mermaid",
        "flowchart LR",
        "  I[Image-derived features] --> C[Frozen SG and element-count classifiers]",
        "  C --> R[Top-5 SG and ranked element counts]",
        "  R --> Q[SQLite candidate lookup]",
        "  Q --> P[Optional user element-pool filter]",
        "  P --> G[Projected lattice-shape ranking]",
        "  G --> H[Candidate cells with lattice metrics]",
        "  H --> F[Later: PICS screen and forward simulation]",
        "  V[Validation structure] -. evaluation only .-> E[Prototype recall metrics]",
        "```",
        "",
        "## One validation-image retrieval",
        "",
        f"Query record: `{result['query_id_for_audit_only']}` (the answer is shown only for post-retrieval evaluation). Classifier retrained: no. Official test accessed: no.",
        "",
        "| Retrieval setting | Candidate prototypes |",
        "|---|---:|",
        f"| Top 3 predicted space groups | {result['candidate_count_top3']} |",
        f"| Top 5 predicted space groups | {result['candidate_count_top5']} |",
        "",
        f"Candidate source record counts in the full library: {result.get('candidate_source_record_counts', {})}.",
        "Retrieved candidates include `a`, `b`, `c` in Å and `alpha`, `beta`, `gamma` in degrees in `retrieved_candidates.csv`; these are the original database cell metrics, not metrics re-standardized by our importer.",
        "The CSV also lists `element_symbols` and `species_count`. To apply a user-supplied allowed-element pool after retrieval, run `.venv/bin/python scripts/filter_candidate_list.py` and enter symbols separated by commas. Candidate species must be a subset of the entered pool; the filter does not require every selected element or an equal element count, and it preserves the classifier ranking.",
        "",
        "Candidate counts per predicted label: "
        + ", ".join(
            f"SG {group}: {count}"
            for group, count in result["candidate_counts_by_predicted_group"].items()
        )
        + ".",
        "",
        "Element-count classifier ranking: "
        + ", ".join(
            f"{item['number_of_elements']} elements ({item['ranking_score_uncalibrated']:.3f})"
            for item in result["element_count_suggestions"]
        )
        + ". Scores are uncalibrated ranking values; alternate counts remain available.",
        "",
        f"The FFT estimator found {result['lattice_periodicity']['reciprocal_peak_count']} reciprocal peaks. Candidates are sorted by space-group rank, element-count rank, then scale-free lattice-shape error. Absolute Å/pixel is not calibrated; the candidate-implied scale column is diagnostic only and does not filter candidates.",
        "",
        "Candidate-budget comparison: each cell is `recalled framework matches / all 8 framework matches available in this library`; this is one validation image, not a population estimate.",
        "",
        "| Budget | SG only | SG + count | SG + count + lattice |",
        "|---:|---:|---:|---:|",
        *[
            f"| {item['candidate_budget']} | {item['space_group_only_framework_matches']}/8 | {item['space_group_count_only_framework_matches']}/8 | {item['space_group_count_lattice_framework_matches']}/8 |"
            for item in result["candidate_budget_framework_recall_comparison"]
        ],
        "",
        f"Tolerance sweep over {result['library']['prototype_count']} prototypes: {result['symmetry_reliability_by_prototype']}. Tolerance stability is a reproducibility diagnostic, not a guarantee that the label is correct.",
        "",
        "Example query (using the saved top-three classifier ranks):",
        "",
        "```python",
        "from symmetrystem.structural_library import query_by_space_groups",
        "candidates = query_by_space_groups(",
        "    'artifacts/structural_library/internal_training.sqlite',",
        "    [(187, 0.393), (38, 0.122), (156, 0.111)],",
        ")",
        "print(len(candidates))  # 1209 source-specific candidate records in this example",
        "```",
        "",
        f"Correct-prototype check over the full library: {recall_result['matching_prototypes_available_exact']} chemically matching and {recall_result['matching_prototypes_available_framework']} species-agnostic framework matches were available. Top-3/top-5 recall was exact {recall_result['top3_exact_recall'] if recall_result['top3_exact_recall'] is not None else 'n/a'}/{recall_result['top5_exact_recall'] if recall_result['top5_exact_recall'] is not None else 'n/a'} and framework {recall_result['top3_framework_recall']}/{recall_result['top5_framework_recall']}. `n/a` means no matching prototype exists in the library, so recall cannot be measured. Framework matches in the true space group: {recall_result['framework_matches_in_true_space_group']}.",
        "",
        f"Runtime: build and symmetry diagnostics {build_runtime}; classifier inference {result['runtime_seconds']['classifier_inference']:.4f} s; element-count inference {result['runtime_seconds']['element_count_classifier_inference']:.4f} s; top-5 SQLite search {result['runtime_seconds']['top5_database_query']:.4f} s; count and lattice ranking {result['runtime_seconds']['element_count_and_lattice_ranking']:.2f} s; full-library prototype-match audit {result['runtime_seconds']['full_library_prototype_match_audit']:.2f} s. A reused database was already revision-matched. Fresh build time includes pairwise duplicate matching and multiple symmetry tolerances.",
        "",
        "![Validation retrieval example](retrieval_example.png)",
        "",
        "![Structural library space-group counts](library_space_group_counts.png)",
        "",
        "![Validation image and its detected reciprocal-space peaks](lattice_periodicity_example.png)",
        "",
        "## External sources and safeguards",
        "",
        "Imported sources: JARVIS-DFT-2D Figshare v8 (1,103 structures) and 2DMatPedia Figshare v3 (6,351 structures). Pinned local snapshots, checksums, source IDs, source-reported symmetry labels and license notes are in `external_integration.json`; exact/matcher overlap records are in `external_structure_overlaps.csv`. The validation overlap audit used only the pinned official training stream's `id` and `answer` fields. No official test data were accessed.",
        "",
        "Computed labels differ from source-reported groups for 17 JARVIS and 943 2DMatPedia records; the source labels remain provenance, and SymmetrySTEM's 0.01 Å labels drive search. Review the transitions in `external_symmetry_label_mismatches.csv` and `symmetry_mismatch_review/`. The train/validation overlap audit found no external structural matches under the documented matcher; test overlap is unknown. Dataset-specific reuse licenses remain unverified.",
        "",
        "![External source coverage, groups and cell lengths](external_source_coverage.png)",
        "",
        "Sources: [JARVIS-DFT documentation](https://jarvis-materials-design.github.io/dbdocs/jarvisdft/), [JARVIS atom format tutorial](https://github.com/JARVIS-Materials-Design/jarvis/blob/master/docs/source/tutorials.rst), [2DMatPedia data paper](https://www.nature.com/articles/s41597-019-0097-3).",
        "",
        "## Limitations and next decision gate",
        "",
        "Lattice-shape error is a heuristic ranking feature, not a probability. Fourier harmonics and missing motif peaks can lead to an incorrect peak-to-cell assignment; the free uniform scale means this does not yet validate absolute lattice constants. Full source a,b,c and angle values remain available for review. A projection cannot determine z, vacuum c, or all species. Validation prototype recall is overlap-aware: the split has no detected external matches under the stated fingerprint and matcher rules, but test-set overlap remains unknown because the test set was not accessed. Candidate volume is not equivalent to candidate correctness. Source-dataset reuse licenses remain unverified from the dataset landing-page metadata; cite both sources and confirm terms before redistribution.",
        "",
        "Reproduce from the repository root with `.venv/bin/python scripts/build_internal_structural_library.py`. The command streams only the pinned official training split, uses the existing saved classifier without retraining, and writes the SQLite database under ignored `artifacts/`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
