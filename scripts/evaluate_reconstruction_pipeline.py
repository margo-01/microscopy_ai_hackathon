"""Run the image-to-prototype-to-forward-render demonstration on test examples.

Only image pixels and an allowed element pool enter ``reconstruct_image``. The
test answer is held separately and inspected for structural metrics after the
ranked candidates have been produced.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Element, Structure

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.reconstruction import reconstruct_image
from symmetrystem.structural_library import MATCHER_PARAMETERS, parsed_to_pymatgen
from symmetrystem.symmetry import determine_symmetry

DATASET = "knc6/microscopygpt-c2db-stem"
REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
DATABASE = Path("artifacts/structural_library/internal_training.sqlite")
OUTPUT_DIR = Path("reports/reconstruction_pipeline_test")
SAMPLE_SIZE = 3
FORWARD_BUDGET = 8


def _test_rows(sample_size: int) -> list[dict[str, Any]]:
    """Stream a small prefix; intentionally do not load test IDs/questions/messages."""
    from datasets import load_dataset

    stream = load_dataset(
        DATASET,
        split="test",
        streaming=True,
        revision=REVISION,
    ).select_columns(["image", "answer"])
    return list(stream.take(sample_size))


def _provided_element_pool(answer: str) -> list[str]:
    """Extract only element symbols for the permitted user-pool input."""
    symbols = set()
    for line in answer.splitlines()[2:]:
        match = re.match(r"^\s*([A-Z][a-z]?)(?:\s+|$)", line)
        if match is not None:
            symbols.add(Element(match.group(1)).symbol)
    if not symbols:
        raise ValueError("test answer did not contain a parsable element-symbol pool")
    return sorted(symbols)


def _structures_for_ids(prototype_ids: list[str]) -> dict[str, Structure]:
    if not prototype_ids:
        return {}
    placeholders = ",".join("?" for _ in prototype_ids)
    with sqlite3.connect(DATABASE) as connection:
        rows = connection.execute(
            f"SELECT prototype_id, full_structure_json FROM prototypes "
            f"WHERE prototype_id IN ({placeholders})",
            prototype_ids,
        ).fetchall()
    return {str(prototype_id): Structure.from_dict(json.loads(raw)) for prototype_id, raw in rows}


def _all_internal_structures() -> tuple[list[dict[str, Any]], dict[str, Structure]]:
    """Load the training-only library for post-ranking coverage audit."""
    with sqlite3.connect(DATABASE) as connection:
        rows = connection.execute(
            """SELECT p.prototype_id, p.formula, p.space_group_number,
                      p.species_count, p.species_counts_json, p.full_structure_json
               FROM prototypes AS p
               JOIN source_records AS s USING(prototype_id)
               WHERE s.source_name=?
               GROUP BY p.prototype_id
               ORDER BY p.prototype_id""",
            ("microscopygpt_c2db_stem",),
        ).fetchall()
    candidates = []
    structures = {}
    for prototype_id, formula, group, count, species_json, structure_json in rows:
        candidates.append(
            {
                "prototype_id": str(prototype_id),
                "formula": str(formula),
                "space_group_number": int(group),
                "species_count": int(count),
                "species_counts_json": str(species_json),
            }
        )
        structures[str(prototype_id)] = Structure.from_dict(json.loads(structure_json))
    return candidates, structures


def _matches(
    reference: Structure,
    candidates: list[dict[str, Any]],
    candidate_structures: dict[str, Structure],
    *,
    ignore_species: bool,
) -> list[str]:
    options = dict(MATCHER_PARAMETERS)
    if ignore_species:
        options["comparator"] = FrameworkComparator()
    matcher = StructureMatcher(**options)
    matched = []
    for candidate in candidates:
        prototype_id = str(candidate["prototype_id"])
        structure = candidate_structures.get(prototype_id)
        if structure is not None and matcher.fit(reference, structure):
            matched.append(prototype_id)
    return matched


def _save_pics_figure(rows: list[dict[str, Any]]) -> None:
    """Plot full PICS distributions and any geometry-matched column values."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, len(rows), figsize=(4.8 * len(rows), 7.0), squeeze=False)
    for column, row in enumerate(rows):
        ranked = row["top_forward_ranked_candidates"]
        candidate = ranked[0] if ranked else None
        fit = candidate["forward_fit"] if candidate is not None else None
        distribution_axis = axes[0, column]
        paired_axis = axes[1, column]
        if fit is None:
            distribution_axis.text(0.5, 0.5, "No usable PICS result", ha="center", va="center")
            paired_axis.set_axis_off()
            continue
        pics = fit["pics_comparison"]
        population = pics["population_distribution"]
        target_population = np.asarray(population["target_relative_pics"], dtype=np.float64)
        simulation_population = np.asarray(population["simulation_relative_pics"], dtype=np.float64)
        low = float(min(target_population.min(), simulation_population.min()))
        high = float(max(target_population.max(), simulation_population.max()))
        if high <= low:
            high = low + 0.1
        bins = np.linspace(low, high, 9)
        distribution_axis.hist(
            target_population,
            bins=bins,
            alpha=0.55,
            label="input image",
        )
        distribution_axis.hist(
            simulation_population,
            bins=bins,
            alpha=0.55,
            label="AtomVision",
        )
        distribution_axis.set_title(
            f"Example {row['example_number']}: {candidate['formula']}\n"
            f"all columns; Wasserstein={population['log_relative_wasserstein']:.2f}"
        )
        distribution_axis.set_xlabel("Column integral / image median")
        distribution_axis.set_ylabel("Column count")
        distribution_axis.legend(fontsize=8)

        matched = pics["matched_columns"]
        if matched is None:
            paired_axis.text(0.5, 0.5, "Too few matched columns", ha="center", va="center")
            paired_axis.set_axis_off()
            continue
        target = np.asarray(matched["target_relative_pics"], dtype=np.float64)
        simulated = np.asarray(matched["simulation_relative_pics"], dtype=np.float64)
        species = pics["matched_projected_species_signatures"]
        for signature in sorted(set(species)):
            indices = [index for index, value in enumerate(species) if value == signature]
            paired_axis.scatter(
                simulated[indices],
                target[indices],
                label=signature,
                alpha=0.8,
            )
        maximum = max(float(target.max()), float(simulated.max()), 1.0)
        paired_axis.plot([0, maximum], [0, maximum], "k--", linewidth=1, label="equal signal")
        paired_axis.set_title(
            f"Matched n={matched['matched_column_count']}; "
            f"F1={fit['geometry_f1']:.2f}; {fit['pics_score_mode'].replace('_', ' ')}"
        )
        paired_axis.set_xlabel("AtomVision relative column integral")
        paired_axis.set_ylabel("Input image relative column integral")
        paired_axis.legend(fontsize=8)
    figure.suptitle("PICS-inspired column-integrated signal comparisons", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUTPUT_DIR / "pics_comparison.png", dpi=180)
    plt.close(figure)


def run() -> dict[str, Any]:
    """Run the frozen prototype on three test images and score afterward."""
    if not DATABASE.exists():
        raise FileNotFoundError(f"Internal training library is missing: {DATABASE}")
    rows = _test_rows(SAMPLE_SIZE)
    if len(rows) < SAMPLE_SIZE:
        raise RuntimeError(f"test stream returned only {len(rows)} rows")
    all_internal_candidates, all_internal_structures = _all_internal_structures()

    output_rows = []
    candidate_csv_rows = []
    for example_number, row in enumerate(rows, start=1):
        image = np.asarray(row["image"])
        if image.ndim != 2:
            raise ValueError(f"test example {example_number} is not a grayscale 2D image")
        answer = str(row["answer"])
        # This permitted pool is the only information taken from the test
        # answer before inference. No count, symmetry label, coordinates or ID
        # is passed to the prediction/retrieval/rendering function.
        allowed_elements = _provided_element_pool(answer)

        started = time.perf_counter()
        prediction = reconstruct_image(
            image,
            allowed_elements,
            forward_candidate_budget=FORWARD_BUDGET,
        )
        elapsed = time.perf_counter() - started

        # Evaluation-only truth comparisons happen after inference is complete.
        reference = parse_structure_answer(answer)
        reference_structure = parsed_to_pymatgen(reference)
        true_group = determine_symmetry(reference).space_group_number
        true_count = reference.species_count
        retrieved_ids = prediction["candidate_prototype_ids_after_element_filter"]
        ranked = prediction["ranked_candidates"]
        all_structures = _structures_for_ids(retrieved_ids)
        ranked_structures = _structures_for_ids(
            [candidate["prototype_id"] for candidate in ranked]
        )
        all_candidate_shell = [{"prototype_id": prototype_id} for prototype_id in retrieved_ids]
        allowed_internal = [
            candidate
            for candidate in all_internal_candidates
            if set(json.loads(candidate["species_counts_json"])) <= set(allowed_elements)
        ]
        all_internal_shell = [
            {"prototype_id": candidate["prototype_id"]}
            for candidate in all_internal_candidates
        ]
        allowed_internal_shell = [
            {"prototype_id": candidate["prototype_id"]}
            for candidate in allowed_internal
        ]
        exact_available = _matches(
            reference_structure,
            all_candidate_shell,
            all_structures,
            ignore_species=False,
        )
        framework_available = _matches(
            reference_structure,
            all_candidate_shell,
            all_structures,
            ignore_species=True,
        )
        exact_in_library = _matches(
            reference_structure,
            all_internal_shell,
            all_internal_structures,
            ignore_species=False,
        )
        framework_in_library = _matches(
            reference_structure,
            all_internal_shell,
            all_internal_structures,
            ignore_species=True,
        )
        framework_allowed_in_library = _matches(
            reference_structure,
            allowed_internal_shell,
            all_internal_structures,
            ignore_species=True,
        )
        exact_ranked = _matches(
            reference_structure,
            ranked,
            ranked_structures,
            ignore_species=False,
        )
        framework_ranked = _matches(
            reference_structure,
            ranked,
            ranked_structures,
            ignore_species=True,
        )
        top_group = int(prediction["suggested_space_groups"][0]["space_group"])
        top_count = int(prediction["suggested_element_counts"][0]["element_count"])
        output_rows.append(
            {
                "example_number": example_number,
                "image_shape_pixels": list(image.shape),
                "provided_possible_elements": allowed_elements,
                "evaluation_reference_space_group": true_group,
                "evaluation_reference_element_count": true_count,
                "predicted_top5_space_groups": prediction["suggested_space_groups"],
                "predicted_element_counts": prediction["suggested_element_counts"],
                "candidate_counts": prediction["candidate_counts"],
                "top1_space_group_correct": top_group == true_group,
                "true_space_group_in_top5": any(
                    int(item["space_group"]) == true_group
                    for item in prediction["suggested_space_groups"]
                ),
                "top1_element_count_correct": top_count == true_count,
                "exact_candidate_prototypes_available_after_retrieval": len(exact_available),
                "framework_candidate_prototypes_available_after_retrieval": len(framework_available),
                "exact_prototypes_in_full_internal_library": len(exact_in_library),
                "framework_prototypes_in_full_internal_library": len(framework_in_library),
                "framework_prototypes_in_full_library_with_allowed_species": len(framework_allowed_in_library),
                "matching_library_examples": [
                    {
                        "formula": next(item["formula"] for item in all_internal_candidates if item["prototype_id"] == prototype_id),
                        "space_group": next(item["space_group_number"] for item in all_internal_candidates if item["prototype_id"] == prototype_id),
                    }
                    for prototype_id in framework_in_library[:5]
                ],
                "exact_candidate_ranks_after_forward_simulation": [
                    index
                    for index, candidate in enumerate(ranked, start=1)
                    if candidate["prototype_id"] in exact_ranked
                ],
                "framework_candidate_ranks_after_forward_simulation": [
                    index
                    for index, candidate in enumerate(ranked, start=1)
                    if candidate["prototype_id"] in framework_ranked
                ],
                "top_forward_ranked_candidates": ranked[:5],
                "inference_runtime_seconds": elapsed,
                "evaluation_note": "test composition supplied as an allowed-element pool; structural metrics computed only after ranking",
            }
        )
        for rank, candidate in enumerate(ranked, start=1):
            fit = candidate["forward_fit"]
            pics = fit["pics_comparison"] if fit is not None else {}
            paired = pics.get("matched_columns")
            distribution = pics.get("population_distribution", {})
            candidate_csv_rows.append(
                {
                    "example_number": example_number,
                    "forward_rank": rank,
                    "formula": candidate["formula"],
                    "elements": ";".join(candidate["element_symbols"]),
                    "species_count": candidate["species_count"],
                    "space_group": candidate["space_group"],
                    "space_group_rank": candidate["space_group_rank"],
                    "element_count_rank": candidate["element_count_rank"],
                    "pics_score_mode": fit["pics_score_mode"] if fit is not None else "failed",
                    "pics_distribution_wasserstein": distribution.get("log_relative_wasserstein"),
                    "matched_pics_log_error": (
                        paired.get("median_absolute_log_ratio_error")
                        if paired is not None
                        else None
                    ),
                    "matched_pics_spearman": (
                        paired.get("spearman_correlation") if paired is not None else None
                    ),
                    "geometry_f1": fit["geometry_f1"] if fit is not None else None,
                    "matched_columns": len(fit["matched_geometry_distances_pixel"])
                    if fit is not None
                    else 0,
                    "input_interior_columns": fit["target_interior_column_count"]
                    if fit is not None
                    else None,
                    "simulation_interior_columns": fit["simulation_interior_column_count"]
                    if fit is not None
                    else None,
                    "pixel_scale_angstrom_per_pixel": (
                        fit["pixel_scale_angstrom_per_pixel"]
                        if fit is not None
                        else None
                    ),
                    "field_of_view_angstrom": (
                        fit["field_of_view_angstrom"]
                        if fit is not None
                        else None
                    ),
                }
            )

    summary = {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "test",
        "test_examples_evaluated": len(output_rows),
        "test_ids_questions_and_messages_loaded": False,
        "test_answer_use": "distinct element symbols only as the permitted user-supplied pool before inference; full structure used only for post-ranking metrics",
        "candidate_library": "internal official training structures only; external references excluded",
        "classifier_retrained": False,
        "forward_candidate_budget_per_example": FORWARD_BUDGET,
        "mean_inference_runtime_seconds": float(
            np.mean([row["inference_runtime_seconds"] for row in output_rows])
        ),
        "examples_with_matched_pics_ranking": int(
            sum(
                bool(row["top_forward_ranked_candidates"])
                and row["top_forward_ranked_candidates"][0]["forward_fit"] is not None
                and row["top_forward_ranked_candidates"][0]["forward_fit"]["pics_score_mode"] == "matched_pics"
                for row in output_rows
            )
        ),
        "examples_with_distribution_pics_ranking": int(
            sum(
                bool(row["top_forward_ranked_candidates"])
                and row["top_forward_ranked_candidates"][0]["forward_fit"] is not None
                and row["top_forward_ranked_candidates"][0]["forward_fit"]["pics_score_mode"] == "pics_distribution"
                for row in output_rows
            )
        ),
        "top1_space_group_accuracy": float(
            np.mean([row["top1_space_group_correct"] for row in output_rows])
        ),
        "top5_space_group_recall": float(
            np.mean([row["true_space_group_in_top5"] for row in output_rows])
        ),
        "top1_element_count_accuracy": float(
            np.mean([row["top1_element_count_correct"] for row in output_rows])
        ),
        "framework_candidate_available_after_retrieval_count": int(
            sum(row["framework_candidate_prototypes_available_after_retrieval"] > 0 for row in output_rows)
        ),
        "framework_candidate_retrieved_at_forward_budget_count": int(
            sum(bool(row["framework_candidate_ranks_after_forward_simulation"]) for row in output_rows)
        ),
        "exact_candidate_available_after_retrieval_count": int(
            sum(row["exact_candidate_prototypes_available_after_retrieval"] > 0 for row in output_rows)
        ),
        "examples_with_exact_prototype_in_full_internal_library": int(
            sum(row["exact_prototypes_in_full_internal_library"] > 0 for row in output_rows)
        ),
        "examples_with_framework_in_full_internal_library": int(
            sum(row["framework_prototypes_in_full_internal_library"] > 0 for row in output_rows)
        ),
        "examples_with_allowed_species_framework_in_full_library": int(
            sum(row["framework_prototypes_in_full_library_with_allowed_species"] > 0 for row in output_rows)
        ),
        "examples": output_rows,
        "limitations": [
            "Element-pool results are conditional on being given the true test element set, as authorized for this demonstration.",
            "The sample is the first three rows of the pinned test stream and is too small to estimate general performance.",
            "AtomVision fit parameters include a searched pixel scale; scale estimates are not physically calibrated.",
            "The simplified convolution renderer previously showed poor-to-moderate agreement on three training examples and is not a validated forward model.",
            "Only 8 candidate structures per example receive AtomVision rendering and point-pattern registration; a correct prototype outside that shortlist cannot be recovered by the render stage.",
            "Forward ranking compares relative column-integrated signal after geometry-only peak registration; values are PICS-inspired and not absolute cross sections.",
            "Each image's matched column values are normalized by that image's median over all detected interior columns; species-level summaries use the candidate's projected column composition.",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    csv_path = OUTPUT_DIR / "ranked_candidates.csv"
    fields = list(candidate_csv_rows[0]) if candidate_csv_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidate_csv_rows)
    _save_pics_figure(output_rows)
    print(json.dumps({key: value for key, value in summary.items() if key != "examples"}, indent=2))
    for result in output_rows:
        print(
            f"Example {result['example_number']}: SG top5={result['true_space_group_in_top5']}, "
            f"count top1={result['top1_element_count_correct']}, "
            f"retrieved={result['candidate_counts']}, "
            f"framework ranks={result['framework_candidate_ranks_after_forward_simulation']}"
        )
    return summary


if __name__ == "__main__":
    run()
