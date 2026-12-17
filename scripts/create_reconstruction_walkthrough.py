"""Create a focused, one-example reconstruction and relative-PICS walkthrough."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from pymatgen.core import Structure

from symmetrystem.pics import align_projected_sites_to_peaks
from symmetrystem.reconstruction import (
    DEFAULT_DATABASE,
    _detect_columns_with_threshold_fallback,
    _projected_species_by_peak,
    _render_candidate,
    reconstruct_image,
)

DATASET = "knc6/microscopygpt-c2db-stem"
REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
EXAMPLE_NUMBER = 4
TEST_ROW_OFFSET = EXAMPLE_NUMBER - 1
OUTPUT_DIR = Path("reports/reconstruction_walkthrough")
PIXEL_SCALE_ANGSTROM = 0.05


def _load_example() -> np.ndarray:
    """Stream only the same previously authorized image, never its answer field."""
    from datasets import load_dataset

    stream = load_dataset(
        DATASET,
        split="test",
        streaming=True,
        revision=REVISION,
    ).select_columns(["image"])
    rows = list(stream.skip(TEST_ROW_OFFSET).take(1))
    if len(rows) != 1:
        raise RuntimeError(f"could not read previously used test example {EXAMPLE_NUMBER}")
    return np.asarray(rows[0]["image"])


def _load_structure(prototype_id: str) -> Structure:
    with sqlite3.connect(DEFAULT_DATABASE) as connection:
        row = connection.execute(
            "SELECT full_structure_json FROM prototypes WHERE prototype_id=?",
            (prototype_id,),
        ).fetchone()
    if row is None:
        raise KeyError(f"prototype {prototype_id!r} is absent from the internal library")
    return Structure.from_dict(json.loads(row[0]))


def _make_figure(
    image: np.ndarray,
    simulation: np.ndarray,
    target_columns: Any,
    simulation_columns: Any,
    aligned: Any,
    pics: dict[str, Any],
    model_summary: dict[str, Any],
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    input_axis, detected_axis, sim_axis, overlay_axis, pics_axis, summary_axis = axes.ravel()

    input_axis.imshow(image, cmap="gray")
    input_axis.set_title("1 · Test STEM image")

    detected_axis.imshow(image, cmap="gray")
    detected = target_columns.detected_centers_pixel
    complete = target_columns.centers_pixel
    detected_axis.scatter(detected[:, 1], detected[:, 0], s=30, facecolors="none", edgecolors="tab:red", label="Detected peaks")
    detected_axis.scatter(complete[:, 1], complete[:, 0], s=9, color="tab:cyan", label="Complete columns used for PICS")
    detected_axis.set_title(
        f"2 · Peak finding\n{len(detected)} peaks; {len(complete)} complete columns"
    )
    detected_axis.legend(loc="lower right", fontsize=7)

    sim_axis.imshow(simulation, cmap="gray")
    sim_axis.set_title(
        f"3 · AtomVision forward simulation\n"
        f"{model_summary['candidate_formula']} · {PIXEL_SCALE_ANGSTROM:.2f} Å/px"
    )

    overlay_axis.imshow(image, cmap="gray")
    overlay_axis.scatter(complete[:, 1], complete[:, 0], s=30, facecolors="none", edgecolors="tab:cyan", label="Input columns")
    all_candidate = aligned.aligned_centers_pixel
    overlay_axis.scatter(all_candidate[:, 1], all_candidate[:, 0], s=26, marker="x", color="tab:red", label="Aligned simulated columns")
    overlay_axis.scatter(
        all_candidate[aligned.candidate_indices, 1],
        all_candidate[aligned.candidate_indices, 0],
        s=50,
        marker="+",
        linewidths=1.5,
        color="yellow",
        label="Matched pairs",
    )
    overlay_axis.set_title(
        f"4 · Geometry-only alignment\n"
        f"{len(aligned.candidate_indices)} matched; F1={aligned.f1_score:.2f}"
    )
    overlay_axis.legend(loc="lower right", fontsize=7)

    matched = pics["matched_columns"]
    observed = np.asarray(matched["target_relative_pics"])
    predicted = np.asarray(matched["simulation_relative_pics"])
    labels = _projected_species_by_peak(
        model_summary["atom_pixels"],
        model_summary["atomic_numbers"],
        simulation_columns.centers_pixel[aligned.candidate_indices],
        image.shape,
    )
    colors = {"Ni": "tab:blue", "S": "tab:orange"}
    for species in sorted(set(labels)):
        indices = [i for i, label in enumerate(labels) if label == species]
        pics_axis.scatter(
            predicted[indices], observed[indices],
            color=colors.get(species, "tab:purple"), label=f"Candidate {species}",
            s=45, alpha=0.85,
        )
    maximum = max(float(observed.max()), float(predicted.max()), 1.0)
    pics_axis.plot([0, maximum], [0, maximum], "k--", linewidth=1, label="Equal relative signal")
    pics_axis.set_xlabel("AtomVision column signal / its image median")
    pics_axis.set_ylabel("Test-image column signal / its image median")
    pics_axis.set_title(
        "5 · Matched relative PICS-inspired values\n"
        f"n={len(observed)}; median |log ratio|={matched['median_absolute_log_ratio_error']:.3f}"
    )
    pics_axis.legend(fontsize=7)

    summary_axis.axis("off")
    sg_text = ", ".join(
        f"{item['space_group']} ({item['score_uncalibrated']:.2f})"
        for item in model_summary["space_group_predictions"]
    )
    count_text = ", ".join(
        f"{item['element_count']} ({item['score_uncalibrated']:.2f})"
        for item in model_summary["element_count_predictions"]
    )
    candidate_counts = model_summary["candidate_counts"]
    count_tier_text = (
        f"Fallback to {candidate_counts['fallback_element_count']} species: no compatible "
        f"{candidate_counts['preferred_element_count']}-species prototype in the internal library"
        if candidate_counts["count_fallback_used"]
        else f"Preferred {candidate_counts['preferred_element_count']}-species tier"
    )
    summary_axis.text(
        0.01, 0.98,
        "6 · What the pipeline concluded\n\n"
        f"Reference composition (shown after inference): {model_summary['reference_formula']}\n"
        f"Allowed-element pool supplied to retrieval: {', '.join(model_summary['allowed_elements'])}\n\n"
        f"Model SG top five (scores are uncalibrated):\n{sg_text}\n\n"
        f"Predicted number of species (score):\n{count_text}\n\n"
        f"Leading retrieved structure: {model_summary['candidate_formula']}\n"
        f"Count-selection tier: {count_tier_text}\n"
        f"Candidate SG: {model_summary['candidate_space_group']}\n"
        f"Reference SG (evaluation only): {model_summary['reference_space_group']}\n"
        f"Detected interior columns: {len(target_columns.centers_pixel)} input, "
        f"{len(simulation_columns.centers_pixel)} simulated\n"
        f"PICS proxy: median absolute log ratio "
        f"{matched['median_absolute_log_ratio_error']:.3f}; "
        f"Spearman r={matched['spearman_correlation']:.2f}",
        va="top", ha="left", fontsize=9, family="sans-serif",
    )

    for axis in (input_axis, detected_axis, sim_axis, overlay_axis):
        axis.set_axis_off()
    figure.suptitle(
        "One-example walkthrough · image → predictions → retrieval → simulation → column signal",
        fontsize=14,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "walkthrough.png", dpi=180)
    plt.close(figure)
    plt.imsave(OUTPUT_DIR / "test_image.png", image, cmap="gray")
    plt.imsave(OUTPUT_DIR / "atomvision_simulation.png", simulation, cmap="gray")


def run() -> dict[str, Any]:
    # Reuse previously recorded, user-authorized metadata while refreshing only
    # the image analysis. This keeps the answer field out of this rerun.
    prior_summary_path = OUTPUT_DIR / "walkthrough.json"
    prior_summary = json.loads(prior_summary_path.read_text(encoding="utf-8"))
    image = _load_example()
    allowed_elements = prior_summary["allowed_elements"]

    # Inference uses image pixels plus the previously authorized allowed-element pool.
    prediction = reconstruct_image(image, allowed_elements)
    leading = prediction["ranked_candidates"][0]
    fit = leading["forward_fit"]
    if fit is None or fit["pics_score_mode"] != "matched_pics":
        raise RuntimeError("selected example no longer produces a matched-PICS comparison")

    candidate_structure = _load_structure(leading["prototype_id"])
    candidate_for_render = {**leading, "full_structure": candidate_structure.as_dict()}
    simulation, atom_pixels, atomic_numbers = _render_candidate(
        candidate_for_render, PIXEL_SCALE_ANGSTROM, image.shape
    )
    target_columns, target_threshold = _detect_columns_with_threshold_fallback(image)
    simulation_columns, simulation_threshold = _detect_columns_with_threshold_fallback(simulation)
    aligned = align_projected_sites_to_peaks(
        simulation_columns.centers_pixel,
        target_columns.centers_pixel,
        image.shape,
        max_match_distance_pixel=5.0,
        angle_step_degree=10,
    )
    pics = fit["pics_comparison"]
    matched = pics["matched_columns"]

    model_summary = {
        "reference_formula": prior_summary["reference_formula"],
        "reference_species_counts_in_supplied_cell": prior_summary[
            "reference_species_counts_in_supplied_cell"
        ],
        "reference_space_group": prior_summary["reference_space_group"],
        "reference_element_count": prior_summary["reference_element_count"],
        "allowed_elements": allowed_elements,
        "space_group_predictions": prediction["suggested_space_groups"],
        "element_count_predictions": prediction["suggested_element_counts"],
        "candidate_formula": leading["formula"],
        "candidate_space_group": int(leading["space_group"]),
        "candidate_lattice_lengths_angstrom": leading["lattice_lengths_angstrom"],
        "candidate_lattice_angles_degree": leading["lattice_angles_degree"],
        "candidate_species": leading["element_symbols"],
        "candidate_count_tier": leading["element_count_tier"],
        "candidate_count_fallback_reason": leading["count_fallback_reason"],
        "candidate_counts": prediction["candidate_counts"],
        "candidate_count_policy": prediction["candidate_count_policy"],
        "candidate_geometry_f1": float(aligned.f1_score),
        "candidate_matched_column_count": len(aligned.candidate_indices),
        "target_detected_peak_count": int(target_columns.detected_peak_count),
        "target_interior_column_count": len(target_columns.centers_pixel),
        "simulation_detected_peak_count": int(simulation_columns.detected_peak_count),
        "simulation_interior_column_count": len(simulation_columns.centers_pixel),
        "target_detection_threshold_fraction": float(target_threshold),
        "simulation_detection_threshold_fraction": float(simulation_threshold),
        "pixel_scale_angstrom_per_pixel": PIXEL_SCALE_ANGSTROM,
        "field_of_view_angstrom": float(PIXEL_SCALE_ANGSTROM * (image.shape[1] - 1)),
        "pics_score_mode": fit["pics_score_mode"],
        "pics_median_absolute_log_ratio_error": float(matched["median_absolute_log_ratio_error"]),
        "pics_rms_log_ratio_error": float(matched["rms_log_ratio_error"]),
        "pics_spearman_correlation": float(matched["spearman_correlation"]),
        "test_image_shape_pixels": list(image.shape),
        "source_test_row_number": EXAMPLE_NUMBER,
        "test_ids_questions_and_messages_loaded": False,
        "reference_truth_used_for_inference": False,
        "element_symbols_from_answer_used_as_user_supplied_pool": True,
        "allowed_element_pool_derived_from_answer_as_previously_authorized": True,
        "candidate_source": "internal training structure library",
    }
    model_summary["atom_pixels"] = atom_pixels
    model_summary["atomic_numbers"] = atomic_numbers
    _make_figure(image, simulation, target_columns, simulation_columns, aligned, pics, model_summary)
    del model_summary["atom_pixels"]
    del model_summary["atomic_numbers"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "walkthrough.json").write_text(json.dumps(model_summary, indent=2) + "\n")
    csv_lines = ["matched_pair,candidate_projected_species,image_relative_signal,simulation_relative_signal,absolute_log_ratio_error"]
    signatures = pics["matched_projected_species_signatures"]
    for i, (observed, simulated, signature) in enumerate(
        zip(matched["target_relative_pics"], matched["simulation_relative_pics"], signatures, strict=True),
        start=1,
    ):
        csv_lines.append(
            f"{i},{signature},{observed:.8f},{simulated:.8f},{abs(float(np.log(observed / simulated))):.8f}"
        )
    (OUTPUT_DIR / "matched_pics_values.csv").write_text("\n".join(csv_lines) + "\n")
    return model_summary


if __name__ == "__main__":
    summary = run()
    print(json.dumps(summary, indent=2))
