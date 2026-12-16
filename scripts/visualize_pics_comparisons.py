"""Save target and AtomVision images registered by projected column positions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.pics import (
    _transform_points,
    align_projected_sites_to_peaks,
    detect_and_integrate_columns,
    group_projected_atoms,
)

DATASET = "knc6/microscopygpt-c2db-stem"
DATASET_REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
REPORT_DIR = Path("reports/pics_species_comparison")
RESULTS_PATH = REPORT_DIR / "results.json"
OUTPUT_PATH = REPORT_DIR / "comparisons.png"
IMAGE_SIZE = 256


def _load_examples(sample_size: int) -> list[dict[str, object]]:
    """Load a deterministic sample from the pinned training split only."""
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
            "image": np.asarray(row["image"]),
            "structure": parse_structure_answer(row["answer"]),
        }
        for row in rows
    ]


def _render(structure: object, pixel_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one structure with AtomVision and return pixels, sites and atomic numbers."""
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


def _threshold_summary(image: np.ndarray) -> str:
    """Summarize peak counts across a small threshold sweep at fixed spacing."""
    summaries = []
    for threshold in (0.10, 0.20, 0.25, 0.35, 0.45):
        try:
            measurement = detect_and_integrate_columns(
                image,
                threshold_fraction=threshold,
                min_distance_pixel=8,
            )
        except ValueError:
            summaries.append(f"{threshold:.2f}:failed")
            continue
        summaries.append(
            f"{threshold:.2f}:{measurement.detected_peak_count} found/"
            f"{len(measurement.integrated_signal)} integrated"
        )
    return "; ".join(summaries)


def make_figure(sample_size: int = 3) -> Path:
    """Create a target, raw-render and PICS-selected position overlay comparison."""
    import matplotlib.pyplot as plt

    report = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    expected_ids = [item["target_id"] for item in report["position_refined_pics"]["targets"]]
    examples = _load_examples(len(expected_ids))
    by_id = {example["id"]: example for example in examples}
    if any(identifier not in by_id for identifier in expected_ids):
        raise RuntimeError("seeded training sample does not match the PICS report IDs")

    chosen_ids = expected_ids[:sample_size]
    target_records = {
        item["target_id"]: item for item in report["position_refined_pics"]["targets"]
    }
    figure, axes = plt.subplots(
        len(chosen_ids), 3, figsize=(11, 3.6 * len(chosen_ids)), squeeze=False
    )

    for row, identifier in enumerate(chosen_ids):
        example = by_id[identifier]
        target = np.asarray(example["image"], dtype=np.float64)
        print(f"{identifier.split('-')[0]} threshold sweep: {_threshold_summary(target)}")
        record = target_records[identifier]
        pixel_scale = float(record["pixel_scale_angstrom_per_pixel"])
        raw_simulation, atom_pixels, atomic_numbers = _render(example["structure"], pixel_scale)
        measurements = detect_and_integrate_columns(target, threshold_fraction=0.35)
        centers, _weights, _ = group_projected_atoms(
            atom_pixels, atomic_numbers, target.shape
        )
        all_candidate_centers, _all_weights, _ = group_projected_atoms(
            atom_pixels,
            atomic_numbers,
            target.shape,
            interior_only=False,
        )
        match = align_projected_sites_to_peaks(
            centers,
            measurements.centers_pixel,
            target.shape,
        )
        selected_origin_shift = np.asarray(
            record.get("pics_selected_origin_shift_pixel", [0.0, 0.0]),
            dtype=np.float64,
        )
        total_translation = np.asarray(match.translation_pixel) + selected_origin_shift
        mapped_centers = _transform_points(
            all_candidate_centers,
            match.rotation_degree,
            match.reflected,
            total_translation,
            target.shape,
        )
        axes[row, 0].imshow(target, cmap="gray")
        axes[row, 0].scatter(
            measurements.detected_centers_pixel[:, 1],
            measurements.detected_centers_pixel[:, 0],
            s=55,
            facecolors="none",
            edgecolors="red",
            linewidths=1.1,
        )
        axes[row, 0].set_title(
            f"Target: {identifier.split('-')[0]}\n"
            f"{measurements.detected_peak_count} peaks; "
            f"{len(measurements.integrated_signal)} integrated"
        )
        axes[row, 1].imshow(raw_simulation, cmap="gray")
        axes[row, 1].set_title(f"AtomVision\n{pixel_scale:.3f} Å/pixel")
        axes[row, 2].imshow(target, cmap="gray")
        axes[row, 2].scatter(
            measurements.detected_centers_pixel[:, 1],
            measurements.detected_centers_pixel[:, 0],
            s=55,
            facecolors="none",
            edgecolors="red",
            linewidths=1.1,
        )
        delta = np.abs(
            mapped_centers[:, None, :] - measurements.detected_centers_pixel[None, :, :]
        )
        delta = np.minimum(delta, np.asarray(target.shape) - delta)
        all_peak_distances = np.linalg.norm(delta, axis=2)
        candidate_indices, peak_indices = linear_sum_assignment(all_peak_distances)
        matched = all_peak_distances[candidate_indices, peak_indices] <= 5.0
        matched_centers = mapped_centers[candidate_indices[matched]]
        matched_peak_indices = peak_indices[matched]
        unmatched_candidate_mask = np.ones(len(mapped_centers), dtype=bool)
        unmatched_candidate_mask[candidate_indices[matched]] = False
        matched_peak_mask = np.zeros(len(measurements.detected_centers_pixel), dtype=bool)
        matched_peak_mask[matched_peak_indices] = True
        unmatched_peaks = measurements.detected_centers_pixel[~matched_peak_mask]
        unmatched_candidates = mapped_centers[unmatched_candidate_mask]
        axes[row, 2].scatter(
            matched_centers[:, 1],
            matched_centers[:, 0],
            s=16,
            color="lime",
            edgecolors="black",
            linewidths=0.35,
            zorder=3,
        )
        if len(unmatched_peaks):
            axes[row, 2].scatter(
                unmatched_peaks[:, 1],
                unmatched_peaks[:, 0],
                s=38,
                marker="x",
                color="magenta",
                linewidths=1.2,
                zorder=4,
            )
        if len(unmatched_candidates):
            axes[row, 2].scatter(
                unmatched_candidates[:, 1],
                unmatched_candidates[:, 0],
                s=42,
                marker="+",
                color="orange",
                linewidths=1.1,
                zorder=4,
            )
        match_count = int(matched.sum())
        precision = match_count / len(mapped_centers)
        recall = match_count / len(measurements.detected_centers_pixel)
        full_f1 = 2 * precision * recall / (precision + recall) if match_count else 0.0
        axes[row, 2].set_title(
            f"Position overlay: F1 {full_f1:.2f}\n"
            f"{match_count}/{len(measurements.detected_centers_pixel)} peaks; "
            f"{len(mapped_centers)} model sites"
        )
        for axis in axes[row]:
            axis.set_axis_off()

    figure.suptitle(
        "PICS sample: training targets and native AtomVision renders\n"
        "Red rings = detected peaks; green dots = matched projected columns\n"
        "Magenta × = unmatched peaks; orange + = unmatched candidate columns",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=160)
    plt.close(figure)
    return OUTPUT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=3)
    arguments = parser.parse_args()
    output = make_figure(arguments.sample_size)
    print(f"saved={output}")


if __name__ == "__main__":
    main()
