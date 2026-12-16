"""Compare AtomVision convolution renders with a bounded training-image sample."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import rotate, shift
from skimage.registration import phase_cross_correlation

from symmetrystem.parsing import parse_structure_answer

DATASET = "knc6/microscopygpt-c2db-stem"
DATASET_REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
ATOMVISION_COMMIT = "83d2f89bcfc6a9a53476318a4659d952ea272f76"
OUTPUT_DIR = Path("reports/atomvision_reproduction")
IMAGE_SIZE = 256
PIXEL_SCALES_ANGSTROM = tuple(np.round(np.arange(0.04, 0.151, 0.005), 3)) + (
    0.16,
    0.18,
    0.20,
)
ROTATIONS_DEG = tuple(range(0, 360, 10))


def align_and_score(
    target: np.ndarray,
    simulated: np.ndarray,
    angles_deg: tuple[int, ...] = ROTATIONS_DEG,
) -> dict[str, object]:
    """Fit image pose, positive gain and background; return normalized residual details."""
    target_values = np.asarray(target, dtype=np.float64)
    moving_values = np.asarray(simulated, dtype=np.float64)
    if target_values.shape != moving_values.shape or target_values.ndim != 2:
        raise ValueError("target and simulated images must be same-shape 2D arrays")
    target_std = float(target_values.std())
    if target_std == 0 or float(moving_values.std()) == 0:
        raise ValueError("cannot align a constant image")

    window = np.outer(np.hanning(target_values.shape[0]), np.hanning(target_values.shape[1]))
    reference = (target_values - target_values.mean()) / target_std * window
    best: dict[str, object] | None = None
    for reflected in (False, True):
        oriented = np.fliplr(moving_values) if reflected else moving_values
        for angle in angles_deg:
            posed = rotate(
                oriented,
                angle,
                reshape=False,
                order=1,
                mode="constant",
                cval=float(np.median(moving_values)),
                prefilter=False,
            )
            posed_valid = rotate(
                np.ones_like(moving_values),
                angle,
                reshape=False,
                order=0,
                mode="constant",
                cval=0,
                prefilter=False,
            )
            moving_std = float(posed.std())
            if moving_std == 0:
                continue
            translation, _, _ = phase_cross_correlation(
                reference,
                (posed - posed.mean()) / moving_std * window,
                upsample_factor=5,
                disambiguate=True,
            )
            translation = (translation + np.asarray(target_values.shape) / 2) % np.asarray(
                target_values.shape
            ) - np.asarray(target_values.shape) / 2
            aligned = shift(
                posed,
                translation,
                order=1,
                mode="constant",
                cval=float(np.median(moving_values)),
                prefilter=False,
            )
            valid = (
                shift(
                    posed_valid,
                    translation,
                    order=0,
                    mode="constant",
                    cval=0,
                    prefilter=False,
                )
                > 0.5
            )
            if float(valid.mean()) < 0.5:
                continue
            target_support = target_values[valid]
            aligned_support = aligned[valid]
            aligned_mean = float(aligned_support.mean())
            gain = float(
                np.mean((aligned_support - aligned_mean) * (target_support - target_support.mean()))
                / np.mean((aligned_support - aligned_mean) ** 2)
            )
            gain = max(gain, 0.0)
            background = float(target_support.mean() - gain * aligned_mean)
            fitted = gain * aligned + background
            residual = target_values - fitted
            residual[~valid] = np.nan
            fitted[~valid] = np.nan
            support_std = float(target_support.std())
            nrmse = float(np.sqrt(np.mean(residual[valid] ** 2)) / support_std)
            correlation = float(np.corrcoef(target_support, aligned_support)[0, 1])
            if best is None or nrmse < best["normalized_rmse"]:
                best = {
                    "normalized_rmse": nrmse,
                    "correlation": correlation,
                    "rotation_deg": angle,
                    "reflected": reflected,
                    "translation_pixels": [float(value) for value in translation],
                    "gain": gain,
                    "background": background,
                    "aligned_image": aligned,
                    "fitted_image": fitted,
                    "residual_image": residual,
                    "overlap_fraction": float(valid.mean()),
                }
    if best is None:
        raise RuntimeError("no valid aligned pose was found")
    return best


def transform_points(
    points: np.ndarray,
    angle_deg: float,
    reflected: bool,
    translation_pixels: tuple[float, float] | list[float],
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Apply the image alignment pose to row/column points with periodic edges."""
    transformed = np.asarray(points, dtype=np.float64).copy()
    rows, columns = image_shape
    if reflected:
        transformed[:, 1] = columns - 1 - transformed[:, 1]
    center = np.asarray([(rows - 1) / 2, (columns - 1) / 2])
    angle = np.radians(angle_deg)
    rotation_matrix = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transformed = (transformed - center) @ rotation_matrix.T + center
    transformed += np.asarray(translation_pixels, dtype=np.float64)
    transformed[:, 0] %= rows
    transformed[:, 1] %= columns
    return transformed


def projected_column_sites(
    atom_pixels: np.ndarray,
    atomic_numbers: np.ndarray,
    image_shape: tuple[int, int],
    decimals: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Group projected atoms into image columns and sum their Z^1.7 weights."""
    positions = np.asarray(atom_pixels, dtype=np.float64).copy()
    positions[:, 0] %= image_shape[0]
    positions[:, 1] %= image_shape[1]
    positions = np.round(positions, decimals=decimals)
    positions[:, 0] %= image_shape[0]
    positions[:, 1] %= image_shape[1]
    grouped: dict[tuple[float, float], float] = {}
    for position, atomic_number in zip(positions, atomic_numbers, strict=True):
        key = (float(position[0]), float(position[1]))
        grouped[key] = grouped.get(key, 0.0) + float(atomic_number) ** 1.7
    centers = np.asarray(list(grouped), dtype=np.float64)
    weights = np.asarray(list(grouped.values()), dtype=np.float64)
    if len(centers) < 2:
        raise ValueError("PICS comparison requires at least two projected columns")
    return centers, weights


def integrate_column_signal(
    image: np.ndarray,
    centers: np.ndarray,
    background_percentile: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate background-subtracted image signal in periodic Voronoi cells."""
    values = np.asarray(image, dtype=np.float64)
    sites = np.asarray(centers, dtype=np.float64)
    if values.ndim != 2 or sites.ndim != 2 or sites.shape[1] != 2:
        raise ValueError("expected a 2D image and N row/column center coordinates")
    if len(sites) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("need at least two sites and finite image values")

    flat_rows, flat_columns = np.indices(values.shape).reshape(2, -1)
    labels = np.empty(values.size, dtype=np.int32)
    chunk_size = 4096
    for start in range(0, values.size, chunk_size):
        stop = min(start + chunk_size, values.size)
        row_delta = np.abs(flat_rows[start:stop, None] - sites[None, :, 0])
        col_delta = np.abs(flat_columns[start:stop, None] - sites[None, :, 1])
        row_delta = np.minimum(row_delta, values.shape[0] - row_delta)
        col_delta = np.minimum(col_delta, values.shape[1] - col_delta)
        labels[start:stop] = np.argmin(row_delta**2 + col_delta**2, axis=1)

    areas = np.bincount(labels, minlength=len(sites)).astype(np.float64)
    background = float(np.percentile(values, background_percentile))
    integrated = np.bincount(
        labels,
        weights=values.ravel() - background,
        minlength=len(sites),
    )
    return integrated, areas


def pics_score(
    image: np.ndarray,
    centers: np.ndarray,
    predicted_weights: np.ndarray,
) -> dict[str, float]:
    """Compare relative column-integrated signal with projected Z^1.7 weights."""
    observed, areas = integrate_column_signal(image, centers)
    expected = np.asarray(predicted_weights, dtype=np.float64)
    if expected.shape != observed.shape or np.any(expected < 0):
        raise ValueError("predicted column weights must match the site count and be nonnegative")

    # A fitted common background is proportional to each Voronoi cell's pixel area.
    design = np.column_stack((expected, areas))
    gain, background = np.linalg.lstsq(design, observed, rcond=None)[0]
    gain = max(float(gain), 0.0)
    if gain == 0:
        background = float(np.mean(observed) / np.mean(areas))
    fitted = gain * expected + float(background) * areas
    residual = observed - fitted
    observed_std = float(observed.std())
    normalized_rmse = (
        float(np.sqrt(np.mean(residual**2)) / observed_std) if observed_std > 0 else float("nan")
    )
    adjusted = observed - float(background) * areas
    observed_relative = adjusted / max(float(np.mean(adjusted)), np.finfo(float).eps)
    expected_relative = expected / max(float(np.mean(expected)), np.finfo(float).eps)
    correlation = (
        float(np.corrcoef(adjusted, expected)[0, 1])
        if adjusted.std() > 0 and expected.std() > 0
        else float("nan")
    )
    return {
        "normalized_rmse": normalized_rmse,
        "correlation": correlation,
        "fitted_gain": gain,
        "fitted_residual_background_per_pixel": float(background),
        "column_count": len(expected),
        "background_estimate_percentile": 5.0,
        "observed_relative_weights": observed_relative.tolist(),
        "predicted_relative_weights": expected_relative.tolist(),
    }


def _render(structure: object, px_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call AtomVision and return image, projected atom pixels and atomic numbers."""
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
    ).simulate_surface(
        atoms,
        px_scale=px_scale,
        rot=0,
        shift=[0, 0],
    )
    return (
        np.asarray(image, dtype=np.float64),
        np.asarray(atom_pixels, dtype=np.float64),
        np.asarray(atomic_numbers, dtype=np.int64),
    )


def _load_training_examples(sample_size: int) -> tuple[str, list[dict[str, object]]]:
    """Stream only the first requested training rows and their image/answer fields."""
    from datasets import load_dataset

    revision = DATASET_REVISION
    rows = (
        load_dataset(
            DATASET,
            split="train",
            streaming=True,
            revision=revision,
        )
        .select_columns(["id", "answer", "image"])
        .take(sample_size)
    )
    examples = []
    for row in rows:
        image = np.asarray(row["image"])
        if image.ndim != 2:
            raise ValueError(
                f"expected grayscale training image for {row['id']}, got {image.shape}"
            )
        examples.append(
            {
                "id": str(row["id"]),
                "structure": parse_structure_answer(row["answer"]),
                "target_image": image,
            }
        )
    return revision, examples


def reproduce(sample_size: int = 3) -> dict[str, object]:
    """Render a small training sample and rank its supplied structures against decoys."""
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2 to include a decoy")
    revision, examples = _load_training_examples(sample_size)
    if len(examples) < 2:
        raise RuntimeError("training stream returned too few examples")

    render_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    candidate_ids = [example["id"] for example in examples]
    render_started = perf_counter()
    for candidate_index, example in enumerate(examples):
        for px_scale in PIXEL_SCALES_ANGSTROM:
            render_cache[(candidate_index, px_scale)] = _render(example["structure"], px_scale)
    render_seconds = perf_counter() - render_started

    comparison_started = perf_counter()
    records = []
    best_fits: dict[str, dict[str, object]] = {}
    for target_index, example in enumerate(examples):
        target = example["target_image"]
        candidate_results = []
        for candidate_index, candidate_id in enumerate(candidate_ids):
            best_candidate: dict[str, object] | None = None
            best_candidate_fit: dict[str, object] | None = None
            best_candidate_sites: tuple[np.ndarray, np.ndarray] | None = None
            for px_scale in PIXEL_SCALES_ANGSTROM:
                simulated, atom_pixels, atomic_numbers = render_cache[(candidate_index, px_scale)]
                fit = align_and_score(
                    target,
                    simulated,
                )
                result = {
                    key: value
                    for key, value in fit.items()
                    if key not in {"aligned_image", "fitted_image", "residual_image"}
                }
                result["candidate_id"] = candidate_id
                result["pixel_scale_angstrom_per_pixel"] = px_scale
                result["field_of_view_angstrom"] = px_scale * (IMAGE_SIZE - 1)
                if (
                    best_candidate is None
                    or result["normalized_rmse"] < best_candidate["normalized_rmse"]
                ):
                    best_candidate = result
                    best_candidate_fit = fit
                    best_candidate_sites = projected_column_sites(
                        atom_pixels,
                        atomic_numbers,
                        target.shape,
                    )
            if best_candidate is None or best_candidate_fit is None or best_candidate_sites is None:
                raise RuntimeError("candidate search did not produce a fitted image")

            centers, predicted_weights = best_candidate_sites
            centers = transform_points(
                centers,
                angle_deg=float(best_candidate_fit["rotation_deg"]),
                reflected=bool(best_candidate_fit["reflected"]),
                translation_pixels=best_candidate_fit["translation_pixels"],
                image_shape=target.shape,
            )
            target_pics = pics_score(target, centers, predicted_weights)
            simulated_pics = pics_score(
                best_candidate_fit["aligned_image"],
                centers,
                predicted_weights,
            )
            best_candidate["pics"] = {
                "target": target_pics,
                "aligned_simulation": simulated_pics,
                "alignment_scale_source": "best pixel-fit scale and pose",
            }
            if candidate_index == target_index:
                best_fits[example["id"]] = best_candidate_fit
            candidate_results.append(best_candidate)
        candidate_results.sort(key=lambda result: result["normalized_rmse"])
        true_rank = next(
            rank
            for rank, result in enumerate(candidate_results, start=1)
            if result["candidate_id"] == example["id"]
        )
        pics_candidates = sorted(
            candidate_results,
            key=lambda result: result["pics"]["target"]["normalized_rmse"],
        )
        true_pics_rank = next(
            rank
            for rank, result in enumerate(pics_candidates, start=1)
            if result["candidate_id"] == example["id"]
        )
        true_pics = next(
            result["pics"]["target"]
            for result in candidate_results
            if result["candidate_id"] == example["id"]
        )
        records.append(
            {
                "target_id": example["id"],
                "candidate_count": len(candidate_results),
                "true_structure_rank": true_rank,
                "true_structure_pics_rank": true_pics_rank,
                "true_structure_pics": true_pics,
                "candidates": candidate_results,
                "pics_candidate_order": [result["candidate_id"] for result in pics_candidates],
            }
        )
    comparison_seconds = perf_counter() - comparison_started

    report: dict[str, object] = {
        "dataset": DATASET,
        "revision": revision,
        "split": "train",
        "columns_read": ["id", "answer", "image"],
        "official_test_accessed": False,
        "sample_selection": "first rows of the pinned training stream; descriptive only",
        "sample_size": len(examples),
        "candidate_ids": candidate_ids,
        "atomvision_version": version("atomvision"),
        "atomvision_repository_commit": ATOMVISION_COMMIT,
        "renderer": {
            "class": "atomvision.data.stemconv.STEMConv",
            "output_size_pixels": [IMAGE_SIZE, IMAGE_SIZE],
            "power_factor": 1.7,
            "gaussian_width_angstrom": 0.5,
            "lorentzian_width_angstrom": 0.5,
            "lorentzian_intensity_ratio": 0.5,
            "pixel_scales_angstrom_per_pixel": list(PIXEL_SCALES_ANGSTROM),
            "rotations_deg": list(ROTATIONS_DEG),
            "reflection_tested": True,
            "fit_nuisance_parameters": [
                "rotation",
                "reflection",
                "non-wrapping translation",
                "fitted pixel scale",
                "positive gain",
                "constant background",
            ],
            "surface_generation": "not applied; answer already provides a 2D slab cell",
        },
        "pics_method": {
            "type": "relative PICS-inspired comparison; not absolute cross sections",
            "column_regions": "periodic Voronoi regions centered on projected candidate columns",
            "column_prediction": "sum of atomic_number^1.7 for atoms sharing a projected column",
            "image_background": "5th percentile subtracted, then residual constant background fitted per cell area",
            "global_gain": "one fitted positive gain per image comparison",
            "candidate_scale_and_pose": "selected using pixel fit before PICS column scoring",
            "physical_pixel_area_applied": False,
            "absolute_detector_calibration_available": False,
        },
        "timing_seconds": {
            "rendering_all_candidates_and_scales": render_seconds,
            "alignment_and_scoring": comparison_seconds,
        },
        "targets": records,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "README.md").write_text(_render_markdown(report), encoding="utf-8")
    _save_figure(examples, best_fits, OUTPUT_DIR / "comparisons.png")
    _save_pics_figure(records, OUTPUT_DIR / "pics_column_weights.png")
    return report


def _render_markdown(report: dict[str, object]) -> str:
    lines = [
        "# AtomVision training-image reproduction",
        "",
        f"Dataset revision: `{report['revision']}`",
        f"Examples: {report['sample_size']} from the start of the official training stream.",
        "No official test records or model checkpoints were accessed or loaded.",
        "",
        "## Method",
        "",
        (
            "Used AtomVision's convolution approximation on the answer-provided slab cell. For "
            "each candidate structure, searched the stated pixel scales and 10-degree in-plane "
            "rotations, also testing a reflection. Scale was searched to match the atomic spacing. "
            "Translation was estimated by phase correlation; image rotation and translation do "
            "not wrap content across the edges. Scores use only the shared valid overlap. A "
            "positive linear gain and constant background were fitted before scoring. The score "
            "is normalized RMSE: residual RMS divided by the target image's standard deviation "
            "within that overlap. Correlation is reported as a second descriptive metric."
        ),
        "",
        (
            "The image-only comparison ranks each target's own training structure against the "
            "other structures in this small sample. This is a tiny candidate pool, not an "
            "evaluation of the full retrieval system."
        ),
        "",
        "## Results",
        "",
        "| Target | Correct structure rank | Correct fit NRMSE | Correlation | Pixel scale (Å/pixel) | Field of view (Å) | Valid overlap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target in report["targets"]:
        true_result = next(
            candidate
            for candidate in target["candidates"]
            if candidate["candidate_id"] == target["target_id"]
        )
        lines.append(
            f"| `{target['target_id']}` | {target['true_structure_rank']} / "
            f"{target['candidate_count']} | {true_result['normalized_rmse']:.3f} | "
            f"{true_result['correlation']:.3f} | "
            f"{true_result['pixel_scale_angstrom_per_pixel']:.3f} | "
            f"{true_result['field_of_view_angstrom']:.2f} | "
            f"{true_result['overlap_fraction']:.2f} |"
        )
    lines.extend(
        [
            "",
            "![Training image and best aligned AtomVision render](comparisons.png)",
            "",
            "## Relative PICS-inspired column comparison",
            "",
            (
                "For each candidate's best pixel-fit pose and scale, projected atomic sites were "
                "grouped into columns. The image was integrated over periodic Voronoi regions "
                "around those sites, then compared with the structure's summed Z^1.7 column "
                "weights using one shared gain and an area-scaled background. Candidate scale "
                "and pose were chosen by the pixel fit first, so this is a conditional intensity "
                "diagnostic rather than an independent PICS-only search."
            ),
            "",
            "| Target | Correct structure PICS rank | PICS NRMSE | PICS correlation | Projected columns |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for target in report["targets"]:
        pics = target["true_structure_pics"]
        lines.append(
            f"| `{target['target_id']}` | {target['true_structure_pics_rank']} / "
            f"{target['candidate_count']} | {pics['normalized_rmse']:.3f} | "
            f"{pics['correlation']:.3f} | {pics['column_count']} |"
        )
    lines.extend(
        [
            "",
            "![Relative integrated column signal compared with projected Z^1.7 weights](pics_column_weights.png)",
            "",
            "## Limitations",
            "",
            (
                "This is a three-record, ordered-prefix sample. The best scale and pose were "
                "selected using each target image, so scores are optimistic fit diagnostics "
                "rather than held-out generalization metrics. The candidate pool contains only "
                "these same structures. AtomVision uses a simplified projected convolution "
                "model, not multislice electron scattering; it adds no dataset-specific "
                "blur/noise here. The scale grid, coordinate setting, crop, image normalization "
                "and simulator-generation settings may differ from the competition data. The "
                "relative column integral is PICS-inspired, not an absolute probe integrated "
                "cross section: detector/current calibration and known physical pixel area are "
                "unavailable. The predicted column positions also come from each candidate, and "
                "registration/scale were selected by pixel fitting. The fitted 12.75–14.03 Å "
                "fields of view are below the paper's stated minimum 25 Å; this mismatch means "
                "the fitted pixel scale is not yet physically validated. A weak or strong score "
                "does not by itself identify which assumption is responsible."
            ),
            "",
            "Full candidate rankings, fitted parameters and timings are in `results.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def _save_pics_figure(records: list[dict[str, object]], output_path: Path) -> None:
    """Plot normalized observed and predicted PICS-inspired weights per training target."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(records), figsize=(4 * len(records), 4))
    if len(records) == 1:
        axes = [axes]
    for index, (axis, record) in enumerate(zip(axes, records, strict=True), start=1):
        pics = record["true_structure_pics"]
        observed = np.asarray(pics["observed_relative_weights"])
        predicted = np.asarray(pics["predicted_relative_weights"])
        axis.scatter(predicted, observed, s=12, alpha=0.65)
        limits = [0.0, max(float(predicted.max()), float(observed.max()), 1.0)]
        axis.plot(limits, limits, color="black", linewidth=1, linestyle="--")
        axis.set(
            xlim=limits,
            ylim=limits,
            xlabel="Predicted relative column weight",
            ylabel="Observed relative integrated signal",
        )
        axis.set_title(
            f"Training image {index}\nr={pics['correlation']:.2f}, "
            f"NRMSE={pics['normalized_rmse']:.2f}"
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _save_figure(
    examples: list[dict[str, object]],
    best_fits: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)))
    if len(examples) == 1:
        axes = np.asarray([axes])
    for index, example in enumerate(examples):
        identifier = example["id"]
        fit = best_fits[identifier]
        valid = np.isfinite(fit["fitted_image"])
        target_display = np.asarray(example["target_image"], dtype=float).copy()
        target_display[~valid] = np.nan
        axes[index, 0].imshow(target_display, cmap="gray")
        axes[index, 0].set_title(f"Training image {index + 1}\nmatched overlap")
        axes[index, 1].imshow(fit["fitted_image"], cmap="gray")
        axes[index, 1].set_title(f"Aligned AtomVision render\nNRMSE {fit['normalized_rmse']:.3f}")
        limit = max(float(np.nanquantile(np.abs(fit["residual_image"]), 0.99)), 1.0)
        axes[index, 2].imshow(fit["residual_image"], cmap="RdBu_r", vmin=-limit, vmax=limit)
        axes[index, 2].set_title("Target − fitted render")
        for axis in axes[index]:
            axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=3)
    arguments = parser.parse_args()
    result = reproduce(arguments.sample_size)
    ranks = [target["true_structure_rank"] for target in result["targets"]]
    pics_ranks = [target["true_structure_pics_rank"] for target in result["targets"]]
    print(
        f"revision={result['revision']} examples={result['sample_size']} "
        f"pixel_ranks={ranks} relative_pics_ranks={pics_ranks}"
    )
    print(f"report={OUTPUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
