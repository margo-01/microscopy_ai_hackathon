"""Controlled image-symmetry robustness experiment using ideal monolayer graphene."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import spglib
from pymatgen.core import Lattice, Structure
from scipy.ndimage import gaussian_filter, rotate

OUTPUT = Path("reports/graphene_symmetry_robustness")
MPL_CONFIG = Path("cache/matplotlib")
IMAGE_SIZE = 256
FIELD_OF_VIEW_ANGSTROM = 25.0
LATTICE_PARAMETER_ANGSTROM = 2.46
SIGMA_SWEEP_ANGSTROM = (0.10, 0.25, 0.50, 0.75, 1.00, 1.50)
NOISE_SWEEP_PEAK_FRACTION = (0.0, 0.01, 0.025, 0.05, 0.10, 0.20)
N_NOISE_REPEATS = 30
RANDOM_SEED = 42
MINIMUM_CONTRAST_CV = 0.001


def graphene_reference() -> tuple[Structure, int, int]:
    """Construct an ideal 2-atom graphene cell; return structure, SG, layer group."""
    structure = Structure(
        Lattice.from_parameters(
            LATTICE_PARAMETER_ANGSTROM,
            LATTICE_PARAMETER_ANGSTROM,
            20.0,
            90.0,
            90.0,
            60.0,
        ),
        ["C", "C"],
        [[0.0, 0.0, 0.5], [1 / 3, 1 / 3, 0.5]],
    )
    cell = (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers)
    space_dataset = spglib.get_symmetry_dataset(cell, symprec=0.001)
    layer_dataset = spglib.get_symmetry_layerdataset(
        cell, aperiodic_dir=2, symprec=0.001
    )
    if space_dataset is None or layer_dataset is None:
        raise RuntimeError("spglib could not label the ideal graphene reference cell")
    return structure, int(space_dataset.number), int(layer_dataset.number)


def _add_bilinear(image: np.ndarray, x_px: float, y_px: float, weight: float) -> None:
    """Deposit one projected atom at subpixel coordinates using bilinear weights."""
    x0 = int(np.floor(x_px))
    y0 = int(np.floor(y_px))
    dx = x_px - x0
    dy = y_px - y0
    for row, wy in ((y0, 1.0 - dy), (y0 + 1, dy)):
        for col, wx in ((x0, 1.0 - dx), (x0 + 1, dx)):
            if 0 <= row < image.shape[0] and 0 <= col < image.shape[1]:
                image[row, col] += weight * wx * wy


def render_graphene(sigma_angstrom: float) -> np.ndarray:
    """Render a 256×256 projected carbon-column image with Gaussian width sigma.

    The ideal infinite lattice is sampled over a 25 Å square field. Atomic
    columns have relative weight Z^1.7. Pixel values remain arbitrary linear
    signal units; no clipping or per-image normalization is applied.
    """
    if sigma_angstrom <= 0:
        raise ValueError("sigma_angstrom must be positive")
    pixel_angstrom = FIELD_OF_VIEW_ANGSTROM / IMAGE_SIZE
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
    center = (IMAGE_SIZE - 1) / 2
    a = LATTICE_PARAMETER_ANGSTROM
    a1 = np.array([a, 0.0])
    a2 = np.array([a / 2, np.sqrt(3) * a / 2])
    basis = (np.array([0.0, 0.0]), (a1 + a2) / 3)
    carbon_weight = 6**1.7

    for n in range(-9, 10):
        for m in range(-9, 10):
            lattice_origin = n * a1 + m * a2
            for site in basis:
                x, y = lattice_origin + site
                col = center + x / pixel_angstrom
                row = center - y / pixel_angstrom
                _add_bilinear(image, col, row, carbon_weight)

    image = gaussian_filter(
        image,
        sigma=sigma_angstrom / pixel_angstrom,
        mode="constant",
        cval=0.0,
        truncate=4.0,
    )
    return image


def sixfold_subgroup_score(image: np.ndarray) -> float | None:
    """Return 120° rotation correlation, probing graphene's 3-fold site axis.

    Correlation uses a circular 8.5 Å central support to avoid square-crop edges.
    It is an image-symmetry diagnostic, not a space-group classifier.
    """
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected image shape {(IMAGE_SIZE, IMAGE_SIZE)}")
    pixel_angstrom = FIELD_OF_VIEW_ANGSTROM / IMAGE_SIZE
    axis = np.arange(IMAGE_SIZE) - (IMAGE_SIZE - 1) / 2
    yy, xx = np.meshgrid(axis * pixel_angstrom, axis * pixel_angstrom, indexing="ij")
    mask = xx**2 + yy**2 <= 8.5**2
    region = image[mask]
    mean_signal = float(np.mean(region))
    contrast_cv = float(np.std(region) / mean_signal) if mean_signal > 0 else 0.0
    if contrast_cv < MINIMUM_CONTRAST_CV:
        return None
    rotated = rotate(image, 120.0, reshape=False, order=3, mode="constant", cval=0.0)
    first = image[mask]
    second = rotated[mask]
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.dot(first, second) / denominator) if denominator > 0 else float("nan")


def run_experiment() -> dict[str, object]:
    """Run blur and noise sweeps; save numerical data, plots, and methods note."""
    _configure_matplotlib()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _structure, space_group, layer_group = graphene_reference()
    if space_group != 191 or layer_group != 80:
        raise AssertionError(
            f"unexpected graphene reference labels: SG {space_group}, LG {layer_group}"
        )

    blur_results = []
    for sigma in SIGMA_SWEEP_ANGSTROM:
        image = render_graphene(sigma)
        axis = np.arange(IMAGE_SIZE) - (IMAGE_SIZE - 1) / 2
        yy, xx = np.meshgrid(
            axis * FIELD_OF_VIEW_ANGSTROM / IMAGE_SIZE,
            axis * FIELD_OF_VIEW_ANGSTROM / IMAGE_SIZE,
            indexing="ij",
        )
        mask = xx**2 + yy**2 <= 8.5**2
        region = image[mask]
        blur_results.append(
            {
                "sigma_angstrom": sigma,
                "contrast_cv": float(region.std() / region.mean()),
                "rotation_score_120deg": sixfold_subgroup_score(image),
                "score_reliable": bool(region.std() / region.mean() >= MINIMUM_CONTRAST_CV),
            }
        )

    baseline_sigma = 0.50
    clean_baseline = render_graphene(baseline_sigma)
    peak = float(clean_baseline.max())
    rng = np.random.default_rng(RANDOM_SEED)
    noise_results = []
    example_images = {
        "clean": clean_baseline,
        "sigma_1.5A": render_graphene(1.50),
    }
    for noise_fraction in NOISE_SWEEP_PEAK_FRACTION:
        scores = []
        for _ in range(N_NOISE_REPEATS):
            noise = rng.normal(
                loc=0.0,
                scale=noise_fraction * peak,
                size=clean_baseline.shape,
            )
            noisy_image = clean_baseline + noise
            scores.append(sixfold_subgroup_score(noisy_image))
        noise_results.append(
            {
                "noise_sd_fraction_of_peak": noise_fraction,
                "mean_rotation_score": float(np.mean(scores)),
                "std_rotation_score": float(np.std(scores, ddof=1)),
                "n_repeats": N_NOISE_REPEATS,
            }
        )
        if noise_fraction in (0.05, 0.20):
            example_images[f"noise_{noise_fraction:.2f}_peak"] = clean_baseline + rng.normal(
                0.0, noise_fraction * peak, size=clean_baseline.shape
            )

    result: dict[str, object] = {
        "material": "ideal monolayer graphene",
        "reference_space_group_number": space_group,
        "reference_layer_group_number": layer_group,
        "cell": {
            "a_angstrom": LATTICE_PARAMETER_ANGSTROM,
            "c_angstrom_vacuum": 20.0,
            "angles_deg": [90.0, 90.0, 60.0],
            "atoms": 2,
            "species": ["C"],
        },
        "image": {
            "shape_pixels": [IMAGE_SIZE, IMAGE_SIZE],
            "field_of_view_angstrom": [FIELD_OF_VIEW_ANGSTROM, FIELD_OF_VIEW_ANGSTROM],
            "pixel_angstrom": FIELD_OF_VIEW_ANGSTROM / IMAGE_SIZE,
            "atomic_weight": "Z^1.7; relative image units",
        },
        "metric": {
            "name": "120-degree rotation correlation",
            "interpretation": "image-derived 3-fold site-symmetry diagnostic, not SG prediction",
            "mask_radius_angstrom": 8.5,
        },
        "blur_sweep": {
            "varied_parameter": "Gaussian sigma in Å; held image noise at zero",
            "values": blur_results,
        },
        "noise_sweep": {
            "fixed_sigma_angstrom": baseline_sigma,
            "varied_parameter": "additive Gaussian noise SD as fraction of clean peak",
            "values": noise_results,
        },
        "seed": RANDOM_SEED,
        "limitations": [
            "Synthetic Gaussian column renderer; not an AtomVision reproduction or experimental image model.",
            "The paper reports a 0.5 Å characteristic Gaussian width but does not specify whether it is sigma.",
            "The 25 Å field is taken from the paper's stated minimum and is not verified as this dataset's per-image scale.",
            "The correlation tests one rotation about a known site origin; it does not classify all space-group operations.",
            "No clipping, detector calibration, local intensity variation, scan distortion, or image normalization is modeled.",
        ],
    }
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    _plot_curves(blur_results, noise_results, baseline_sigma)
    _plot_images(example_images)
    _write_report(result)
    return result


def _plot_curves(
    blur_results: list[dict[str, float]],
    noise_results: list[dict[str, float]],
    baseline_sigma: float,
) -> None:
    """Plot the blur and repeated-noise symmetry score sweeps."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    valid = [item for item in blur_results if item["score_reliable"]]
    score = [item["rotation_score_120deg"] for item in valid]
    axes[0].plot(
        [item["sigma_angstrom"] for item in valid],
        score,
        marker="o",
        color="#2c7fb8",
        linewidth=2,
    )
    axes[0].axvline(0.5, color="#666666", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Gaussian σ (Å)")
    axes[0].set_ylabel("120° rotation correlation")
    axes[0].set_title("Blur sweep (no added noise)")
    axes[0].set_ylim(-0.05, 1.02)
    axes[0].set_xlim(0.0, max(item["sigma_angstrom"] for item in blur_results) * 1.08)
    axes[0].grid(alpha=0.2)
    unavailable = [item for item in blur_results if not item["score_reliable"]]
    if unavailable:
        axes[0].annotate(
            "pattern contrast below 0.1%; score unavailable",
            xy=(unavailable[0]["sigma_angstrom"], 0.08),
            xytext=(0.55, 0.15),
            arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1},
            fontsize=8,
            color="#444444",
        )

    noise = [item["noise_sd_fraction_of_peak"] for item in noise_results]
    means = [item["mean_rotation_score"] for item in noise_results]
    deviations = [item["std_rotation_score"] for item in noise_results]
    axes[1].errorbar(
        noise,
        means,
        yerr=deviations,
        marker="o",
        color="#c44536",
        capsize=3,
        linewidth=2,
    )
    axes[1].set_xlabel("Gaussian noise SD / clean peak")
    axes[1].set_ylabel("120° rotation correlation")
    axes[1].set_title(f"Noise sweep (fixed σ = {baseline_sigma:g} Å)")
    axes[1].set_ylim(-0.05, 1.02)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Image-symmetry robustness for ideal graphene", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT / "robustness_curves.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT / "robustness_curves.svg", bbox_inches="tight")
    plt.close(fig)


def _plot_images(images: dict[str, np.ndarray]) -> None:
    """Save rendered image examples with common linear intensity scaling."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.3))
    vmax = max(float(np.percentile(image, 99.8)) for image in images.values())
    for axis, (label, image) in zip(axes, images.items(), strict=True):
        axis.imshow(image, cmap="gray", origin="upper", vmin=0, vmax=vmax)
        axis.set_title(label.replace("_", " "))
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Synthetic projected graphene columns (shared intensity scale)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT / "image_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_report(result: dict[str, object]) -> None:
    """Write experiment method, findings, and limits beside the figures."""
    blur = result["blur_sweep"]["values"]
    noise = result["noise_sweep"]["values"]
    lines = [
        "# Graphene image-symmetry robustness experiment",
        "",
        "## Purpose",
        "",
        (
            "Test whether a simple image-derived rotational-symmetry score is affected by "
            "Gaussian image blur and additive noise while the known crystal structure is fixed."
        ),
        "",
        "## Reference structure",
        "",
        (
            f"Ideal monolayer graphene, space group {result['reference_space_group_number']} "
        f"and layer group {result['reference_layer_group_number']} according to spglib. "
            "The two-carbon cell has a = b = 2.46 Å, γ = 60°, and c = 20 Å as a vacuum-containing "
        "supercell. Literature identifies monolayer graphene with P6/mmm (No. 191) "
        "([Phys. Rev. B 100, 125301](https://doi.org/10.1103/PhysRevB.100.125301))."
        ),
        "",
        "## Image model and score",
        "",
        (
            "A 256 × 256 image covers a 25 × 25 Å square. Carbon sites contribute relative "
            "weights Z^1.7; the projected lattice is sampled with bilinear subpixel deposition "
            "and convolved with a normalized isotropic Gaussian. Pixel scale is 25/256 Å per pixel. "
            "The score is Pearson correlation between the image and its 120° rotation within a "
            "central circular mask of radius 8.5 Å. This tests 3-fold rotational site symmetry, "
            "not the full 3D space-group label."
        ),
        "",
        "## Experiment design",
        "",
        (
            "Blur sweep: Gaussian σ = "
            + ", ".join(f"{item['sigma_angstrom']:g} Å" for item in blur)
            + "; no added noise."
        ),
        (
            "Noise sweep: additive zero-mean Gaussian noise with SD from 0 to 0.20 of the clean "
            f"peak, {result['noise_sweep']['values'][0]['n_repeats']} independent draws per level; "
            f"fixed Gaussian σ = {result['noise_sweep']['fixed_sigma_angstrom']:g} Å."
        ),
        (
            "Lattice parameters and coordinates remain fixed in every image condition. The expected "
            "coordinate-derived space/layer labels therefore remain SG 191 / LG 80."
        ),
        "",
        "## Results",
        "",
        "| Gaussian σ (Å) | contrast CV | 120° correlation, no added noise |",
        "|---:|---:|---:|",
    ]
    for item in blur:
        score_text = (
            f"{item['rotation_score_120deg']:.4f}"
            if item["score_reliable"]
            else "unavailable (contrast too low)"
        )
        lines.append(
            f"| {item['sigma_angstrom']:g} | {item['contrast_cv']:.5f} | {score_text} |"
        )
    lines.extend(
        [
            "",
            "| Noise SD / clean peak | Mean correlation | Standard deviation |",
            "|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {item['noise_sd_fraction_of_peak']:.3f} | {item['mean_rotation_score']:.4f} | "
        f"{item['std_rotation_score']:.4f} |"
        for item in noise
    )
    lines.extend(
        [
            "",
            "See `robustness_curves.png` and `image_examples.png`. Machine-readable values are in `results.json`.",
            "",
            "## Interpretation and limitations",
            "",
            (
                "An isotropic Gaussian convolution preserves exact continuous rotational symmetry; any "
                "score change with σ comes from finite pixel sampling, cropping, and interpolation. Added "
                "noise lowers the correlation by disrupting pixel-level agreement. This controlled "
                "experiment validates the score's behavior on an ideal analytic image only. It does not "
                "validate AtomVision, reproduce the dataset's true detector/noise model, or show that a "
                "space group can be inferred from a real image."
            ),
            (
                f"When the central-mask contrast coefficient of variation falls below "
                f"{MINIMUM_CONTRAST_CV:.3f}, the rotation score is marked unavailable because correlation "
                "of a nearly constant image is numerically unstable and scientifically uninformative."
            ),
            (
                "The paper's 0.5 Å Gaussian width is called a characteristic width, but its convention "
                "is unresolved; this experiment explicitly uses σ. The 25 Å field is likewise an "
                "assumption from the paper's stated minimum, not a dataset-wide calibration measurement."
            ),
            "",
            "## Reproduction",
            "",
            "Run `.venv/bin/python scripts/graphene_symmetry_robustness.py`.",
        ]
    )
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _configure_matplotlib() -> None:
    """Use the repository's ignored cache directory for matplotlib font state."""
    MPL_CONFIG.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG.resolve()))


if __name__ == "__main__":
    run_experiment()
