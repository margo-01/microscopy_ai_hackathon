# Graphene image-symmetry robustness experiment

## Purpose

Test whether a simple image-derived rotational-symmetry score is affected by Gaussian image blur and additive noise while the known crystal structure is fixed.

## Reference structure

Ideal monolayer graphene, space group 191 and layer group 80 according to spglib. The two-carbon cell has a = b = 2.46 Å, γ = 60°, and c = 20 Å as a vacuum-containing supercell. Literature identifies monolayer graphene with P6/mmm (No. 191) ([Phys. Rev. B 100, 125301](https://doi.org/10.1103/PhysRevB.100.125301)).

## Image model and score

A 256 × 256 image covers a 25 × 25 Å square. Carbon sites contribute relative weights Z^1.7; the projected lattice is sampled with bilinear subpixel deposition and convolved with a normalized isotropic Gaussian. Pixel scale is 25/256 Å per pixel. The score is Pearson correlation between the image and its 120° rotation within a central circular mask of radius 8.5 Å. This tests 3-fold rotational site symmetry, not the full 3D space-group label.

## Experiment design

Blur sweep: Gaussian σ = 0.1 Å, 0.25 Å, 0.5 Å, 0.75 Å, 1 Å, 1.5 Å; no added noise.
Noise sweep: additive zero-mean Gaussian noise with SD from 0 to 0.20 of the clean peak, 30 independent draws per level; fixed Gaussian σ = 0.5 Å.
Lattice parameters and coordinates remain fixed in every image condition. The expected coordinate-derived space/layer labels therefore remain SG 191 / LG 80.

## Results

| Gaussian σ (Å) | contrast CV | 120° correlation, no added noise |
|---:|---:|---:|
| 0.1 | 4.22326 | 0.9976 |
| 0.25 | 1.51792 | 0.9999 |
| 0.5 | 0.42172 | 1.0000 |
| 0.75 | 0.10553 | 1.0000 |
| 1 | 0.01571 | 0.9998 |
| 1.5 | 0.00048 | unavailable (contrast too low) |

| Noise SD / clean peak | Mean correlation | Standard deviation |
|---:|---:|---:|
| 0.000 | 1.0000 | 0.0000 |
| 0.010 | 0.9984 | 0.0000 |
| 0.025 | 0.9904 | 0.0001 |
| 0.050 | 0.9628 | 0.0004 |
| 0.100 | 0.8663 | 0.0015 |
| 0.200 | 0.6194 | 0.0050 |

See `robustness_curves.png` and `image_examples.png`. Machine-readable values are in `results.json`.

## Interpretation and limitations

An isotropic Gaussian convolution preserves exact continuous rotational symmetry; any score change with σ comes from finite pixel sampling, cropping, and interpolation. Added noise lowers the correlation by disrupting pixel-level agreement. This controlled experiment validates the score's behavior on an ideal analytic image only. It does not validate AtomVision, reproduce the dataset's true detector/noise model, or show that a space group can be inferred from a real image.
When the central-mask contrast coefficient of variation falls below 0.001, the rotation score is marked unavailable because correlation of a nearly constant image is numerically unstable and scientifically uninformative.
The paper's 0.5 Å Gaussian width is called a characteristic width, but its convention is unresolved; this experiment explicitly uses σ. The 25 Å field is likewise an assumption from the paper's stated minimum, not a dataset-wide calibration measurement.

## Reproduction

Run `.venv/bin/python scripts/graphene_symmetry_robustness.py`.
