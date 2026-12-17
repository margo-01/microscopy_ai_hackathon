# AtomVision training-image reproduction

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`
Examples: 3 from the start of the official training stream.
No official test records or model checkpoints were accessed or loaded.

## Method

Used AtomVision's convolution approximation on the answer-provided slab cell. For each candidate structure, searched the stated pixel scales and 10-degree in-plane rotations, also testing a reflection. Scale was searched to match the atomic spacing. Translation was estimated by phase correlation; image rotation and translation do not wrap content across the edges. Scores use only the shared valid overlap. A positive linear gain and constant background were fitted before scoring. The score is normalized RMSE: residual RMS divided by the target image's standard deviation within that overlap. Correlation is reported as a second descriptive metric.

The image-only comparison ranks each target's own training structure against the other structures in this small sample. This is a tiny candidate pool, not an evaluation of the full retrieval system.

## Results

| Target | Correct structure rank | Correct fit NRMSE | Correlation | Pixel scale (Å/pixel) | Field of view (Å) | Valid overlap |
|---|---:|---:|---:|---:|---:|---:|
| `MoSSe-de7ac5fc6945_1x1x1_001` | 1 / 3 | 0.223 | 0.975 | 0.050 | 12.75 | 0.77 |
| `CuBr2Ca2S2-a47d85d61400_1x1x1_001` | 1 / 3 | 0.824 | 0.567 | 0.055 | 14.03 | 0.76 |
| `NbCl2-89b4b6ddbab0_1x1x1_001` | 1 / 3 | 0.260 | 0.966 | 0.050 | 12.75 | 0.97 |

![Training image and best aligned AtomVision render](comparisons.png)

## Relative PICS-inspired column comparison

For each candidate's best pixel-fit pose and scale, projected atomic sites were grouped into columns. The image was integrated over periodic Voronoi regions around those sites, then compared with the structure's summed Z^1.7 column weights using one shared gain and an area-scaled background. Candidate scale and pose were chosen by the pixel fit first, so this is a conditional intensity diagnostic rather than an independent PICS-only search.

| Target | Correct structure PICS rank | PICS NRMSE | PICS correlation | Projected columns |
|---|---:|---:|---:|---:|
| `MoSSe-de7ac5fc6945_1x1x1_001` | 1 / 3 | 0.257 | 0.047 | 46 |
| `CuBr2Ca2S2-a47d85d61400_1x1x1_001` | 2 / 3 | 0.876 | 0.430 | 58 |
| `NbCl2-89b4b6ddbab0_1x1x1_001` | 2 / 3 | 0.662 | 0.770 | 46 |

![Relative integrated column signal compared with projected Z^1.7 weights](pics_column_weights.png)

## Limitations

This is a three-record, ordered-prefix sample. The best scale and pose were selected using each target image, so scores are optimistic fit diagnostics rather than held-out generalization metrics. The candidate pool contains only these same structures. AtomVision uses a simplified projected convolution model, not multislice electron scattering; it adds no dataset-specific blur/noise here. At the time of this experiment, the scale grid, coordinate setting, crop, image normalization and simulator-generation settings had not been confirmed. The project user has since supplied the generator settings (`power_factor=1.7`, `output_size=256×256`, `px_scale=0.05 Å/pixel`, `cell_size=50 Å`); the scale is now fixed accordingly in reconstruction. The older fitted-scale scores remain optimistic exploratory results, not a calibrated benchmark. The relative column integral is PICS-inspired, not an absolute probe integrated cross section: detector/current calibration and known physical pixel area are unavailable. The published 25 Å minimum differs from the supplied settings and is not imposed on reproduction. A weak or strong score does not by itself identify which remaining augmentation or crop assumption is responsible.

Full candidate rankings, fitted parameters and timings are in `results.json`.
