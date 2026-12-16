# Matched column line profiles and peak ratios

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`; split: `train`.
Training examples: 10. Official test accessed: no.

## What was compared

For each matched, isolated interior column, we sampled two perpendicular subpixel-centered line profiles from the target and the raw AtomVision render. The target scan directions were inverse-mapped through the fitted point-pattern pose before sampling the simulation, so rotation/reflection do not require rotating or cropping the simulated image. Profiles use a six-pixel half-width; columns within 16 pixels of a neighboring column or within six pixels of an image edge were excluded.

For shape comparisons, we subtract a local endpoint background, clip negative values, and divide each line profile by its integrated area. This removes overall brightness and makes the curves describe width and shape. We separately compare within-image ratios of line-profile area and peak height. A shared gain cancels in these ratios, but local background, blur, overlap and noise can still affect them. These are image-unit profile measures, not calibrated PICS cross sections.

## Results

- Usable line profiles: 164.
- Median unit-area profile correlation: 0.972.
- Median profile normalized RMSE: 0.265.
- Median RMS width: target 2.38 px; AtomVision 2.31 px.
- Within-image column pairs compared: 391.

| Ratio | Spearman correlation | Median absolute log₁₀ ratio error |
|---|---:|---:|
| Integrated line-profile area | 0.410 | 0.067 |
| Peak height | 0.328 | 0.071 |

### Ratios between columns with different element sets

| Ratio | Pair count | Spearman correlation | Median absolute log₁₀ ratio error |
|---|---:|---:|---:|
| Integrated line-profile area | 160 | 0.658 | 0.094 |
| Peak height | 160 | 0.566 | 0.101 |

For different-element-set pairs, the median log₁₀ ratio errors correspond to multiplicative differences of about 1.24× for line area and 1.26× for peak height. This describes typical ratio closeness; Spearman correlation separately measures whether the ratio ordering agrees.

![Matched line profiles](line_profiles.png)

![Within-image peak ratios](peak_ratios.png)

## Per-image profile coverage

| Training image | Matched interior columns | Isolated columns profiled | Directional profiles | Median shape correlation | Median shape NRMSE | Ratio pairs |
|---|---:|---:|---:|---:|---:|---:|
| `Te2Zr2-34bcb1b30929_1x1x1_001` | 5 | 5 | 10 | 0.948 | 0.346 | 10 |
| `Ir2I6-6dbe90bb6b5d_1x1x1_001` | 5 | 5 | 10 | 0.973 | 0.267 | 10 |
| `In2Se2-eb204c739879_1x1x1_001` | 7 | 7 | 14 | 0.956 | 0.321 | 21 |
| `B2F2O2Zr3-1ca00ae0eaaa_1x1x1_001` | 10 | 4 | 8 | 0.527 | 1.074 | 6 |
| `Cl2Ti2-bb25e7c39d2e_1x1x1_001` | 16 | 16 | 32 | 0.980 | 0.222 | 120 |
| `Co2H2S4-8a604096ad78_1x1x1_001` | 24 | 12 | 24 | 0.984 | 0.193 | 66 |
| `MoS2-b3b4685fb6e1_1x1x1_001` | 4 | 4 | 8 | 0.974 | 0.256 | 6 |
| `Mn2Se2-4e18fc666b1d_1x1x1_001` | 14 | 14 | 28 | 0.961 | 0.323 | 91 |
| `GeSe-211bcb7f05d6_1x1x1_001` | 11 | 11 | 22 | 0.972 | 0.239 | 55 |
| `STeTi-be00293bffd6_1x1x1_001` | 4 | 4 | 8 | 0.973 | 0.243 | 6 |

## Interpretation limits

Line profiles sample a one-dimensional cut through a projected column. They do not include all two-dimensional scattering around that column and should not be called PICS. The local endpoint background can be biased when a nearby peak falls within the profile window. The simulator scale is inherited from the PICS diagnostic and remains physically unresolved (about 0.050 Å/pixel, below the paper's stated 25 Å field-of-view minimum). Profiles were selected from matched training examples and are exploratory, not held-out validation.

The 160 pairwise comparisons between columns with different element sets had Spearman correlations of 0.658 for line-area ratios and 0.566 for peak-height ratios. This is more encouraging than the pooled all-pair correlations, but many pairs reuse the same columns and images, so these values are descriptive rather than independent statistical evidence.

Reproduce with `.venv/bin/python scripts/pics_line_profiles.py --sample-size 10`.
