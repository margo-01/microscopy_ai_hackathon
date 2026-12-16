# Peak-based relative column-intensity comparison

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`
Training examples and candidate structures: 10
No official test examples were accessed.

## Method

This experiment does not compare raw pixels or render AtomVision images. It finds bright peaks directly in each grayscale training image, estimates their subpixel centers, and sums background-subtracted signal in the Voronoi region around each interior peak. For each candidate training structure, atoms sharing a projected x-y position are grouped and assigned the simplified model weight `sum(Z^1.7)`. Observed and predicted column weights are median-normalized; a Wasserstein distance between their log distributions ranks candidates. This is a species/composition screen, not a unique per-column elemental assignment.

Peak detection uses three thresholds to expose sensitivity to missed or spurious peaks. In this distribution-only screen, image peak locations are independent of candidate structures. The separate geometry-conditioned check below uses projected candidate positions to assign image peaks.

## Results by target

| Training image | Integrated peaks at thresholds 0.25/0.35/0.45 | True candidate ranks | Rank stable? |
|---|---:|---:|---:|
| `Te2Zr2-34bcb1b30929_1x1x1_001` | 5 / 5 / 5 | 5 / 5 / 5 of 10 | yes |
| `Ir2I6-6dbe90bb6b5d_1x1x1_001` | 5 / 5 / 5 | 1 / 1 / 1 of 10 | yes |
| `In2Se2-eb204c739879_1x1x1_001` | 8 / 8 / 8 | 1 / 1 / 1 of 10 | yes |
| `B2F2O2Zr3-1ca00ae0eaaa_1x1x1_001` | 10 / 10 / 10 | 9 / 9 / 9 of 10 | yes |
| `Cl2Ti2-bb25e7c39d2e_1x1x1_001` | 16 / 16 / 16 | 2 / 2 / 2 of 10 | yes |
| `Co2H2S4-8a604096ad78_1x1x1_001` | 24 / 24 / 24 | 10 / 10 / 10 of 10 | yes |
| `MoS2-b3b4685fb6e1_1x1x1_001` | 4 / 4 / 4 | 7 / 7 / 7 of 10 | yes |
| `Mn2Se2-4e18fc666b1d_1x1x1_001` | 19 / 19 / 19 | 6 / 6 / 6 of 10 | yes |
| `GeSe-211bcb7f05d6_1x1x1_001` | 13 / 13 / 13 | 2 / 2 / 2 of 10 | yes |
| `STeTi-be00293bffd6_1x1x1_001` | 4 / 4 / 4 | 8 / 8 / 8 of 10 | yes |

## Target and AtomVision images

The figure shows each target training image, the raw AtomVision render, and the target with detected peaks and PICS-selected candidate column positions overlaid. Red rings mark all detected peaks, green dots matched candidate columns, magenta crosses unmatched detected peaks, and orange plus signs unmatched candidate columns. Border peaks are shown but excluded from PICS integration because their Voronoi regions are truncated. The overlay uses point geometry and relative column signals, not pixel registration.

![Training targets, AtomVision renders and PICS-selected column overlays](comparisons.png)

Recreate the figure with `.venv/bin/python scripts/visualize_pics_comparisons.py --sample-size 3`.

For the first three examples, these counts are: 21 detected, 5 integrated, 16 edge cells discarded; 15 detected, 5 integrated, 10 edge cells discarded; 18 detected, 8 integrated, 10 edge cells discarded. Detected peaks at the image border remain visible in the figure, but their truncated Voronoi regions are excluded from intensity integration. Counts were stable over all tested thresholds from 0.10 to 0.45; the previously hidden markers were edge peaks excluded from integration.

## Geometry-refined, species-conditioned PICS check

As a separate check, AtomVision's projected atomic positions were fit to the image-derived peak coordinates using binary point maps, rotation/reflection, scale search and translation. This registration used column locations, not raw image brightness. Matched projected sites were then snapped to the detected subpixel peaks. First, we score the origin from geometry alone. Then we search translations that preserve the same geometric F1 and use PICS values to select the best chemical origin. This second score is deliberately optimistic: the same intensities choose and score that origin. No CIF or atomic structure was modified; only matched positions used for the column measurement were shifted.

| Training image | Matched columns | Geometry F1 | Peak recall | Median adjustment (px) | Geometry-only r | PICS-selected r | Selected NRMSE | Scale (Å/px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Te2Zr2-34bcb1b30929_1x1x1_001` | 5 | 0.59 | 1.00 | 0.78 | 1.00 | 1.00 | 0.05 | 0.050 |
| `Ir2I6-6dbe90bb6b5d_1x1x1_001` | 5 | 0.71 | 1.00 | 0.24 | 0.93 | 0.93 | 0.12 | 0.050 |
| `In2Se2-eb204c739879_1x1x1_001` | 7 | 0.78 | 0.88 | 0.64 | 1.00 | 1.00 | 0.05 | 0.050 |
| `B2F2O2Zr3-1ca00ae0eaaa_1x1x1_001` | 10 | 0.33 | 1.00 | 0.66 | -0.02 | 0.72 | 0.75 | 0.050 |
| `Cl2Ti2-bb25e7c39d2e_1x1x1_001` | 16 | 0.57 | 1.00 | 0.50 | -1.00 | 1.00 | 0.07 | 0.050 |
| `Co2H2S4-8a604096ad78_1x1x1_001` | 24 | 0.57 | 1.00 | 0.54 | -0.99 | 0.99 | 0.14 | 0.050 |
| `MoS2-b3b4685fb6e1_1x1x1_001` | 4 | 0.32 | 1.00 | 0.37 | 0.00 | 0.00 | 0.10 | 0.050 |
| `Mn2Se2-4e18fc666b1d_1x1x1_001` | 9 | 0.49 | 0.47 | 0.73 | 1.00 | 1.00 | 0.10 | 0.050 |
| `GeSe-211bcb7f05d6_1x1x1_001` | 11 | 0.76 | 0.85 | 0.74 | 0.97 | 0.97 | 0.23 | 0.050 |
| `STeTi-be00293bffd6_1x1x1_001` | 4 | 0.44 | 1.00 | 0.44 | 0.00 | 0.00 | 0.11 | 0.050 |

![Observed and true-structure relative column-weight distributions](weight_distributions.png)

![Geometry-matched integrated signals by projected column species](matched_species_weights.png)

## Matched line-profile follow-up

A ten-image follow-up measured two orthogonal line profiles through isolated matched columns. Median normalized shape correlation was 0.972; median RMS widths were 2.38 px for targets and 2.31 px for AtomVision. Across all within-image column pairs, line-area and peak-height ratio correlations were 0.41 and 0.33. Restricting to the 160 pairs between columns with different element sets raised them to 0.66 and 0.57, respectively. This is a promising signal, but pairs reuse the same columns and are not independent; the result remains exploratory. Full methods and plots are in `reports/pics_line_profiles/`.

![Matched target and AtomVision line profiles](../pics_line_profiles/line_profiles.png)

![Within-image line-profile area and peak-height ratios](../pics_line_profiles/peak_ratios.png)

## Interpretation and limits

A lower distribution distance means the image's relative integrated column signals resemble the candidate's predicted projected-weight distribution. Stable top ranks across thresholds are more credible than ranks that change when the peak threshold changes. Low-contrast images can yield many false maxima; edge columns are discarded because their integrals are truncated.

The images are 8-bit encodings, so these are relative signal integrals, not absolute Nellist PICS cross sections. `Z^1.7` is a simplified generator/model assumption. The first distribution-only ranking ignores spatial arrangement; the second check uses structure geometry to map known training species to image peaks. The latter is a supervised diagnostic, not image-only chemical recovery. Species identity remains ambiguous for mixed projected columns, and low geometry match rates or weak PICS correlations indicate that the comparison is not reliable.

On this ten-image training diagnostic, the distribution-only ranking put the correct structure first for 2/10 images. Geometry-only species assignments had median per-image correlation 0.46; after intensity-selected translation, median correlation was 0.98. That increase is not independent evidence: choosing among many translations by the same intensities can overfit. The selected result shows that PICS may resolve chemical-origin ambiguity, but it does not yet establish candidate retrieval accuracy.

Full scores, compositions and detection counts are in `results.json`.
