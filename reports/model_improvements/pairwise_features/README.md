# Pairwise projected-column feature experiment

Dataset revision: 0db756fb10712364f3f870e17dea2ae18442ee37; official test accessed: no.
Training only: pinned official train split; no IDs or answer text are model inputs.

The added geometry feature is a normalized histogram of pairwise distances between detected image peaks, limited to distances at most half the image's long dimension. Distances are unchanged by in-plane translation or rotation. This describes projected column spacing; it does not encode physical angstrom units because pixel scale is unresolved.
Four-fold material-grouped CV selects models. Reduced-composition-grouped CV measures transfer to held-out reduced formulas. The existing validation fold has already been used in prior feature experiments.
Histogram Gradient Boosting uses class-balanced per-example weights. It builds trees sequentially to reduce errors left by earlier trees; no new package or pretrained model is used.
Feature sizes: {"angular_68": 68, "angular_plus_pairwise": 80}.

## Space Group

### angular_68

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.310 | 0.314 | 0.592 | 0.823 | 0.895 | 1.727 | 0.603 | 0.168 |
| extra_trees | 0.288 | 0.288 | 0.563 | 0.798 | 0.877 | 1.813 | 0.631 | 0.173 |
| hist_gradient_boosting | 0.296 | 0.306 | 0.576 | 0.820 | 0.890 | 1.666 | 0.614 | 0.160 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.297 | 0.299 | 0.574 | 0.817 | 0.896 | 1.725 | 0.604 | 0.152 |
| extra_trees | 0.293 | 0.289 | 0.550 | 0.792 | 0.874 | 1.868 | 0.635 | 0.160 |
| hist_gradient_boosting | 0.284 | 0.292 | 0.572 | 0.820 | 0.892 | 1.640 | 0.614 | 0.166 |

### angular_plus_pairwise

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.321 | 0.326 | 0.598 | 0.826 | 0.901 | 1.719 | 0.601 | 0.179 |
| extra_trees | 0.308 | 0.301 | 0.563 | 0.803 | 0.880 | 1.799 | 0.631 | 0.173 |
| hist_gradient_boosting | 0.307 | 0.319 | 0.594 | 0.824 | 0.897 | 1.645 | 0.603 | 0.150 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.309 | 0.314 | 0.579 | 0.817 | 0.898 | 1.721 | 0.605 | 0.159 |
| extra_trees | 0.304 | 0.299 | 0.553 | 0.793 | 0.881 | 1.827 | 0.633 | 0.162 |
| hist_gradient_boosting | 0.297 | 0.306 | 0.577 | 0.830 | 0.899 | 1.636 | 0.612 | 0.168 |

Selected on material-grouped CV: angular_plus_pairwise + random_forest_baseline.
Previously used validation: balanced accuracy 0.310, macro F1 0.306, top-k {"1": 0.589540412044374, "3": 0.8272583201267829, "5": 0.9080824088748018}.
Leading feature importances: [{"feature": "global_angular_harmonic_m8", "importance": 0.041597765449706}, {"feature": "global_angular_harmonic_m6", "importance": 0.0391768194773304}, {"feature": "global_angular_harmonic_m4", "importance": 0.03145821139375086}, {"feature": "global_angular_harmonic_m2", "importance": 0.030113819466170925}, {"feature": "log_relative_pics_q05", "importance": 0.02415775250707108}, {"feature": "histogram_bin_14", "importance": 0.021259531510673516}, {"feature": "histogram_bin_15", "importance": 0.021239267287770064}, {"feature": "nearest_neighbor_fraction_q95", "importance": 0.019482801638727693}].

## Element Count

### angular_68

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.396 | 0.409 | 0.778 | 0.998 | 1.000 | 0.570 | 0.327 | 0.071 |
| extra_trees | 0.412 | 0.424 | 0.761 | 0.998 | 1.000 | 0.602 | 0.338 | 0.072 |
| hist_gradient_boosting | 0.443 | 0.463 | 0.776 | 0.998 | 1.000 | 0.598 | 0.332 | 0.071 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.393 | 0.409 | 0.772 | 0.998 | 1.000 | 0.625 | 0.330 | 0.065 |
| extra_trees | 0.414 | 0.428 | 0.771 | 0.999 | 1.000 | 0.619 | 0.337 | 0.081 |
| hist_gradient_boosting | 0.434 | 0.452 | 0.769 | 0.997 | 1.000 | 0.625 | 0.343 | 0.078 |

### angular_plus_pairwise

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.401 | 0.416 | 0.777 | 0.999 | 1.000 | 0.576 | 0.327 | 0.069 |
| extra_trees | 0.428 | 0.437 | 0.766 | 0.998 | 1.000 | 0.590 | 0.336 | 0.075 |
| hist_gradient_boosting | 0.438 | 0.453 | 0.768 | 0.999 | 1.000 | 0.592 | 0.331 | 0.079 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.399 | 0.414 | 0.775 | 0.999 | 1.000 | 0.580 | 0.330 | 0.067 |
| extra_trees | 0.418 | 0.432 | 0.768 | 0.999 | 1.000 | 0.601 | 0.338 | 0.077 |
| hist_gradient_boosting | 0.427 | 0.439 | 0.761 | 0.998 | 1.000 | 0.626 | 0.346 | 0.089 |

Selected on material-grouped CV: angular_68 + hist_gradient_boosting.
Previously used validation: balanced accuracy 0.464, macro F1 0.478, top-k {"1": 0.7923930269413629, "3": 0.9968304278922345, "5": 1.0}.
The selected gradient-boosting estimator has no built-in feature-importance scores; none are reported.

## Interpretation

The comparison changes the feature representation and model family while holding the grouped folds fixed. A gain is more convincing when it appears under both material and reduced-composition grouping. Counts and peak positions come from the images; chemical formula is used only to group validation records.
Macro F1 and balanced accuracy weigh minority classes more heavily than ordinary accuracy. Log loss, Brier score and ECE describe probability quality; lower is better. Space-group ECE is still around 0.15–0.18, so confidence scores should not be treated as calibrated probabilities.
Runtime: 329.2 s. Reproduce with .venv/bin/python scripts/evaluate_pairwise_features.py.
