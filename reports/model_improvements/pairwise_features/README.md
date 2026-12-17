# Pairwise projected-column feature experiment

Dataset revision: 0db756fb10712364f3f870e17dea2ae18442ee37; official test accessed: no.
Training only: pinned official train split; no IDs or answer text are model inputs.

The added geometry feature is a normalized histogram of pairwise distances between detected image peaks, limited to distances at most half the image's long dimension. Distances are unchanged by in-plane translation or rotation. This describes projected column spacing; it does not encode physical angstrom units because pixel scale is unresolved.
Four-fold material-grouped CV selects models. Reduced-composition-grouped CV measures transfer to held-out reduced formulas. The existing validation fold has already been used in prior feature experiments.
Histogram Gradient Boosting uses class-balanced per-example weights. It builds trees sequentially to reduce errors left by earlier trees; no new package or pretrained model is used.
Feature sizes: {"angular_plus_pairwise": 68}.

## Space Group

### angular_plus_pairwise

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Top-10 | Mean true rank | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.297 | 0.300 | 0.571 | 0.807 | 0.893 | 0.964 | 2.73 | 1.762 | 0.609 | 0.149 |
| extra_trees | 0.307 | 0.296 | 0.542 | 0.788 | 0.876 | 0.949 | 2.95 | 1.880 | 0.636 | 0.146 |
| hist_gradient_boosting | 0.303 | 0.310 | 0.571 | 0.821 | 0.897 | 0.958 | 2.66 | 1.676 | 0.616 | 0.167 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Top-10 | Mean true rank | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.307 | 0.311 | 0.581 | 0.823 | 0.902 | 0.961 | 2.64 | 1.682 | 0.603 | 0.157 |
| extra_trees | 0.307 | 0.298 | 0.553 | 0.803 | 0.889 | 0.955 | 2.86 | 1.818 | 0.629 | 0.157 |
| hist_gradient_boosting | 0.302 | 0.312 | 0.570 | 0.828 | 0.893 | 0.962 | 2.62 | 1.660 | 0.622 | 0.176 |

Selected on material-grouped CV top-10 recall, then mean true-class rank: angular_plus_pairwise + random_forest_baseline.
Previously used validation: balanced accuracy 0.322, macro F1 0.321, top-k {"1": 0.5990491283676703, "10": 0.9635499207606973, "3": 0.8351822503961965, "5": 0.9064976228209192}.
Leading feature importances: [{"feature": "global_angular_harmonic_m8", "importance": 0.04509751792016652}, {"feature": "global_angular_harmonic_m6", "importance": 0.04093086698566103}, {"feature": "global_angular_harmonic_m4", "importance": 0.03646191965244703}, {"feature": "global_angular_harmonic_m2", "importance": 0.03433925644157556}, {"feature": "log_relative_pics_q05", "importance": 0.025972351992144215}, {"feature": "histogram_bin_14", "importance": 0.022829246977061006}, {"feature": "histogram_bin_15", "importance": 0.022282417487861295}, {"feature": "radial_spectral_energy_06", "importance": 0.020818513928399687}].

## Element Count

### angular_plus_pairwise

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Top-10 | Mean true rank | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.397 | 0.409 | 0.778 | 0.998 | 1.000 | 1.000 | 1.26 | 0.564 | 0.325 | 0.070 |
| extra_trees | 0.420 | 0.429 | 0.767 | 0.998 | 1.000 | 1.000 | 1.27 | 0.580 | 0.336 | 0.074 |
| hist_gradient_boosting | 0.467 | 0.490 | 0.770 | 0.999 | 1.000 | 1.000 | 1.26 | 0.595 | 0.331 | 0.076 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Top-10 | Mean true rank | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.390 | 0.400 | 0.775 | 0.998 | 1.000 | 1.000 | 1.26 | 0.594 | 0.327 | 0.065 |
| extra_trees | 0.413 | 0.425 | 0.768 | 0.999 | 1.000 | 1.000 | 1.27 | 0.611 | 0.338 | 0.074 |
| hist_gradient_boosting | 0.419 | 0.428 | 0.763 | 0.998 | 1.000 | 1.000 | 1.27 | 0.634 | 0.349 | 0.088 |

Selected on material-grouped CV top-10 recall, then mean true-class rank: angular_plus_pairwise + random_forest_baseline.
Previously used validation: balanced accuracy 0.437, macro F1 0.462, top-k {"1": 0.7987321711568938, "10": 1.0, "3": 0.9968304278922345, "5": 1.0}.
Leading feature importances: [{"feature": "radial_spectral_energy_08", "importance": 0.03653873111500508}, {"feature": "global_angular_harmonic_m2", "importance": 0.0338060928947524}, {"feature": "radial_spectral_energy_00", "importance": 0.033275483708834465}, {"feature": "radial_spectral_energy_06", "importance": 0.03299781273589244}, {"feature": "histogram_bin_14", "importance": 0.03224749009040029}, {"feature": "radial_spectral_energy_01", "importance": 0.029678619602195436}, {"feature": "radial_spectral_energy_07", "importance": 0.029542418694890504}, {"feature": "global_angular_harmonic_m8", "importance": 0.028580670259755765}].

## Interpretation

The comparison changes the feature representation and model family while holding the grouped folds fixed. A gain is more convincing when it appears under both material and reduced-composition grouping. Counts and peak positions come from the images; chemical formula is used only to group validation records.
Macro F1 and balanced accuracy weigh minority classes more heavily than ordinary accuracy. Log loss, Brier score and ECE describe probability quality; lower is better. Space-group ECE is still around 0.15–0.18, so confidence scores should not be treated as calibrated probabilities.
Runtime: 154.2 s. Reproduce with .venv/bin/python scripts/evaluate_pairwise_features.py.
