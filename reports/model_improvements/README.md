# Initial grouped model comparison

This report records the first four-model comparison using 64 image-only features. The newer, selected comparison is [pairwise projected-column features and Histogram Gradient Boosting](pairwise_features/README.md), with the angular-feature ablation in [angular_features/README.md]. Those later experiments are the current M2 model status.

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`; official test accessed: no.
Training fold: 2524 records; existing validation: 631 records.
Features: 64 fixed image-only measurements: intensity, spectral, geometry, pics.

The four-way cross-validation selects a model by pooled out-of-fold macro F1 under the existing material/structure groups. The reduced-formula grouping is a harder chemistry-transfer stress test and is not used to select the model.
The earlier validation fold has already informed the first feature ablation; treat the grouped cross-validation as the primary comparison here.

## Space Group

### Material Grouped (2524 records, 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.248 | 0.247 | 0.525 | 0.756 | 0.836 | 2.097 | 0.684 | 0.184 |
| random_forest_leaf1 | 0.228 | 0.234 | 0.542 | 0.756 | 0.836 | 2.256 | 0.657 | 0.152 |
| random_forest_unweighted | 0.217 | 0.226 | 0.541 | 0.771 | 0.846 | 1.968 | 0.646 | 0.129 |
| extra_trees | 0.241 | 0.237 | 0.498 | 0.732 | 0.814 | 2.266 | 0.707 | 0.170 |

### Reduced Composition Grouped (2524 records, 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.234 | 0.233 | 0.508 | 0.748 | 0.838 | 2.128 | 0.686 | 0.168 |
| random_forest_leaf1 | 0.214 | 0.220 | 0.528 | 0.749 | 0.833 | 2.196 | 0.661 | 0.136 |
| random_forest_unweighted | 0.206 | 0.210 | 0.533 | 0.757 | 0.845 | 2.017 | 0.650 | 0.123 |
| extra_trees | 0.237 | 0.231 | 0.485 | 0.732 | 0.819 | 2.200 | 0.708 | 0.156 |

Selected from material-grouped CV by macro F1: `random_forest_baseline`.
On the previously used validation fold: balanced accuracy `0.261`, macro F1 `0.269`, top-k `{"1": 0.5324881141045958, "3": 0.7765451664025357, "5": 0.8605388272583201}`.
Training classes: 33; top feature importances: `[{"feature": "log_relative_pics_q05", "importance": 0.03134067071294944}, {"feature": "nearest_neighbor_fraction_q95", "importance": 0.02752557084152079}, {"feature": "histogram_bin_15", "importance": 0.023736509315774004}, {"feature": "nearest_neighbor_fraction_q05", "importance": 0.023309561282250483}, {"feature": "nearest_neighbor_fraction_q50", "importance": 0.023276251817977014}, {"feature": "nearest_neighbor_fraction_q25", "importance": 0.02322820713679701}, {"feature": "radial_spectral_energy_01", "importance": 0.02316697611698195}, {"feature": "histogram_bin_14", "importance": 0.02308040585585523}]`.

## Element Count

### Material Grouped (2524 records, 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.379 | 0.391 | 0.747 | 0.999 | 1.000 | 0.639 | 0.356 | 0.060 |
| random_forest_leaf1 | 0.376 | 0.390 | 0.756 | 0.998 | 1.000 | 0.683 | 0.350 | 0.043 |
| random_forest_unweighted | 0.366 | 0.372 | 0.753 | 0.998 | 1.000 | 0.603 | 0.350 | 0.048 |
| extra_trees | 0.396 | 0.407 | 0.744 | 0.998 | 1.000 | 0.634 | 0.364 | 0.072 |

### Reduced Composition Grouped (2524 records, 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.383 | 0.397 | 0.748 | 0.999 | 1.000 | 0.631 | 0.359 | 0.061 |
| random_forest_leaf1 | 0.374 | 0.388 | 0.755 | 0.998 | 1.000 | 0.668 | 0.352 | 0.043 |
| random_forest_unweighted | 0.364 | 0.370 | 0.752 | 0.999 | 1.000 | 0.624 | 0.353 | 0.043 |
| extra_trees | 0.402 | 0.415 | 0.746 | 1.000 | 1.000 | 0.636 | 0.366 | 0.071 |

Selected from material-grouped CV by macro F1: `extra_trees`.
On the previously used validation fold: balanced accuracy `0.442`, macro F1 `0.467`, top-k `{"1": 0.7812995245641838, "3": 0.9984152139461173, "5": 1.0}`.
Training classes: 4; top feature importances: `[{"feature": "histogram_bin_14", "importance": 0.03327125821035639}, {"feature": "histogram_bin_15", "importance": 0.03187091517159596}, {"feature": "radial_spectral_energy_00", "importance": 0.02938543413193656}, {"feature": "histogram_bin_13", "importance": 0.02476959558912662}, {"feature": "intensity_standard_deviation", "importance": 0.024672432744527434}, {"feature": "radial_spectral_energy_01", "importance": 0.02445688582414988}, {"feature": "intensity_percentile_95", "importance": 0.021916545699002414}, {"feature": "histogram_bin_12", "importance": 0.021170003386977197}]`.

## Interpretation

Top-k asks whether the true label appears in the k highest-probability classes. Macro F1 weighs each observed class equally. Multiclass log loss and Brier score penalize overconfident wrong probabilities; lower is better. ECE summarizes the gap between confidence and accuracy in ten confidence bins; lower is better, though bins can be noisy for small samples.
Composition-grouped performance estimates transfer to reduced formulas absent from the training fold. This is intentionally harder than ordinary random or material-grouped validation and may be low when the same chemical system is informative about structure.
Composition is used only to form splits; no formula or ID is an inference feature. Space-group labels remain tolerance-sensitive, and a 2D projection cannot uniquely reveal all 3D symmetry.
Runtime: 82.7 s. Reproduce with `.venv/bin/python scripts/evaluate_model_improvements.py`.
