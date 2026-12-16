# Angular Fourier feature experiment

Dataset revision: 0db756fb10712364f3f870e17dea2ae18442ee37; official test accessed: no.
Training/validation records: 2524/631.

The baseline radial FFT descriptor discards direction. The added descriptor measures four global angular harmonics of Fourier power (orders 2, 4, 6 and 8). Taking harmonic magnitudes removes arbitrary image rotation; using even orders also removes reflection orientation. These are fixed image-only descriptors.
Four-fold grouped cross-validation compares feature sets and CPU tree models. Material-grouped CV selects the model; reduced-composition-grouped CV tests transfer to formulas absent from each training fold.

## Space Group

### baseline_64

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.248 | 0.247 | 0.525 | 0.756 | 0.836 | 2.097 | 0.684 | 0.184 |
| random_forest_leaf1 | 0.228 | 0.234 | 0.542 | 0.756 | 0.836 | 2.256 | 0.657 | 0.152 |
| random_forest_unweighted | 0.217 | 0.226 | 0.541 | 0.771 | 0.846 | 1.968 | 0.646 | 0.129 |
| extra_trees | 0.241 | 0.237 | 0.498 | 0.732 | 0.814 | 2.266 | 0.707 | 0.170 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.234 | 0.233 | 0.508 | 0.748 | 0.838 | 2.128 | 0.686 | 0.168 |
| random_forest_leaf1 | 0.214 | 0.220 | 0.528 | 0.749 | 0.833 | 2.196 | 0.661 | 0.136 |
| random_forest_unweighted | 0.206 | 0.210 | 0.533 | 0.757 | 0.845 | 2.017 | 0.650 | 0.123 |
| extra_trees | 0.237 | 0.231 | 0.485 | 0.732 | 0.819 | 2.200 | 0.708 | 0.156 |

### angular_augmented

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.310 | 0.314 | 0.592 | 0.823 | 0.895 | 1.727 | 0.603 | 0.168 |
| random_forest_leaf1 | 0.265 | 0.278 | 0.594 | 0.822 | 0.895 | 1.785 | 0.581 | 0.121 |
| random_forest_unweighted | 0.250 | 0.257 | 0.594 | 0.828 | 0.900 | 1.611 | 0.575 | 0.111 |
| extra_trees | 0.288 | 0.288 | 0.563 | 0.798 | 0.877 | 1.813 | 0.631 | 0.173 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.297 | 0.299 | 0.574 | 0.817 | 0.896 | 1.725 | 0.604 | 0.152 |
| random_forest_leaf1 | 0.260 | 0.268 | 0.582 | 0.815 | 0.896 | 1.907 | 0.585 | 0.110 |
| random_forest_unweighted | 0.247 | 0.254 | 0.590 | 0.824 | 0.899 | 1.587 | 0.577 | 0.108 |
| extra_trees | 0.293 | 0.289 | 0.550 | 0.792 | 0.874 | 1.868 | 0.635 | 0.160 |

Selected by material-grouped CV: angular_augmented + random_forest_baseline.
Previously used validation: balanced accuracy 0.343, macro F1 0.344, top-k {"1": 0.595879556259905, "3": 0.8272583201267829, "5": 0.9064976228209192}.
Leading feature importances: [{"feature": "global_angular_harmonic_m8", "importance": 0.0455952475894782}, {"feature": "global_angular_harmonic_m6", "importance": 0.04248714962381348}, {"feature": "global_angular_harmonic_m2", "importance": 0.03562943509320778}, {"feature": "global_angular_harmonic_m4", "importance": 0.034494548321123135}, {"feature": "log_relative_pics_q05", "importance": 0.028676487380650508}, {"feature": "histogram_bin_15", "importance": 0.024094922040719717}, {"feature": "nearest_neighbor_fraction_q95", "importance": 0.021869619042456132}, {"feature": "histogram_bin_14", "importance": 0.020386472708761212}].

## Element Count

### baseline_64

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.379 | 0.391 | 0.747 | 0.999 | 1.000 | 0.639 | 0.356 | 0.060 |
| random_forest_leaf1 | 0.376 | 0.390 | 0.756 | 0.998 | 1.000 | 0.683 | 0.350 | 0.043 |
| random_forest_unweighted | 0.366 | 0.372 | 0.753 | 0.998 | 1.000 | 0.603 | 0.350 | 0.048 |
| extra_trees | 0.396 | 0.407 | 0.744 | 0.998 | 1.000 | 0.634 | 0.364 | 0.072 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.383 | 0.397 | 0.748 | 0.999 | 1.000 | 0.631 | 0.359 | 0.061 |
| random_forest_leaf1 | 0.374 | 0.388 | 0.755 | 0.998 | 1.000 | 0.668 | 0.352 | 0.043 |
| random_forest_unweighted | 0.364 | 0.370 | 0.752 | 0.999 | 1.000 | 0.624 | 0.353 | 0.043 |
| extra_trees | 0.402 | 0.415 | 0.746 | 1.000 | 1.000 | 0.636 | 0.366 | 0.071 |

### angular_augmented

#### Material Grouped (2524 records; 2516 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.396 | 0.409 | 0.778 | 0.998 | 1.000 | 0.570 | 0.327 | 0.071 |
| random_forest_leaf1 | 0.385 | 0.398 | 0.775 | 0.998 | 1.000 | 0.597 | 0.322 | 0.041 |
| random_forest_unweighted | 0.382 | 0.389 | 0.777 | 0.998 | 1.000 | 0.564 | 0.324 | 0.050 |
| extra_trees | 0.412 | 0.424 | 0.761 | 0.998 | 1.000 | 0.602 | 0.338 | 0.072 |

#### Reduced Composition Grouped (2524 records; 1719 groups)

| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest_baseline | 0.393 | 0.409 | 0.772 | 0.998 | 1.000 | 0.625 | 0.330 | 0.065 |
| random_forest_leaf1 | 0.383 | 0.395 | 0.773 | 0.998 | 1.000 | 0.614 | 0.324 | 0.041 |
| random_forest_unweighted | 0.379 | 0.388 | 0.771 | 0.998 | 1.000 | 0.571 | 0.328 | 0.048 |
| extra_trees | 0.414 | 0.428 | 0.771 | 0.999 | 1.000 | 0.619 | 0.337 | 0.081 |

Selected by material-grouped CV: angular_augmented + extra_trees.
Previously used validation: balanced accuracy 0.472, macro F1 0.498, top-k {"1": 0.8019017432646592, "3": 0.9968304278922345, "5": 1.0}.
Leading feature importances: [{"feature": "global_angular_harmonic_m8", "importance": 0.03743380458367897}, {"feature": "histogram_bin_15", "importance": 0.030780826293703958}, {"feature": "histogram_bin_14", "importance": 0.027002528016447726}, {"feature": "histogram_bin_13", "importance": 0.02606274454341763}, {"feature": "global_angular_harmonic_m6", "importance": 0.02536885470978586}, {"feature": "global_angular_harmonic_m2", "importance": 0.024848646218438505}, {"feature": "intensity_standard_deviation", "importance": 0.022711698801404896}, {"feature": "radial_spectral_energy_00", "importance": 0.022710933103228834}].

## Interpretation

Higher top-k means the true label is more often retained near the top of a ranked candidate list. Higher macro F1 means better precision/recall balance across observed classes. Lower log loss, Brier score and expected calibration error indicate better probability quality.
A class absent from a fold's training labels is excluded from that fold's top-k ranking and counts as a failure.
Runtime: 118.5 s. Reproduce with .venv/bin/python scripts/evaluate_angular_features.py.
