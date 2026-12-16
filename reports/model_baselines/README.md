# Image-only CPU baseline classifiers

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`; source: official `train` split only.
Grouped split: 2524 train / 631 validation records.
Official test accessed: no.
PICS peak detection failures represented by the feature flag: 230.

## What was trained

Two separate classifiers predict (1) the supplied-cell number of distinct elements and (2) the 3D space-group number recomputed with spglib at `symprec=0.01 Å`. The space-group labels are provisional because the M0 tolerance sweep found many tolerance-sensitive structures. Answer strings and IDs supply labels/split membership only; neither is used as an input feature.

A prior-frequency dummy classifier provides a simple baseline. Random Forests are trained separately on intensity statistics, radial Fourier spectrum, peak geometry, relative PICS features and their combination. The radial spectrum is a binned FFT power distribution; it is translation invariant and approximately rotation invariant. Raw image intensity statistics remain separate, so intensity-range variation is not silently normalized away. PICS quantiles are explicitly relative to each image's median integrated column signal.

Random Forest parameters: `{"class_weight": "balanced_subsample", "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 250, "n_jobs": 4, "random_state": 42}`.
All feature definitions are fixed; no feature scaling or feature selection was fitted on validation.

## Validation results

### Space Group

| Feature set | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|
| Prior dummy | 0.034 | 0.008 | 0.133 | 0.382 | 0.572 |
| intensity (25 features) | 0.229 | 0.210 | 0.429 | 0.670 | 0.773 |
| spectral (25 features) | 0.179 | 0.180 | 0.391 | 0.656 | 0.761 |
| geometry (8 features) | 0.213 | 0.203 | 0.330 | 0.609 | 0.742 |
| pics (6 features) | 0.118 | 0.101 | 0.157 | 0.410 | 0.559 |
| combined (64 features) | 0.261 | 0.269 | 0.532 | 0.777 | 0.861 |

Validation support by class: `{"1": 24, "10": 4, "11": 17, "111": 2, "115": 55, "12": 84, "123": 16, "127": 4, "129": 43, "14": 7, "143": 0, "156": 39, "164": 77, "17": 0, "187": 80, "191": 4, "2": 14, "25": 8, "28": 1, "3": 0, "31": 2, "38": 41, "4": 1, "47": 1, "5": 10, "53": 0, "55": 1, "59": 65, "6": 8, "65": 2, "7": 5, "8": 15, "99": 1}`.

### Element Count

| Feature set | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|
| Prior dummy | 0.250 | 0.195 | 0.637 | 0.995 | 1.000 |
| intensity (25 features) | 0.386 | 0.404 | 0.726 | 0.994 | 1.000 |
| spectral (25 features) | 0.386 | 0.400 | 0.746 | 0.997 | 1.000 |
| geometry (8 features) | 0.376 | 0.389 | 0.699 | 0.994 | 1.000 |
| pics (6 features) | 0.301 | 0.298 | 0.643 | 0.998 | 1.000 |
| combined (64 features) | 0.425 | 0.449 | 0.796 | 0.997 | 1.000 |

Validation support by class: `{"1": 3, "2": 402, "3": 203, "4": 23}`.

## Interpretation and limits

Balanced accuracy averages recall across classes, so rare classes count as much as common ones. Macro F1 balances precision and recall for each class before averaging over classes represented in validation. Top-k accuracy asks whether the true label appears among the model's k highest-probability labels. Validation classes absent from training cannot be predicted; labels missing from validation cannot be evaluated there.

This is a CPU baseline, not a reconstruction system. It does not infer atomic coordinates or element identities. Element identity/Z should be a later multi-label task after these count/space-group baselines. No pretrained model or official test data was used.

Confusion matrices: `confusion_matrices.png`. Metric overview: `metrics.png`.
Runtime: 62.6 s on this machine.
Model artifacts are saved under the ignored `artifacts/model_baselines/` directory.

Reproduce with `.venv/bin/python scripts/train_baselines.py`.
