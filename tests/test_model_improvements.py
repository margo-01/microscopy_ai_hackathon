"""Checks for out-of-fold classification diagnostics."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.evaluate_model_improvements import _classification_metrics, _fit_estimator


def test_top_k_does_not_count_a_label_absent_from_fold_training() -> None:
    labels = np.asarray([1, 2, 3])
    truth = np.asarray([3, 2, 1])
    probabilities = np.asarray(
        [
            [0.8, 0.2, 0.0],
            [0.1, 0.9, 0.0],
            [0.6, 0.4, 0.0],
        ]
    )
    eligible = np.asarray(
        [
            [True, True, False],
            [True, True, False],
            [True, True, False],
        ]
    )

    result = _classification_metrics(truth, probabilities, labels, eligible)

    assert result["top_k_accuracy"]["1"] == 2 / 3
    assert result["top_k_accuracy"]["3"] == 2 / 3
    assert np.isfinite(result["multiclass_log_loss"])


def test_gradient_boosting_fits_with_balanced_training_weights() -> None:
    features = np.arange(40, dtype=np.float64).reshape(20, 2)
    labels = np.asarray([0] * 15 + [1] * 5)
    model = HistGradientBoostingClassifier(
        max_iter=5,
        max_leaf_nodes=3,
        min_samples_leaf=2,
        early_stopping=False,
        random_state=42,
    )

    fitted = _fit_estimator(
        model,
        features,
        labels,
        model_name="hist_gradient_boosting",
    )

    probabilities = fitted.predict_proba(features)
    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
