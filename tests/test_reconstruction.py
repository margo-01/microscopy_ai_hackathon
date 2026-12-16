"""Synthetic checks for matching relative column integrals."""

import numpy as np

from symmetrystem.pics import align_projected_sites_to_peaks, detect_and_integrate_columns
from symmetrystem.reconstruction import _compare_matched_pics


def _periodic_column_image(weights: np.ndarray, gain: float = 1.0, background: float = 0.0) -> np.ndarray:
    size = 128
    rows, columns = np.indices((size, size), dtype=np.float64)
    image = np.full((size, size), background, dtype=np.float64)
    centers = [(row, column) for row in (16, 48, 80, 112) for column in (16, 48, 80, 112)]
    for (row, column), weight in zip(centers, weights.ravel(), strict=True):
        row_delta = np.minimum(abs(rows - row), size - abs(rows - row))
        column_delta = np.minimum(abs(columns - column), size - abs(columns - column))
        image += gain * weight * np.exp(-(row_delta**2 + column_delta**2) / (2 * 2.5**2))
    return image


def test_detect_register_and_compare_integrated_column_signals() -> None:
    weights = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
    target = detect_and_integrate_columns(_periodic_column_image(weights))
    simulation = detect_and_integrate_columns(_periodic_column_image(weights, gain=5, background=13))
    match = align_projected_sites_to_peaks(
        simulation.centers_pixel,
        target.centers_pixel,
        (128, 128),
        angle_step_degree=90,
    )

    score = _compare_matched_pics(
        target.integrated_signal[match.peak_indices],
        simulation.integrated_signal[match.candidate_indices],
        target_reference_median=float(np.median(target.integrated_signal)),
        simulation_reference_median=float(np.median(simulation.integrated_signal)),
    )

    assert match.f1_score == 1.0
    assert score["matched_column_count"] >= 3
    assert score["median_absolute_log_ratio_error"] < 0.03


def test_relative_pics_distinguishes_changed_column_weight_pattern() -> None:
    expected = np.asarray([1.0, 2.0, 4.0, 8.0])
    reordered = np.asarray([1.0, 4.0, 2.0, 8.0])

    same_score = _compare_matched_pics(
        expected,
        expected * 9.0,
        target_reference_median=float(np.median(expected)),
        simulation_reference_median=float(np.median(expected * 9.0)),
    )
    different_score = _compare_matched_pics(
        expected,
        reordered * 9.0,
        target_reference_median=float(np.median(expected)),
        simulation_reference_median=float(np.median(reordered * 9.0)),
    )

    assert same_score["median_absolute_log_ratio_error"] == 0.0
    assert different_score["median_absolute_log_ratio_error"] > same_score[
        "median_absolute_log_ratio_error"
    ]
