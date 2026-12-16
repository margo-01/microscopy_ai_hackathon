"""Synthetic checks for the image alignment score used in the renderer audit."""

import numpy as np
import pytest
from scipy.ndimage import rotate, shift

from scripts.reproduce_atomvision import (
    align_and_score,
    pics_score,
    projected_column_sites,
    transform_points,
)
from symmetrystem.reconstruction import _compare_matched_pics


def test_alignment_recovers_translation_gain_and_background() -> None:
    rng = np.random.default_rng(17)
    simulated = rng.normal(size=(64, 64))
    target = 2.5 * shift(simulated, (3, -4), order=0, mode="wrap") + 7.0

    result = align_and_score(target, simulated, angles_deg=(0,))

    assert result["normalized_rmse"] < 1e-8
    assert np.allclose(result["translation_pixels"], (3, -4))
    assert result["gain"] == pytest.approx(2.5)
    assert result["background"] == pytest.approx(7.0)
    assert 0.75 < result["overlap_fraction"] < 1.0


def test_point_transform_matches_image_rotation_and_translation() -> None:
    point = np.asarray([[40.0, 50.0]])
    image = np.zeros((256, 256))
    image[40, 50] = 1.0
    transformed_image = shift(
        rotate(image, 90, reshape=False, order=0, mode="wrap", prefilter=False),
        (3, -4),
        order=0,
        mode="wrap",
        prefilter=False,
    )
    expected = np.asarray(np.unravel_index(np.argmax(transformed_image), image.shape))

    transformed_point = transform_points(point, 90, False, (3, -4), image.shape)[0]

    assert np.allclose(transformed_point, expected)


def test_projected_atoms_at_same_xy_are_one_column() -> None:
    centers, weights = projected_column_sites(
        np.asarray([[10.0, 10.0], [10.0, 10.0], [20.0, 20.0]]),
        np.asarray([8, 16, 6]),
        (32, 32),
    )

    assert centers.shape == (2, 2)
    assert sorted(weights) == pytest.approx(sorted([8**1.7 + 16**1.7, 6**1.7]))


def test_pics_score_recovers_relative_integrated_column_weights() -> None:
    rows, columns = np.indices((96, 96))
    centers = np.asarray([[24.0, 24.0], [24.0, 72.0], [72.0, 24.0], [72.0, 72.0]])
    expected = np.asarray([1.0, 2.0, 3.0, 4.0])
    image = np.full((96, 96), 17.0)
    for center, weight in zip(centers, expected, strict=True):
        row_delta = np.minimum(np.abs(rows - center[0]), 96 - np.abs(rows - center[0]))
        col_delta = np.minimum(np.abs(columns - center[1]), 96 - np.abs(columns - center[1]))
        image += weight * np.exp(-(row_delta**2 + col_delta**2) / (2 * 2.0**2))

    result = pics_score(image, centers, expected)

    assert result["normalized_rmse"] < 0.03
    assert result["correlation"] > 0.99


def test_matched_pics_score_is_invariant_to_image_gain() -> None:
    observed = np.asarray([10.0, 20.0, 40.0, 80.0])
    result = _compare_matched_pics(
        observed,
        observed * 7.5,
        target_reference_median=float(np.median(observed)),
        simulation_reference_median=float(np.median(observed * 7.5)),
    )

    assert result["median_absolute_log_ratio_error"] == pytest.approx(0.0, abs=1e-12)
    assert result["rms_log_ratio_error"] == pytest.approx(0.0, abs=1e-12)
    assert result["spearman_correlation"] == pytest.approx(1.0)
