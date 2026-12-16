from __future__ import annotations

import numpy as np
import pytest

from symmetrystem.lattice_matching import (
    estimate_reciprocal_peaks,
    score_candidate_lattice,
)


def _triangular_periodic_image() -> np.ndarray:
    size = 256
    y, x = np.indices((size, size), dtype=np.float64)
    # Direct vectors are 32 px long with a 60-degree included angle.
    reciprocal_a = np.asarray([1 / 32, -1 / (32 * np.sqrt(3))])
    reciprocal_b = np.asarray([0, 1 / (16 * np.sqrt(3))])
    image = (
        np.cos(2 * np.pi * (reciprocal_a[0] * x + reciprocal_a[1] * y))
        + np.cos(2 * np.pi * (reciprocal_b[0] * x + reciprocal_b[1] * y))
    )
    return image


def test_reciprocal_peak_estimator_finds_periodic_frequency_peaks() -> None:
    peaks = estimate_reciprocal_peaks(_triangular_periodic_image())
    assert len(peaks) >= 2
    assert all(
        np.isfinite(peak["qx_cycles_per_pixel"])
        and np.isfinite(peak["qy_cycles_per_pixel"])
        for peak in peaks
    )


def test_reciprocal_peak_estimator_rejects_noise_maxima_and_keeps_fundamentals() -> None:
    image = _triangular_periodic_image()
    rng = np.random.default_rng(17)
    _, x = np.indices(image.shape, dtype=np.float64)
    image = image + 0.25 * rng.normal(size=image.shape) + 0.2 * x / image.shape[1]

    peaks = estimate_reciprocal_peaks(image)
    expected = [
        np.asarray([0.0, 1 / (16 * np.sqrt(3))]),
        np.asarray([-1 / 32, 1 / (32 * np.sqrt(3))]),
    ]
    observed = [
        np.asarray([peak["qx_cycles_per_pixel"], peak["qy_cycles_per_pixel"]])
        for peak in peaks
    ]

    assert len(peaks) == 2
    assert all(
        min(np.linalg.norm(vector - target) for vector in observed) < 2 / 256
        for target in expected
    )
    assert peaks[0]["relative_power"] > 0.5


def test_projected_lattice_score_prefers_matching_shape_without_scale() -> None:
    peaks = estimate_reciprocal_peaks(_triangular_periodic_image())
    triangular = [
        [32.0, 0.0, 0.0],
        [16.0, 32.0 * np.sqrt(3) / 2, 0.0],
        [0.0, 0.0, 20.0],
    ]
    square = [[32.0, 0.0, 0.0], [0.0, 32.0, 0.0], [0.0, 0.0, 20.0]]
    matching_score = score_candidate_lattice(peaks, triangular)
    decoy_score = score_candidate_lattice(peaks, square)
    assert matching_score["lattice_shape_error"] < decoy_score["lattice_shape_error"]
    assert matching_score["estimated_pixels_per_angstrom"] is not None


def test_reciprocal_peak_estimator_rejects_invalid_image() -> None:
    with pytest.raises(ValueError, match="finite 2D array"):
        estimate_reciprocal_peaks(np.zeros((20, 20)))
