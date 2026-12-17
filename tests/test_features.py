"""Synthetic checks for deterministic image-only baseline features."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from symmetrystem.features import (
    _pair_distance_histogram,
    combine_feature_groups,
    feature_names,
    image_feature_groups,
)


def test_feature_groups_are_finite_named_and_deterministic() -> None:
    rows, columns = np.indices((96, 96))
    image = 22.0 + 90.0 * np.exp(-((rows - 24) ** 2 + (columns - 24) ** 2) / (2 * 3.0**2))
    image += 70.0 * np.exp(-((rows - 72) ** 2 + (columns - 72) ** 2) / (2 * 3.0**2))

    first = image_feature_groups(image)
    second = image_feature_groups(image)
    names = feature_names()

    assert first.keys() == names.keys()
    for group_name, values in first.items():
        assert len(values) == len(names[group_name])
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, second[group_name])


def test_angular_spectrum_is_invariant_to_right_angle_rotation_and_translation() -> None:
    rows, columns = np.indices((96, 96))
    image = 20.0 + 100.0 * np.exp(-((rows - 22) ** 2 + (columns - 31) ** 2) / (2 * 3.0**2))
    image += 65.0 * np.exp(-((rows - 68) ** 2 + (columns - 62) ** 2) / (2 * 4.0**2))

    original = image_feature_groups(image)["angular"]
    rotated = image_feature_groups(np.rot90(image))["angular"]
    shifted = image_feature_groups(np.roll(image, (7, -11), axis=(0, 1)))["angular"]

    np.testing.assert_allclose(original, rotated, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(original, shifted, rtol=1e-10, atol=1e-10)


def test_pair_distance_histogram_is_translation_and_rotation_invariant() -> None:
    centers = np.asarray([[20.0, 30.0], [65.0, 37.0], [52.0, 86.0]])
    rotated = np.column_stack((255.0 - centers[:, 1], centers[:, 0]))
    translated = centers + np.asarray([13.0, -9.0])

    original_distances = cdist(centers, centers)[np.triu_indices(len(centers), k=1)]
    rotated_distances = cdist(rotated, rotated)[np.triu_indices(len(rotated), k=1)]
    translated_distances = cdist(translated, translated)[
        np.triu_indices(len(translated), k=1)
    ]

    original = _pair_distance_histogram(original_distances, (256, 256))

    np.testing.assert_array_equal(
        original,
        _pair_distance_histogram(rotated_distances, (256, 256)),
    )
    np.testing.assert_array_equal(
        original,
        _pair_distance_histogram(translated_distances, (256, 256)),
    )
    assert original.sum() == pytest.approx(1.0)


def test_radial_spectrum_is_translation_invariant_but_raw_features_keep_gain() -> None:
    rows, columns = np.indices((64, 64))
    image = 15.0 + 80.0 * np.exp(-((rows - 20) ** 2 + (columns - 23) ** 2) / (2 * 2.0**2))
    moved = np.roll(image, shift=(7, -11), axis=(0, 1))

    original = image_feature_groups(image)
    translated = image_feature_groups(moved)
    np.testing.assert_allclose(original["spectral"], translated["spectral"], rtol=1e-10, atol=1e-10)

    # The intensity histogram is in raw gray levels, so a brighter image moves its mass up.
    brighter = image_feature_groups(image * 2.0)
    levels = np.arange(len(original["intensity"]))
    assert brighter["intensity"] @ levels > original["intensity"] @ levels


def test_combine_feature_groups_preserves_requested_order() -> None:
    groups = {
        "intensity": np.asarray([1.0, 2.0]),
        "spectral": np.asarray([3.0]),
    }

    combined = combine_feature_groups(groups, ("spectral", "intensity"))

    np.testing.assert_array_equal(combined, [3.0, 1.0, 2.0])
