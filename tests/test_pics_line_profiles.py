"""Synthetic tests for matched line-profile measurements."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from scripts.pics_line_profiles import (
    _extract_profile,
    _target_direction_in_simulation,
)


def test_line_profile_area_normalization_removes_global_gain() -> None:
    rows, columns = np.indices((64, 64))
    center = np.asarray([31.3, 28.7])
    radius_squared = (rows - center[0]) ** 2 + (columns - center[1]) ** 2
    image = 7.0 + 3.5 * np.exp(-radius_squared / (2 * 2.0**2))

    original = _extract_profile(image, center, np.asarray([0.0, 1.0]))
    scaled = _extract_profile(4.0 * image + 11.0, center, np.asarray([0.0, 1.0]))

    assert original is not None
    assert scaled is not None
    assert trapezoid(original["unit_area_profile"], original["offset_pixel"]) == pytest.approx(
        1.0
    )
    np.testing.assert_allclose(
        original["unit_area_profile"],
        scaled["unit_area_profile"],
        atol=1e-12,
    )
    assert scaled["profile_area_intensity_pixel"] == pytest.approx(
        4.0 * original["profile_area_intensity_pixel"]
    )


@pytest.mark.parametrize("reflected", [False, True])
def test_profile_scan_direction_maps_back_through_pose(reflected: bool) -> None:
    angle = 70
    angle_radians = np.radians(angle)
    rotation = np.asarray(
        [
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)],
        ]
    )
    reflection = np.diag([1.0, -1.0]) if reflected else np.eye(2)
    source_direction = np.asarray([0.6, 0.8])
    target_direction = rotation @ reflection @ source_direction

    recovered = _target_direction_in_simulation(target_direction, angle, reflected)

    np.testing.assert_allclose(recovered, source_direction, atol=1e-12)
