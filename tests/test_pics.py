"""Synthetic tests for peak-based relative column intensity analysis."""

import numpy as np
import pytest

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.pics import (
    align_projected_sites_to_peaks,
    compare_relative_weight_distributions,
    detect_and_integrate_columns,
    projected_columns,
)


def test_projected_sites_align_to_detected_peaks_using_geometry_only() -> None:
    rows, columns = np.meshgrid(np.arange(30, 230, 40), np.arange(30, 230, 40), indexing="ij")
    candidate = np.column_stack((rows.ravel(), columns.ravel())).astype(float)
    center = np.asarray([127.5, 127.5])
    angle = np.radians(40)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    observed = (candidate - center) @ rotation.T + center
    observed[:, 1] = 255 - observed[:, 1]
    observed += np.asarray([5.0, -7.0])
    observed %= 256

    result = align_projected_sites_to_peaks(
        candidate,
        observed,
        (256, 256),
        max_match_distance_pixel=2.0,
        angle_step_degree=10,
    )

    assert result.f1_score == pytest.approx(1.0)
    assert result.peak_recall == pytest.approx(1.0)
    assert result.match_distances_pixel.max() < 1e-8


def test_detect_and_integrate_recovers_peak_weight_order() -> None:
    rows, columns = np.indices((128, 128))
    image = np.full((128, 128), 10.0)
    centers = [(row, column) for row in (16, 48, 80, 112) for column in (16, 48, 80, 112)]
    strengths = np.arange(1, 17, dtype=float).reshape(4, 4)
    for index, (row, column) in enumerate(centers):
        image += strengths.flat[index] * np.exp(
            -((rows - row) ** 2 + (columns - column) ** 2) / (2 * 2.5**2)
        )

    result = detect_and_integrate_columns(
        image,
        threshold_fraction=0.25,
        min_distance_pixel=12,
        smoothing_sigma_pixel=1.0,
    )

    assert result.detected_peak_count >= 15
    assert len(result.detected_centers_pixel) == result.detected_peak_count
    assert len(result.integrated_signal) >= 4
    assert len(result.centers_pixel) == len(result.integrated_signal)
    assert result.discarded_edge_count >= 8
    assert (
        np.corrcoef(
            np.sort(result.integrated_signal), np.arange(1, len(result.integrated_signal) + 1)
        )[0, 1]
        > 0.9
    )


def test_projected_atoms_on_same_line_of_sight_form_one_species_mixture() -> None:
    structure = parse_structure_answer("3 3 20\n90 90 90\nMo 0 0 0.2\nS 0 0 0.7\nSe 0.5 0.5 0.5")

    columns = projected_columns(structure)

    assert len(columns.model_weight) == 2
    mixed_index = next(
        index for index, composition in enumerate(columns.composition) if len(composition) == 2
    )
    assert columns.composition[mixed_index] == (("Mo", 1), ("S", 1))
    assert columns.model_weight[mixed_index] == pytest.approx(42**1.7 + 16**1.7)


def test_relative_distribution_score_ignores_global_gain() -> None:
    expected = np.asarray([2.0, 5.0, 11.0, 17.0])

    result = compare_relative_weight_distributions(expected * 8.0, expected)

    assert result["log_relative_wasserstein"] == pytest.approx(0.0, abs=1e-12)
    assert result["quantile_correlation"] == pytest.approx(1.0)


def test_co_projected_atoms_merge_within_tolerance_and_across_cell_edge() -> None:
    from symmetrystem.parsing import ParsedStructure
    from symmetrystem.pics import group_projected_atoms, projected_columns

    # Two atoms 0.5 px apart are one visible column; a third far away is separate.
    centers, _weights, compositions = group_projected_atoms(
        np.asarray([[100.0, 100.0], [100.5, 100.0], [140.0, 100.0]]),
        np.asarray([42, 16, 16]),
        (256, 256),
        interior_only=False,
    )
    assert len(centers) == 2
    assert sorted(compositions) == [((16, 1),), ((16, 1), (42, 1))]

    # Fractional 0.99995 and 0.0 are the same projected position after wrapping.
    structure = ParsedStructure(
        lattice_lengths_angstrom=(3.2, 3.2, 20.0),
        lattice_angles_deg=(90.0, 90.0, 120.0),
        species=("Mo", "S", "S"),
        atomic_numbers=(42, 16, 16),
        fractional_coordinates=((0.0, 0.0, 0.5), (0.99995, 0.0, 0.42), (1 / 3, 2 / 3, 0.58)),
        raw_answer="",
    )
    columns = projected_columns(structure)
    assert len(columns.fractional_xy) == 2


def test_pair_distance_screen_is_pose_invariant_and_scale_sensitive() -> None:
    from symmetrystem.lattice_matching import pair_distance_profile_error, tiled_projected_columns

    def hexagonal(a: float, rotation_degree: float = 0.0) -> np.ndarray:
        angle = np.radians(rotation_degree)
        rotation = np.asarray(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        lattice = np.asarray([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]]) @ rotation.T
        fractional = np.asarray([[0, 0, 0.5], [1 / 3, 2 / 3, 0.45], [1 / 3, 2 / 3, 0.55]])
        return tiled_projected_columns(lattice, fractional @ lattice, np.asarray([42, 16, 16]), 12.75)

    reference = hexagonal(3.19)
    assert pair_distance_profile_error(reference, hexagonal(3.19, rotation_degree=37)) < 0.15
    assert pair_distance_profile_error(reference, hexagonal(3.60)) > 0.4


def test_tiled_columns_drop_columns_too_dim_to_detect() -> None:
    from symmetrystem.lattice_matching import tiled_projected_columns

    lattice = np.asarray([[4.0, 0, 0], [0, 4.0, 0], [0, 0, 20.0]])
    fractional = np.asarray([[0, 0, 0.5], [0.5, 0.5, 0.5]])
    with_hydrogen = tiled_projected_columns(lattice, fractional @ lattice, np.asarray([50, 1]), 12.0)
    tin_only = tiled_projected_columns(lattice, fractional[:1] @ lattice, np.asarray([50]), 12.0)
    assert len(with_hydrogen) == len(tin_only)
