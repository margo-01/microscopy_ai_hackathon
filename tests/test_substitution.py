"""Synthetic checks for lattice measurement, strain fitting and element substitution."""

import numpy as np
from pymatgen.core import Lattice, Structure

from symmetrystem.substitution import (
    ImageColumns,
    charge_balanced,
    element_assignments,
    fit_cell_to_image_lattice,
    lattice_parameters,
    measure_translation_lattice,
    role_compatible,
    screen_framework,
    strained_structure,
    tile_columns,
)

FIELD = 12.75


def _lattice_points(basis: np.ndarray, motif: np.ndarray, rotation_degree: float, jitter: float) -> np.ndarray:
    angle = np.radians(rotation_degree)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = basis @ rotation.T
    points, _ = tile_columns(motif, rotated, np.zeros(2), np.full(2, FIELD))
    rng = np.random.default_rng(0)
    return points + rng.normal(0, jitter, points.shape)


def test_lattice_is_measured_for_hexagonal_and_centred_patterns() -> None:
    hexagonal = np.asarray([[3.19, 0.0], [-3.19 / 2, 3.19 * np.sqrt(3) / 2]])
    points = _lattice_points(hexagonal, np.asarray([[0.0, 0.0]]), 17, 0.03)
    a, b, gamma = lattice_parameters(measure_translation_lattice(points, FIELD))
    assert abs(a - 3.19) < 0.03 and abs(b - 3.19) < 0.03 and abs(gamma - 60) < 1

    # A centred 4.19 x 3.64 rectangle: the visible lattice is its primitive cell.
    rectangle = np.asarray([[4.19, 0.0], [0.0, 3.64]])
    centred = _lattice_points(rectangle, np.asarray([[0.0, 0.0], [0.5, 0.5]]), 0, 0.02)
    a, b, gamma = lattice_parameters(measure_translation_lattice(centred, FIELD))
    assert abs(a - 2.775) < 0.03 and abs(b - 2.775) < 0.03 and abs(gamma - 81.97) < 1


def test_cell_fit_finds_strain_rotation_and_supercells() -> None:
    cell = np.asarray([[3.0, 0.0], [0.0, 3.0]])
    angle = np.radians(30)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    image = (1.1 * cell) @ rotation.T
    fit = fit_cell_to_image_lattice(cell, image)
    assert fit is not None and abs(fit.max_principal_strain - 0.1) < 1e-6
    assert np.allclose(fit.stretch, 1.1 * np.eye(2))

    # A framework cell twice as long as the visible lattice still fits, unstrained.
    supercell_fit = fit_cell_to_image_lattice(np.asarray([[6.0, 0.0], [0.0, 3.0]]), cell)
    assert supercell_fit is not None and supercell_fit.max_principal_strain < 1e-9

    assert fit_cell_to_image_lattice(cell, 1.5 * cell) is None


def test_strain_keeps_fractional_coordinates_and_stretches_the_layer_only() -> None:
    structure = Structure(Lattice.from_parameters(3.0, 3.0, 20.0, 90, 90, 120), ["Mo"], [[0.1, 0.2, 0.5]])
    stretched = strained_structure(structure, 1.05 * np.eye(2))
    assert np.allclose(stretched.lattice.abc, (3.15, 3.15, 20.0))
    assert np.allclose(stretched.frac_coords, structure.frac_coords)


def test_assignments_respect_chemical_roles_and_put_unchanged_elements_first() -> None:
    assert not role_compatible("Au", "Cl")
    assert role_compatible("Br", "Cl") and role_compatible("Si", "Ge")
    assignments = element_assignments(["Au", "Br", "O"], ["Au", "Cl", "O"])
    mappings = [mapping for mapping, _ in assignments]
    assert mappings[0] == {"Au": "Au", "Br": "Cl", "O": "O"}
    assert all(mapping["Au"] == "Au" for mapping in mappings)
    assert charge_balanced("AuClO") and not charge_balanced("AuO2")


def test_screen_prefers_the_assignment_whose_brightness_matches() -> None:
    # Framework: one Ir site and two Pt sites per square cell (both metals).
    framework = Structure(
        Lattice.from_parameters(3.0, 3.0, 20.0, 90, 90, 90),
        ["Ir", "Pt", "Pt"],
        [[0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    # Image: Au on the single site and Ag on the two others, cell 3.2 A.
    cell = np.asarray([[3.2, 0.0], [0.0, 3.2]])
    motif = np.asarray([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])
    weight = np.asarray([79**1.7, 47**1.7, 47**1.7])
    points, index = tile_columns(motif + 0.13, cell, np.zeros(2), np.full(2, FIELD))
    interior = np.all((points > 1.0) & (points < FIELD - 1.0), axis=1)
    image = ImageColumns(
        points,
        points[interior],
        weight[index[interior]],
        FIELD,
        measure_translation_lattice(points, FIELD),
    )
    results = screen_framework(framework, ["Ag", "Au"], image)
    by_mapping = {tuple(sorted(item["mapping"].items())): item["screen"] for item in results}
    right = by_mapping[(("Ir", "Au"), ("Pt", "Ag"))]
    swapped = by_mapping[(("Ir", "Ag"), ("Pt", "Au"))]
    assert right.geometry_f1 > 0.95
    assert right.intensity_error < 0.01 < swapped.intensity_error
    assert right.score < swapped.score


def test_charge_balance_is_lenient_for_known_sources_only() -> None:
    # Nb4+ is observed (ICSD) but not a common state: NbS2 is a fine source,
    # while CdS2 would need S(-1) and is not accepted as a new compound.
    assert charge_balanced("NbS2", lenient=True) and not charge_balanced("NbS2")
    assert not charge_balanced("CdS2")
    assert charge_balanced("CdS")


def test_folded_pattern_prefers_the_matching_render() -> None:
    from scipy.ndimage import gaussian_filter

    from symmetrystem.substitution import fold_into_cell, folded_pattern_correlation

    basis = np.asarray([[40.0, 0.0], [0.0, 40.0]])  # pixels

    def picture(light_weight: float, seed: int) -> np.ndarray:
        image = np.zeros((256, 256))
        for x in range(0, 256, 40):
            for y in range(0, 256, 40):
                image[y, x] = 1.0
                if x + 20 < 256 and y + 20 < 256:
                    image[y + 20, x + 20] = light_weight
        noisy = gaussian_filter(image, 3.0) * 2000 + np.random.default_rng(seed).normal(0, 8, image.shape)
        return noisy

    observed = fold_into_cell(picture(0.1, 0), basis)
    with_light = folded_pattern_correlation(observed, basis, picture(0.1, 1), basis)
    heavy_only = folded_pattern_correlation(observed, basis, picture(0.0, 2), basis)
    assert with_light > heavy_only > 0.9
    # A render on a different lattice cannot be compared.
    assert folded_pattern_correlation(observed, basis, picture(0.1, 3), 1.3 * basis) is None


def test_without_a_pool_only_the_framework_elements_are_tried() -> None:
    framework = Structure(
        Lattice.from_parameters(3.0, 3.0, 20.0, 90, 90, 90),
        ["Ir", "Pt", "Pt"],
        [[0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    cell = np.asarray([[3.1, 0.0], [0.0, 3.1]])
    points, _ = tile_columns(np.asarray([[0.1, 0.1]]), cell, np.zeros(2), np.full(2, FIELD))
    image = ImageColumns(points, points, np.ones(len(points)), FIELD, measure_translation_lattice(points, FIELD))
    results = screen_framework(framework, None, image)
    assert [item["mapping"] for item in results] == [{"Ir": "Ir", "Pt": "Pt"}]


def test_pattern_is_compared_on_the_common_cell_of_sub_and_supercells():
    import numpy as np

    from symmetrystem.substitution import common_cell_pattern_correlation

    rows, columns = np.indices((256, 256)).astype(float)

    def picture(spots, cell):
        image = np.zeros((256, 256))
        for fx, fy, height in spots:
            for i in range(-1, 256 // cell + 2):
                for j in range(-1, 256 // cell + 2):
                    x, y = (i + fx) * cell, (j + fy) * cell
                    image += height * np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / 8.0)
        return image

    small = np.asarray([[16.0, 0.0], [0.0, 16.0]])
    observed = picture([(0, 0, 1.0)], 16)
    # The render shows a 2x2 supercell (an extra faint column in one cell of four).
    render = picture([(0, 0, 1.0), (0.25, 0.25, 0.0)], 16) + picture([(0.5, 0.5, 0.3)], 32)
    value, status = common_cell_pattern_correlation(observed, small, render, 2 * small)
    assert status == "compared" and value is not None and value > 0.8
    # Same comparison the other way round: the input has the larger cell.
    value, status = common_cell_pattern_correlation(render, 2 * small, observed, small)
    assert status == "compared" and value > 0.8
    # A cell 1.5 times larger is not a sub- or supercell.
    _, status = common_cell_pattern_correlation(observed, small, observed, np.diag([24.0, 16.0]))
    assert status == "lattice_mismatch"


def test_registration_shift_is_reduced_into_one_cell_so_tiles_cover_the_field():
    import numpy as np
    from scipy.spatial import cKDTree

    from symmetrystem import substitution

    field = 12.75
    cell = np.asarray([[3.0, 0.0], [0.0, 3.0]])
    grid = np.arange(0.5, field, 3.0)
    # Far-edge columns first: duplicate shifts keep the first in list order.
    points = np.asarray([[x, y] for x in grid for y in grid])[::-1]

    class Image:
        all_points = points
        all_tree = cKDTree(points)
        field_angstrom = field

    # One column per cell: every image column is a valid anchor, including ones
    # near the far edge whose raw shift is almost the field's width.
    _, _, kept = substitution._registrations(np.asarray([[0.0, 0.0]]), cell, Image())
    assert kept and max(item[0] for item in kept) == 1.0
    for _, _, translation, _ in kept:
        assert np.all(np.abs(translation) <= 6.0 + 1e-9)
