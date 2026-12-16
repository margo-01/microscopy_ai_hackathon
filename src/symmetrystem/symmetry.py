"""Crystallographic labels for supplied 3D cells and 2D layer conventions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spglib
from pymatgen.core import Lattice

from symmetrystem.parsing import ParsedStructure


@dataclass(frozen=True)
class SymmetryLabels:
    """Space- and layer-group numbers for one supplied cell and tolerance."""

    space_group_number: int | None
    layer_group_number: int | None


def to_spglib_cell(structure: ParsedStructure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert parsed lattice parameters and fractional sites to a spglib cell.

    The parser's cell setting is retained. ``aperiodic_dir=2`` is applied later
    for layer labels, so this convention assumes the third cell axis is normal
    to the layer and contains the vacuum spacing.
    """
    lattice = Lattice.from_parameters(
        *structure.lattice_lengths_angstrom, *structure.lattice_angles_deg
    )
    return (
        np.asarray(lattice.matrix, dtype=float),
        np.asarray(structure.fractional_coordinates, dtype=float),
        np.asarray(structure.atomic_numbers, dtype=int),
    )


def determine_symmetry(
    structure: ParsedStructure,
    symprec_angstrom: float = 0.01,
    angle_tolerance_deg: float = -1.0,
    aperiodic_axis: int = 2,
) -> SymmetryLabels:
    """Calculate 3D space-group and separately projected layer-group labels."""
    cell = to_spglib_cell(structure)
    space = spglib.get_symmetry_dataset(
        cell, symprec=symprec_angstrom, angle_tolerance=angle_tolerance_deg
    )
    layer = spglib.get_symmetry_layerdataset(
        cell,
        aperiodic_dir=aperiodic_axis,
        symprec=symprec_angstrom,
    )
    return SymmetryLabels(
        space_group_number=None if space is None else int(space.number),
        layer_group_number=None if layer is None else int(layer.number),
    )


def perturbation_recovery_frequency(
    structure: ParsedStructure,
    reference_space_group: int,
    n_trials: int = 100,
    fractional_half_width: float = 0.0005,
    symprec_angstrom: float = 0.01,
    seed: int = 42,
) -> float:
    """Measure space-group recovery after uniform fractional-coordinate jitter.

    Each coordinate is perturbed independently by a value in
    ``[-fractional_half_width, +fractional_half_width]``. Lattice parameters
    remain fixed. This tests label sensitivity, not physical thermal motion.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if fractional_half_width < 0:
        raise ValueError("fractional_half_width must be nonnegative")
    lattice, positions, numbers = to_spglib_cell(structure)
    rng = np.random.default_rng(seed)
    recovered = 0
    for _ in range(n_trials):
        delta = rng.uniform(-fractional_half_width, fractional_half_width, positions.shape)
        cell = (lattice, positions + delta, numbers)
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec_angstrom)
        if dataset is not None and int(dataset.number) == reference_space_group:
            recovered += 1
    return recovered / n_trials
