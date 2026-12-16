"""Leakage-aware grouped train/validation split helpers."""

from __future__ import annotations

import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from symmetrystem.parsing import ParsedStructure

_VIEW_SUFFIX = re.compile(r"_\d+x\d+x\d+_\d{3}$")


def material_group_key(identifier: str) -> str:
    """Remove a trailing supercell/view suffix while retaining the material ID."""
    return _VIEW_SUFFIX.sub("", identifier)


def exact_structure_signature(structure: ParsedStructure) -> tuple[object, ...]:
    """Create an order-independent fingerprint of the parsed supplied cell.

    Lattice values and wrapped fractional coordinates are rounded to 3 decimals,
    matching the apparent precision of the source answers. This catches exact
    serialized duplicates but does not claim equivalence under arbitrary origin,
    axis, or primitive-cell transformations.
    """
    lattice = tuple(round(value, 3) for value in structure.lattice_lengths_angstrom)
    angles = tuple(round(value, 3) for value in structure.lattice_angles_deg)
    sites = tuple(
        sorted(
            (
                symbol,
                *((round(float(coord) % 1.0, 3)) % 1.0 for coord in position),
            )
            for symbol, position in zip(
                structure.species, structure.fractional_coordinates, strict=True
            )
        )
    )
    return lattice, angles, sites


def combine_leakage_groups(
    identifiers: list[str],
    signatures: list[tuple[object, ...]],
    related_pairs: list[tuple[int, int]] | None = None,
) -> list[str]:
    """Union records sharing material ID, exact signature, or a matched pair."""
    if len(identifiers) != len(signatures):
        raise ValueError("identifiers and signatures must have equal lengths")
    parent = list(range(len(identifiers)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    seen_material: dict[str, int] = {}
    seen_structure: dict[tuple[object, ...], int] = {}
    for index, (identifier, signature) in enumerate(zip(identifiers, signatures, strict=True)):
        for key, seen in (
            (material_group_key(identifier), seen_material),
            (signature, seen_structure),
        ):
            previous = seen.get(key)
            if previous is None:
                seen[key] = index
            else:
                union(index, previous)
    for left, right in related_pairs or []:
        union(left, right)
    roots = [find(index) for index in range(len(identifiers))]
    component_names: dict[int, str] = {}
    for root in set(roots):
        component_names[root] = min(
            material_group_key(identifiers[index])
            for index, candidate_root in enumerate(roots)
            if candidate_root == root
        )
    return [component_names[root] for root in roots]


def stratified_group_split(
    labels: list[int],
    groups: list[str],
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a deterministic stratified group fold nearest the target size.

    Stratification is best-effort; rare classes can be absent from validation.
    No group can occur in both returned index arrays.
    """
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have equal lengths")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    n_splits = round(1 / validation_fraction)
    if n_splits < 2 or not np.isclose(1 / n_splits, validation_fraction):
        raise ValueError("validation_fraction must be the reciprocal of an integer")
    y = np.asarray(labels)
    group_array = np.asarray(groups)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    candidates = list(splitter.split(np.zeros(len(y)), y, group_array))
    target_size = len(y) * validation_fraction

    def rank(fold: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, int]:
        _, validation = fold
        distribution = np.unique(y, return_counts=True)
        full_counts = dict(zip(*distribution, strict=True))
        validation_counts = dict(zip(*np.unique(y[validation], return_counts=True), strict=True))
        divergence = sum(
            abs(validation_counts.get(label, 0) / len(validation) - count / len(y))
            for label, count in full_counts.items()
        )
        return abs(len(validation) - target_size), divergence, len(validation)

    train_indices, validation_indices = min(candidates, key=rank)
    if set(group_array[train_indices]) & set(group_array[validation_indices]):
        raise RuntimeError("group leakage detected in generated split")
    return train_indices, validation_indices
