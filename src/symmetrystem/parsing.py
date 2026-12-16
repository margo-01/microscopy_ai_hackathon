"""Parse the structured crystal description stored in dataset answer fields."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Element

_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_SITE = re.compile(
    rf"^\s*([A-Z][a-z]?)\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})(?:\.|\s|$)"
)
_SITE_LIKE = re.compile(r"^\s*[A-Z][a-z]?\s+")


class StructureParseError(ValueError):
    """Raised when an answer field cannot be read as a crystal description."""


@dataclass(frozen=True)
class ParsedStructure:
    """Parsed cell and sites; lengths are Å, angles degrees, coordinates fractional."""

    lattice_lengths_angstrom: tuple[float, float, float]
    lattice_angles_deg: tuple[float, float, float]
    species: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    fractional_coordinates: tuple[tuple[float, float, float], ...]
    raw_answer: str

    @property
    def species_count(self) -> int:
        """Number of distinct chemical elements in the supplied cell."""
        return len(set(self.species))

    @property
    def atom_count(self) -> int:
        """Number of sites in the supplied cell, before primitive-cell reduction."""
        return len(self.species)


def parse_structure_answer(answer: str) -> ParsedStructure:
    """Parse lattice lengths, angles, and element/fractional-coordinate rows.

    Miller-index prose and other non-site lines after the lattice header are ignored.
    Fractional coordinates are preserved as supplied and are not wrapped.
    """
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if len(lines) < 3:
        raise StructureParseError("expected lattice lengths, lattice angles, and at least one site")

    try:
        lengths = tuple(float(v) for v in lines[0].split())
        angles = tuple(float(v) for v in lines[1].split())
    except ValueError as exc:
        raise StructureParseError("lattice header contains a non-numeric value") from exc
    if len(lengths) != 3 or len(angles) != 3:
        raise StructureParseError("lattice header must contain three lengths and three angles")
    if not np.isfinite(lengths).all() or any(v <= 0 for v in lengths):
        raise StructureParseError("lattice lengths must be finite and positive")
    if not np.isfinite(angles).all() or any(v <= 0 or v >= 180 for v in angles):
        raise StructureParseError("lattice angles must be finite and strictly between 0 and 180 degrees")

    species: list[str] = []
    atomic_numbers: list[int] = []
    coordinates: list[tuple[float, float, float]] = []
    for line in lines[2:]:
        # The dataset sometimes appends the Miller-index sentence to the final
        # coordinate row, so parse the coordinate prefix and ignore the suffix.
        match = _SITE.match(line)
        if match is None:
            if _SITE_LIKE.match(line):
                raise StructureParseError(f"malformed element/coordinate row: {line!r}")
            continue
        symbol, *coord_text = match.groups()
        try:
            element = Element(symbol)
        except ValueError as exc:
            raise StructureParseError(f"unknown chemical element symbol: {symbol}") from exc
        coord = tuple(float(v) for v in coord_text)
        if not np.isfinite(coord).all():
            raise StructureParseError(f"non-finite fractional coordinate for {symbol}")
        species.append(symbol)
        atomic_numbers.append(int(element.Z))
        coordinates.append(coord)

    if not species:
        raise StructureParseError("no element/fractional-coordinate site rows found")
    return ParsedStructure(
        lattice_lengths_angstrom=lengths,
        lattice_angles_deg=angles,
        species=tuple(species),
        atomic_numbers=tuple(atomic_numbers),
        fractional_coordinates=tuple(coordinates),
        raw_answer=answer,
    )
