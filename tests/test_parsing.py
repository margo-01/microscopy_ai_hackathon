"""Tests for structure-answer parsing and label extraction."""

import pytest

from symmetrystem.parsing import StructureParseError, parse_structure_answer


def test_parse_example_and_keep_distinct_targets() -> None:
    answer = """3.25 3.25 18.23
90 90 120
Mo 0.000 0.000 0.505
S 0.667 0.333 0.589
Se 0.667 0.333 0.411. The miller index is (0 0 1)."""
    structure = parse_structure_answer(answer)

    assert structure.lattice_lengths_angstrom == (3.25, 3.25, 18.23)
    assert structure.lattice_angles_deg == (90.0, 90.0, 120.0)
    assert structure.species == ("Mo", "S", "Se")
    assert structure.atomic_numbers == (42, 16, 34)
    assert structure.species_count == 3
    assert structure.atom_count == 3
    assert structure.fractional_coordinates[0] == (0.0, 0.0, 0.505)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "3.0 3.0 10.0\n90 90 90\n",
        "0 3 10\n90 90 90\nC 0 0 0",
        "3 3 10\n90 90 180\nC 0 0 0",
        "3 3 10\n90 90 90\nXx 0 0 0",
        "3 3 10\n90 90 90\nC 0 0 0\nO bad 0 0",
    ],
)
def test_reject_malformed_structures(answer: str) -> None:
    with pytest.raises(StructureParseError):
        parse_structure_answer(answer)
