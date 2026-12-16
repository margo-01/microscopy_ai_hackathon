"""Synthetic checks for 3D space and 2D layer symmetry conventions."""

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.symmetry import determine_symmetry, perturbation_recovery_frequency


def test_known_cubic_space_group_and_reproducible_perturbation() -> None:
    silicon = parse_structure_answer("""3 3 3
90 90 90
Si 0 0 0""")
    labels = determine_symmetry(silicon, symprec_angstrom=0.01)

    assert labels.space_group_number == 221
    assert perturbation_recovery_frequency(
        silicon, 221, n_trials=10, fractional_half_width=0.0005, seed=42
    ) == 1.0


def test_layer_group_is_reported_separately_from_space_group() -> None:
    mosse = parse_structure_answer("""3.25 3.25 18.23
90 90 120
Mo 0.000 0.000 0.505
S 0.667 0.333 0.589
Se 0.667 0.333 0.411. The miller index is (0 0 1).""")
    labels = determine_symmetry(mosse, symprec_angstrom=0.01)

    assert labels.space_group_number == 156
    assert labels.layer_group_number == 69
