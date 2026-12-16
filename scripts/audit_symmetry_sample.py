"""Run tolerance and coordinate-rounding checks on a small training sample."""

from collections import Counter

from datasets import load_dataset

from symmetrystem.parsing import StructureParseError, parse_structure_answer
from symmetrystem.symmetry import determine_symmetry, perturbation_recovery_frequency

TOLERANCES = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)


def main() -> None:
    """Stream 50 train records, decode their labels, and print sample diagnostics."""
    records = load_dataset(
        "knc6/microscopygpt-c2db-stem", split="train", streaming=True
    ).take(50)
    parsed = []
    failures = []
    for index, row in enumerate(records):
        try:
            parsed.append((index, row["id"], parse_structure_answer(row["answer"])))
        except StructureParseError as exc:
            failures.append((row["id"], str(exc)))

    print(f"sample_size=50 parsed={len(parsed)} parse_failures={len(failures)}")
    for failure in failures:
        print("PARSE_FAILURE", failure)

    space_counts = {tol: Counter() for tol in TOLERANCES}
    layer_counts = {tol: Counter() for tol in TOLERANCES}
    transitions = Counter()
    for index, identifier, structure in parsed:
        labels = {
            tol: determine_symmetry(structure, symprec_angstrom=tol)
            for tol in TOLERANCES
        }
        for tol, label in labels.items():
            space_counts[tol][label.space_group_number] += 1
            layer_counts[tol][label.layer_group_number] += 1
        transitions[tuple(labels[t].space_group_number for t in TOLERANCES)] += 1
        print(
            "LABELS",
            index,
            identifier,
            tuple(labels[t].space_group_number for t in TOLERANCES),
            tuple(labels[t].layer_group_number for t in TOLERANCES),
        )

    for tol in TOLERANCES:
        print("SPACE_GROUP_COUNTS", tol, sorted(space_counts[tol].items(), key=str))
        print("LAYER_GROUP_COUNTS", tol, sorted(layer_counts[tol].items(), key=str))
    print("SPACE_GROUP_TOLERANCE_PATTERNS", transitions)

    perturbations = []
    for index, identifier, structure in parsed[:30]:
        reference = determine_symmetry(structure, symprec_angstrom=0.01)
        if reference.space_group_number is None:
            continue
        recovery = perturbation_recovery_frequency(
            structure,
            reference_space_group=reference.space_group_number,
            n_trials=100,
            fractional_half_width=0.0005,
            symprec_angstrom=0.01,
            seed=42 + index,
        )
        perturbations.append(recovery)
        print("PERTURBATION_RECOVERY", identifier, reference.space_group_number, recovery)
    if perturbations:
        print(
            "PERTURBATION_SUMMARY",
            "n_structures",
            len(perturbations),
            "mean",
            sum(perturbations) / len(perturbations),
            "min",
            min(perturbations),
        )


if __name__ == "__main__":
    main()
