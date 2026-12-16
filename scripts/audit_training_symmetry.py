"""Audit parsed structures and symmetry labels without loading image columns."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from symmetrystem.parsing import StructureParseError, parse_structure_answer
from symmetrystem.symmetry import determine_symmetry, perturbation_recovery_frequency

DATASET = "knc6/microscopygpt-c2db-stem"
TOLERANCES = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)
REPORT = Path("reports/dataset_symmetry_audit.json")


def _stable_seed(identifier: str, base_seed: int = 42) -> int:
    """Derive a stable per-record random seed independent of Python hash salt."""
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:4], "big")


def audit(limit: int | None = None) -> dict[str, object]:
    """Stream the training split's ID and answer columns and summarize labels."""
    info = HfApi().dataset_info(DATASET)
    revision = info.sha
    stream = load_dataset(
        DATASET,
        split="train",
        streaming=True,
        revision=revision,
    ).select_columns(["id", "answer"])
    rows = stream if limit is None else stream.take(limit)

    parsed_records: list[tuple[str, object]] = []
    parse_failures: list[dict[str, str]] = []
    total_records = 0
    for row in rows:
        total_records += 1
        identifier = str(row.get("id", ""))
        try:
            parsed_records.append((identifier, parse_structure_answer(row["answer"])))
        except (KeyError, StructureParseError) as exc:
            parse_failures.append({"id": identifier, "error": str(exc)})

    species_count_counts = Counter(structure.species_count for _, structure in parsed_records)
    atom_count_counts = Counter(structure.atom_count for _, structure in parsed_records)
    element_presence_counts = Counter(
        symbol for _, structure in parsed_records for symbol in set(structure.species)
    )

    space_counts = {tol: Counter() for tol in TOLERANCES}
    layer_counts = {tol: Counter() for tol in TOLERANCES}
    transitions: Counter[tuple[int | None, ...]] = Counter()
    layer_transitions: Counter[tuple[int | None, ...]] = Counter()
    unstable_records: list[dict[str, object]] = []
    layer_unstable_records: list[dict[str, object]] = []
    symmetry_failures: list[dict[str, object]] = []
    longest_axis_counts: Counter[int] = Counter()
    vacuum_ratios: list[float] = []
    for identifier, structure in parsed_records:
        ordered_lengths = sorted(structure.lattice_lengths_angstrom, reverse=True)
        longest_axis_counts[structure.lattice_lengths_angstrom.index(ordered_lengths[0])] += 1
        vacuum_ratios.append(ordered_lengths[0] / ordered_lengths[1])
        by_tolerance = {}
        for tolerance in TOLERANCES:
            labels = determine_symmetry(structure, symprec_angstrom=tolerance)
            by_tolerance[tolerance] = labels
            space_counts[tolerance][labels.space_group_number] += 1
            layer_counts[tolerance][labels.layer_group_number] += 1
            if labels.space_group_number is None or labels.layer_group_number is None:
                symmetry_failures.append(
                    {"id": identifier, "symprec_angstrom": tolerance, **asdict(labels)}
                )
        pattern = tuple(by_tolerance[t].space_group_number for t in TOLERANCES)
        layer_pattern = tuple(by_tolerance[t].layer_group_number for t in TOLERANCES)
        transitions[pattern] += 1
        layer_transitions[layer_pattern] += 1
        if len(set(pattern)) > 1:
            unstable_records.append(
                {
                    "id": identifier,
                    "space_group_by_tolerance": {
                        str(t): by_tolerance[t].space_group_number for t in TOLERANCES
                    },
                    "layer_group_by_tolerance": {
                        str(t): by_tolerance[t].layer_group_number for t in TOLERANCES
                    },
                }
            )
        if len(set(layer_pattern)) > 1:
            layer_unstable_records.append(
                {
                    "id": identifier,
                    "layer_group_by_tolerance": {
                        str(t): by_tolerance[t].layer_group_number for t in TOLERANCES
                    },
                }
            )

    pairwise_space_changes = {}
    pairwise_layer_changes = {}
    for left_index, left in enumerate(TOLERANCES):
        for right_index in range(left_index + 1, len(TOLERANCES)):
            right = TOLERANCES[right_index]
            changed = sum(
                count
                for pattern, count in transitions.items()
                if pattern[left_index] != pattern[right_index]
            )
            pairwise_space_changes[f"{left:.3f}_to_{right:.3f}"] = changed
            layer_changed = sum(
                count
                for pattern, count in layer_transitions.items()
                if pattern[left_index] != pattern[right_index]
            )
            pairwise_layer_changes[f"{left:.3f}_to_{right:.3f}"] = layer_changed

    perturbation_records = []
    representative = sorted(
        parsed_records,
        key=lambda record: hashlib.sha256(record[0].encode("utf-8")).digest(),
    )[: min(30, len(parsed_records))]
    for identifier, structure in representative:
        reference = determine_symmetry(structure, symprec_angstrom=0.01)
        if reference.space_group_number is None:
            continue
        recovery = perturbation_recovery_frequency(
            structure,
            reference_space_group=reference.space_group_number,
            n_trials=100,
            fractional_half_width=0.0005,
            symprec_angstrom=0.01,
            seed=_stable_seed(identifier),
        )
        perturbation_records.append(
            {
                "id": identifier,
                "reference_space_group": reference.space_group_number,
                "exact_label_retention": recovery,
            }
        )

    report: dict[str, object] = {
        "dataset": DATASET,
        "revision": revision,
        "split": "train",
        "columns_read": ["id", "answer"],
        "limit": limit,
        "records_seen": total_records,
        "parsed_records": len(parsed_records),
        "parse_failures": parse_failures,
        "supplied_cell_species_count_distribution": {
            str(k): v for k, v in sorted(species_count_counts.items())
        },
        "supplied_cell_atom_count_distribution": {
            str(k): v for k, v in sorted(atom_count_counts.items())
        },
        "element_presence_record_counts": dict(sorted(element_presence_counts.items())),
        "symprec_angstrom": list(TOLERANCES),
        "angle_tolerance_deg_space_group": -1.0,
        "layer_aperiodic_axis": 2,
        "layer_axis_feasibility": {
            "longest_lattice_axis_counts_0_1_2": {
                str(axis): longest_axis_counts[axis] for axis in range(3)
            },
            "records_with_axis_2_longest": longest_axis_counts[2],
            "longest_to_second_longest_length_ratio_min": min(vacuum_ratios),
            "longest_to_second_longest_length_ratio_median": sorted(vacuum_ratios)[
                len(vacuum_ratios) // 2
            ],
        },
        "space_group_counts": {
            str(t): {str(k): v for k, v in sorted(space_counts[t].items(), key=str)}
            for t in TOLERANCES
        },
        "layer_group_counts": {
            str(t): {str(k): v for k, v in sorted(layer_counts[t].items(), key=str)}
            for t in TOLERANCES
        },
        "records_stable_across_all_tolerances": len(parsed_records) - len(unstable_records),
        "records_tolerance_sensitive": unstable_records,
        "layer_records_stable_across_all_tolerances": len(parsed_records)
        - len(layer_unstable_records),
        "layer_records_tolerance_sensitive": layer_unstable_records,
        "pairwise_space_group_change_counts": pairwise_space_changes,
        "pairwise_layer_group_change_counts": pairwise_layer_changes,
        "symmetry_failures": symmetry_failures,
        "perturbation": {
            "method": "independent uniform fractional-coordinate jitter; fixed lattice",
            "half_width_fractional": 0.0005,
            "symprec_angstrom": 0.01,
            "n_trials_per_structure": 100,
            "representative_records": perturbation_records,
        },
        "caveat": "Stability and perturbation retention do not establish physical label correctness.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_lines = [
        "# Training structure and symmetry audit",
        "",
        f"Dataset: `{DATASET}`  ",
        f"Revision: `{revision}`  ",
        f"Split: `train`; fields read: `id`, `answer`; records: {total_records}  ",
        (
            f"Parsed: {len(parsed_records)}; parse failures: {len(parse_failures)}; "
            f"spglib returned no label: {len(symmetry_failures)}"
        ),
        "",
        "## Interpretation",
        "",
        (
            f"{report['records_stable_across_all_tolerances']} of {len(parsed_records)} records "
            f"kept one space-group number across all six tolerances; "
            f"{len(unstable_records)} changed at least once. Stability is not proof of correctness."
        ),
        (
            f"Layer-group labels were stable across all tolerances for "
            f"{report['layer_records_stable_across_all_tolerances']} of {len(parsed_records)} "
            f"records; {len(layer_unstable_records)} changed at least once. Between 0.01 and "
            f"0.02 Å, {pairwise_layer_changes['0.010_to_0.020']} records changed layer-group label."
        ),
        (
            f"The longest supplied lattice axis was axis 2 for {longest_axis_counts[2]} of "
            f"{len(parsed_records)} records; the minimum longest/second-longest length ratio "
            f"was {min(vacuum_ratios):.3f}. Layer labels use axis 2 as aperiodic, so verify "
            "that this geometric indicator agrees with physical slab orientation."
        ),
        (
            "Layer groups were calculated separately with the third axis treated as aperiodic. "
            "The cell convention and printed coordinate precision remain assumptions."
        ),
        (
            f"Between 0.01 and 0.02 Å, {pairwise_space_changes['0.010_to_0.020']} records "
            f"({pairwise_space_changes['0.010_to_0.020'] / len(parsed_records):.1%}) changed "
            "space-group label; therefore the provisional 0.01 Å label should not be used as "
            "a hard constraint without uncertainty handling."
        ),
        "",
        "### Pairwise space-group changes",
        "",
        "Counts show records whose labels differ between each pair of tolerances.",
        "",
        "| tolerance pair (Å) | changed records |",
        "|---|---:|",
    ]
    for pair, changed_count in pairwise_space_changes.items():
        markdown_lines.append(f"| {pair.replace('_to_', ' → ')} | {changed_count} |")
    markdown_lines.extend(
        [
            "",
        "## Space-group counts by `symprec` (Å)",
        "",
        "| symprec | group: count |",
        "|---:|---|",
        ]
    )
    for tolerance in TOLERANCES:
        counts_text = ", ".join(
            f"{group}: {count}"
            for group, count in sorted(space_counts[tolerance].items(), key=lambda item: str(item[0]))
        )
        markdown_lines.append(f"| {tolerance:.3f} | {counts_text} |")
    markdown_lines.extend(
        [
            "",
            "## Layer-group counts by `symprec` (Å)",
            "",
            "| symprec | group: count |",
            "|---:|---|",
        ]
    )
    for tolerance in TOLERANCES:
        counts_text = ", ".join(
            f"{group}: {count}"
            for group, count in sorted(layer_counts[tolerance].items(), key=lambda item: str(item[0]))
        )
        markdown_lines.append(f"| {tolerance:.3f} | {counts_text} |")
    markdown_lines.extend(
        [
            "",
            "## Supplied-cell counts",
            "",
            f"Distinct elements per supplied cell: `{dict(sorted(species_count_counts.items()))}`",
            f"Sites per supplied cell: `{dict(sorted(atom_count_counts.items()))}`",
            (
                "Element presence counts are in the JSON report. These answer-derived values are "
                "training labels, not inference inputs."
            ),
            "",
            "## Coordinate perturbation probe",
            "",
            (
                "A deterministic 30-record subset was perturbed independently by ±0.0005 in "
                "fractional coordinates, with fixed lattice and 100 trials per structure. "
            ),
            (
                f"Mean exact-label retention: "
                f"{sum(item['exact_label_retention'] for item in perturbation_records) / len(perturbation_records):.3f}. "
                "This measures sensitivity to added jitter, not correctness against unrounded ground truth."
            ),
            "",
            (
                "Detailed per-record tolerance transitions and layer-group counts are in "
                "`dataset_symmetry_audit.json`."
            ),
            "",
            "## Reproduction",
            "",
            (
                "Run `.venv/bin/python scripts/audit_training_symmetry.py`. The script pins the "
                "dataset revision and selects only `id` and `answer`."
            ),
        ]
    )
    REPORT.with_suffix(".md").write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Run a full training metadata audit, or a bounded prefix with --limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="audit only the first N training rows")
    args = parser.parse_args()
    result = audit(args.limit)
    print(f"revision={result['revision']}")
    print(
        f"records={result['records_seen']} parsed={result['parsed_records']} "
        f"parse_failures={len(result['parse_failures'])} "
        f"symmetry_failures={len(result['symmetry_failures'])}"
    )
    print(
        f"tolerance_stable={result['records_stable_across_all_tolerances']} "
        f"tolerance_sensitive={len(result['records_tolerance_sensitive'])}"
    )
    print("SPECIES_COUNT_DISTRIBUTION", result["supplied_cell_species_count_distribution"])
    print("ATOM_COUNT_DISTRIBUTION", result["supplied_cell_atom_count_distribution"])
    for tolerance, counts in result["space_group_counts"].items():
        print("SPACE_GROUP_COUNTS", tolerance, counts)
    print("report=reports/dataset_symmetry_audit.json")


if __name__ == "__main__":
    main()
