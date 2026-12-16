"""Create a revision-pinned, grouped 80/20 split from training metadata only."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from symmetrystem.parsing import StructureParseError, parse_structure_answer
from symmetrystem.splitting import (
    combine_leakage_groups,
    exact_structure_signature,
    stratified_group_split,
)
from symmetrystem.symmetry import determine_symmetry

DATASET = "knc6/microscopygpt-c2db-stem"
MANIFEST_PATH = Path("reports/splits/train_validation_seed42.json")
REPORT_PATH = Path("reports/train_validation_split.md")


def build_split(limit: int | None = None) -> dict[str, object]:
    """Read only IDs/answers, group related records, and stratify on SG at 0.01 Å."""
    revision = HfApi().dataset_info(DATASET).sha
    stream = load_dataset(
        DATASET,
        split="train",
        streaming=True,
        revision=revision,
    ).select_columns(["id", "answer"])
    rows = stream if limit is None else stream.take(limit)

    records: list[dict[str, object]] = []
    parse_failures: list[dict[str, str]] = []
    for row in rows:
        identifier = str(row.get("id", ""))
        try:
            structure = parse_structure_answer(row["answer"])
            labels = determine_symmetry(structure, symprec_angstrom=0.01)
            counts = Counter(structure.species)
            divisor = gcd(*counts.values())
            reduced_composition = tuple(
                sorted((species, count // divisor) for species, count in counts.items())
            )
            pymatgen_structure = Structure(
                Lattice.from_parameters(
                    *structure.lattice_lengths_angstrom, *structure.lattice_angles_deg
                ),
                structure.species,
                structure.fractional_coordinates,
            )
            records.append(
                {
                    "id": identifier,
                    "structure": structure,
                    "signature": exact_structure_signature(structure),
                    "reduced_composition": reduced_composition,
                    "pymatgen_structure": pymatgen_structure,
                    "space_group": labels.space_group_number,
                    "species_count": structure.species_count,
                    "species": sorted(set(structure.species)),
                }
            )
        except (KeyError, StructureParseError) as exc:
            parse_failures.append({"id": identifier, "error": str(exc)})

    identifiers = [record["id"] for record in records]
    signatures = [record["signature"] for record in records]
    matcher = StructureMatcher(
        ltol=0.02,
        stol=0.10,
        angle_tol=1.0,
        primitive_cell=True,
        scale=False,
        attempt_supercell=False,
    )
    composition_buckets: dict[tuple[tuple[str, int], ...], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        composition_buckets[record["reduced_composition"]].append(index)
    candidate_pair_count = sum(
        len(indices) * (len(indices) - 1) // 2 for indices in composition_buckets.values()
    )
    related_pairs: list[tuple[int, int]] = []
    matcher_failures: list[dict[str, str]] = []
    for indices in composition_buckets.values():
        for offset, left in enumerate(indices):
            for right in indices[offset + 1 :]:
                try:
                    if matcher.fit(
                        records[left]["pymatgen_structure"],
                        records[right]["pymatgen_structure"],
                    ):
                        related_pairs.append((left, right))
                except Exception as exc:  # noqa: BLE001 - record matcher failures per pair
                    matcher_failures.append(
                        {
                            "left_id": identifiers[left],
                            "right_id": identifiers[right],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    groups = combine_leakage_groups(identifiers, signatures, related_pairs)
    labels = [record["space_group"] if record["space_group"] is not None else -1 for record in records]
    train_indices, validation_indices = stratified_group_split(labels, groups)
    train_indices = np.asarray(train_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)

    train_ids = [identifiers[index] for index in train_indices]
    validation_ids = [identifiers[index] for index in validation_indices]
    train_groups = {groups[index] for index in train_indices}
    validation_groups = {groups[index] for index in validation_indices}
    train_signatures = {signatures[index] for index in train_indices}
    validation_signatures = {signatures[index] for index in validation_indices}
    if train_groups & validation_groups or train_signatures & validation_signatures:
        raise RuntimeError("leakage detected between training and validation partitions")

    group_sizes = Counter(groups)
    signature_to_ids: dict[tuple[object, ...], list[str]] = defaultdict(list)
    for identifier, signature in zip(identifiers, signatures, strict=True):
        signature_to_ids[signature].append(identifier)
    exact_duplicate_groups = [ids for ids in signature_to_ids.values() if len(ids) > 1]
    structure_match_pairs = [
        {
            "ids": [identifiers[left], identifiers[right]],
            "exact_signature_match": signatures[left] == signatures[right],
        }
        for left, right in related_pairs
    ]
    near_duplicate_pairs = [
        pair for pair in structure_match_pairs if not pair["exact_signature_match"]
    ]

    def distributions(indices: np.ndarray) -> dict[str, object]:
        selected = [records[index] for index in indices]
        return {
            "records": len(selected),
            "space_group": dict(sorted(Counter(str(r["space_group"]) for r in selected).items())),
            "species_count": dict(sorted(Counter(str(r["species_count"]) for r in selected).items())),
            "element_presence": dict(
                sorted(Counter(symbol for r in selected for symbol in r["species"]).items())
            ),
        }

    result: dict[str, object] = {
        "dataset": DATASET,
        "revision": revision,
        "split_source": "official train only",
        "columns_read": ["id", "answer"],
        "official_test_accessed": False,
        "seed": 42,
        "validation_fraction_target": 0.20,
        "records_read": len(records) + len(parse_failures),
        "parsed_records": len(records),
        "parse_failures": parse_failures,
        "grouping": {
            "material_key_rule": "strip trailing _<NxNxN>_<3-digit view/orientation>",
            "groups": len(group_sizes),
            "records_in_multi_record_groups": sum(size for size in group_sizes.values() if size > 1),
            "largest_group_size": max(group_sizes.values(), default=0),
            "exact_structure_duplicate_groups": exact_duplicate_groups,
            "structure_matcher": {
                "ltol": 0.02,
                "stol": 0.10,
                "angle_tol_deg": 1.0,
                "primitive_cell": True,
                "scale": False,
                "attempt_supercell": False,
                "candidate_pairs_same_reduced_composition": candidate_pair_count,
                "matched_pairs_total": structure_match_pairs,
                "near_duplicate_pairs_with_nonidentical_signature": near_duplicate_pairs,
                "matcher_failures": matcher_failures,
            },
        },
        "train": distributions(train_indices),
        "validation": distributions(validation_indices),
        "class_coverage": {
            "space_groups_missing_from_validation": sorted(
                {str(value) for value in labels}
                - set(distributions(validation_indices)["space_group"])
            ),
            "element_labels_missing_from_validation": sorted(
                {symbol for record in records for symbol in record["species"]}
                - set(distributions(validation_indices)["element_presence"])
            ),
        },
        "train_ids": sorted(train_ids),
        "validation_ids": sorted(validation_ids),
        "group_assignment": {
            identifier: group for identifier, group in zip(identifiers, groups, strict=True)
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_report(result)
    return result


def _write_report(result: dict[str, object]) -> None:
    """Write a readable split summary next to the versioned manifest."""
    grouping = result["grouping"]
    lines = [
        "# Training/validation split audit",
        "",
        f"Dataset revision: `{result['revision']}`  ",
        "Source split: official `train` only; selected columns: `id`, `answer`  ",
        f"Records parsed: {result['parsed_records']}; target validation fraction: 20%; seed: 42",
        "",
        "## Leakage checks",
        "",
        (
            f"Material groups: {grouping['groups']}; records in multi-record groups: "
            f"{grouping['records_in_multi_record_groups']}; largest group: {grouping['largest_group_size']}"
        ),
        (
            f"Exact duplicate structure groups: {len(grouping['exact_structure_duplicate_groups'])}; "
            f"structure-matcher pairs: {len(grouping['structure_matcher']['matched_pairs_total'])}; "
            "near matches with nonidentical signatures: "
            f"{len(grouping['structure_matcher']['near_duplicate_pairs_with_nonidentical_signature'])}"
        ),
        (
            "Exact duplicate signatures include the supplied lattice and order-independent wrapped "
            "species/fractional-coordinate rows at 0.001 precision. The additional pymatgen "
            "StructureMatcher uses the settings in the manifest; its near matches are conservative "
            "grouping candidates, not proof of identical physical structures."
        ),
        "",
        "## Partition sizes and label distributions",
        "",
        f"Training: {result['train']['records']} records. Space groups: `{result['train']['space_group']}`.",
        (
            f"Validation: {result['validation']['records']} records. Space groups: "
            f"`{result['validation']['space_group']}`."
        ),
        f"Species-count labels (train): `{result['train']['species_count']}`",
        f"Species-count labels (validation): `{result['validation']['species_count']}`",
        (
            "Element-presence counts are multi-label record counts; labels absent from validation "
            f"are `{result['class_coverage']['element_labels_missing_from_validation']}`."
        ),
        f"Space-group labels absent from validation: `{result['class_coverage']['space_groups_missing_from_validation']}`.",
        "",
        "## Interpretation",
        "",
        (
            "The 3D space-group label at `symprec=0.01 Å` was used only to stratify the split; it "
            "is not an inference feature and is tolerance-sensitive for some structures. Rare classes "
            "may be absent from validation because stratification is best-effort and whole groups stay together."
        ),
        (
            "Near-match grouping can conservatively merge distinct polymorphs if the tolerances are "
            "too broad. Review reported pairs before interpreting validation metrics."
        ),
        "",
        "Manifest: `reports/splits/train_validation_seed42.json`.",
        "Reproduce with `.venv/bin/python scripts/create_train_validation_split.py`.",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Build a full split, or run a bounded prefix smoke check with --limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
    args = parser.parse_args()
    result = build_split(args.limit)
    print(f"revision={result['revision']}")
    print(
        f"records={result['records_read']} parsed={result['parsed_records']} "
        f"train={result['train']['records']} validation={result['validation']['records']}"
    )
    print("grouping", result["grouping"])
    print("manifest", MANIFEST_PATH)


if __name__ == "__main__":
    main()
