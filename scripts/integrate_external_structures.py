"""Import pinned, approved 2D structure snapshots and audit train/validation overlap.

This script reads only the local JARVIS-DFT-2D and 2DMatPedia files, then reads
the official *train* stream's ID/answer columns for the validation overlap audit.
It never requests the challenge test split or image column.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.structural_library import (
    MATCHER_PARAMETERS,
    add_external_records,
    canonical_structure_hash,
    load_2dmatpedia_json,
    load_jarvis_json,
    parsed_to_pymatgen,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/external_structures"
DATABASE = ROOT / "artifacts/structural_library/internal_training.sqlite"
REPORT = ROOT / "reports/structural_library"
JARVIS_REVISION = "10.6084/m9.figshare.6815705.v8"
MATPEDIA_REVISION = "10.6084/m9.figshare.7699910.v3"
DATASET = "knc6/microscopygpt-c2db-stem"
SPLIT_MANIFEST = ROOT / "reports/splits/train_validation_seed42.json"


def _read_external_records():
    jarvis_json = CACHE / "d2-12-12-2022.json"
    if not jarvis_json.exists():
        with zipfile.ZipFile(CACHE / "jarvis_dft_2d_v8.zip") as archive:
            archive.extract("d2-12-12-2022.json", CACHE)
    jarvis = load_jarvis_json(jarvis_json, dataset_revision=JARVIS_REVISION)
    matpedia = load_2dmatpedia_json(
        CACHE / "2dmatpedia_v3.json", dataset_revision=MATPEDIA_REVISION
    )
    return jarvis, matpedia


def _hash_and_match_audit(jarvis, matpedia) -> dict[str, Any]:
    """Compare external source cells to train and validation cells, never test."""
    import sqlite3

    matcher = StructureMatcher(**MATCHER_PARAMETERS)
    external = [*jarvis, *matpedia]
    external_by_composition: dict[tuple[tuple[str, int], ...], list[Any]] = defaultdict(list)
    external_hashes: dict[str, list[Any]] = defaultdict(list)
    for record in external:
        counts = Counter(str(site.specie.symbol) for site in record.structure)
        from math import gcd

        divisor = gcd(*counts.values())
        composition = tuple(sorted((symbol, count // divisor) for symbol, count in counts.items()))
        external_by_composition[composition].append(record)
        external_hashes[canonical_structure_hash(record.structure)].append(record)

    REPORT.mkdir(parents=True, exist_ok=True)
    overlap_path = REPORT / "external_structure_overlaps.csv"
    overlap_rows: list[dict[str, str]] = []
    exact_train: set[str] = set()
    matcher_train: set[str] = set()
    con = sqlite3.connect(DATABASE)
    try:
        for prototype_id, full_json in con.execute(
            "SELECT prototype_id, full_structure_json FROM prototypes WHERE prototype_id LIKE 'internal-%'"
        ):
            structure = Structure.from_dict(json.loads(full_json))
            hash_hits = external_hashes.get(canonical_structure_hash(structure), [])
            candidate_records = external_by_composition.get(
                _composition_key(structure), []
            )
            matched_ids: set[tuple[str, str]] = set()
            for record in candidate_records:
                if matcher.fit(structure, record.structure):
                    matched_ids.add((record.source, record.source_record_id))
                    matcher_train.add(record.source + ":" + record.source_record_id)
            for record in hash_hits:
                exact_train.add(record.source + ":" + record.source_record_id)
            for source, source_id in sorted(matched_ids):
                overlap_rows.append(
                    {
                        "split": "internal_train",
                        "internal_id": prototype_id,
                        "external_source": source,
                        "external_id": source_id,
                        "match_type": "exact_fingerprint"
                        if any(r.source == source and r.source_record_id == source_id for r in hash_hits)
                        else "structure_matcher",
                    }
                )
    finally:
        con.close()

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    validation_ids = set(manifest["validation_ids"])
    train_ids = set(manifest["train_ids"])
    if train_ids & validation_ids or manifest.get("official_test_accessed") is not False:
        raise RuntimeError("split manifest failed its official-train-only safeguards")
    from datasets import load_dataset

    validation_seen: set[str] = set()
    validation_exact: set[str] = set()
    validation_matcher: set[str] = set()
    stream = load_dataset(
        DATASET, split="train", streaming=True, revision=manifest["revision"]
    ).select_columns(["id", "answer"])
    for row in stream:
        identifier = str(row["id"])
        if identifier not in validation_ids:
            continue
        validation_seen.add(identifier)
        target = parsed_to_pymatgen(parse_structure_answer(row["answer"]))
        hash_hits = external_hashes.get(canonical_structure_hash(target), [])
        candidate_records = external_by_composition.get(_composition_key(target), [])
        matched_ids: set[tuple[str, str]] = set()
        for record in candidate_records:
            if matcher.fit(target, record.structure):
                matched_ids.add((record.source, record.source_record_id))
                validation_matcher.add(record.source + ":" + record.source_record_id)
        for record in hash_hits:
            validation_exact.add(record.source + ":" + record.source_record_id)
        for source, source_id in sorted(matched_ids):
            overlap_rows.append(
                {
                    "split": "validation",
                    "internal_id": identifier,
                    "external_source": source,
                    "external_id": source_id,
                    "match_type": "exact_fingerprint"
                    if any(r.source == source and r.source_record_id == source_id for r in hash_hits)
                    else "structure_matcher",
                }
            )
    if validation_seen != validation_ids:
        raise RuntimeError(
            f"validation overlap audit saw {len(validation_seen)}/{len(validation_ids)} IDs"
        )

    fields = ["split", "internal_id", "external_source", "external_id", "match_type"]
    with overlap_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(overlap_rows)
    return {
        "official_test_accessed": False,
        "overlap_method": "exact rounded source-cell fingerprint and pymatgen StructureMatcher with same reduced composition; ltol=0.02, stol=0.10, angle_tol=1 degree, primitive cells, no scaling/supercells",
        "internal_train_external_exact_pairs": len(exact_train),
        "internal_train_external_matcher_external_ids": len(matcher_train),
        "validation_ids_audited": len(validation_seen),
        "validation_external_exact_ids": len(validation_exact),
        "validation_external_matcher_external_ids": len(validation_matcher),
        "validation_ids_with_any_external_match": len(
            {row["internal_id"] for row in overlap_rows if row["split"] == "validation"}
        ),
        "overlap_csv": str(overlap_path.relative_to(ROOT)),
        "caveat": "This audits overlap with the official train split only. No access to official test structures was made; test-set overlap cannot be measured here.",
    }


def _composition_key(structure: Structure) -> tuple[tuple[str, int], ...]:
    from math import gcd

    counts = Counter(str(site.specie.symbol) for site in structure)
    divisor = gcd(*counts.values())
    return tuple(sorted((symbol, count // divisor) for symbol, count in counts.items()))


def _source_summaries() -> dict[str, Any]:
    import sqlite3
    from collections import defaultdict

    connection = sqlite3.connect(DATABASE)
    summaries: dict[str, Any] = {}
    mismatch_rows: list[dict[str, Any]] = []
    try:
        rows = connection.execute(
            """SELECT s.source_name, s.source_record_id, p.formula, p.space_group_number,
                      p.lattice_geometry_json, s.source_metadata_json
               FROM source_records s JOIN prototypes p USING(prototype_id)
               WHERE s.source_split='external'"""
        )
        gathered: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "computed_sg_counts": Counter(), "reported_label_mismatches": 0,
                     "reported_labels_present": 0, "c_is_longest_axis_count": 0,
                     "lengths": [], "angles": []}
        )
        for source, source_id, formula, computed_sg, geometry_json, source_json in rows:
            summary = gathered[source]
            summary["count"] += 1
            summary["computed_sg_counts"][str(computed_sg)] += 1
            reported = json.loads(source_json).get("reported_space_group_number")
            if reported is not None:
                summary["reported_labels_present"] += 1
                try:
                    mismatch = int(reported) != int(computed_sg)
                    summary["reported_label_mismatches"] += int(mismatch)
                except (TypeError, ValueError):
                    mismatch = True
                    summary["reported_label_mismatches"] += 1
            geometry = json.loads(geometry_json)
            summary["lengths"].append(geometry["lengths_angstrom"])
            summary["angles"].append(geometry["angles_degree"])
            summary["c_is_longest_axis_count"] += int(
                geometry["lengths_angstrom"][2] == max(geometry["lengths_angstrom"])
            )
            if reported is not None and mismatch:
                mismatch_rows.append(
                    {
                        "source": source,
                        "source_record_id": source_id,
                        "formula": formula,
                        "reported_space_group_number": reported,
                        "computed_space_group_number": computed_sg,
                        "a_angstrom": geometry["lengths_angstrom"][0],
                        "b_angstrom": geometry["lengths_angstrom"][1],
                        "c_angstrom": geometry["lengths_angstrom"][2],
                        "alpha_degree": geometry["angles_degree"][0],
                        "beta_degree": geometry["angles_degree"][1],
                        "gamma_degree": geometry["angles_degree"][2],
                    }
                )
        for source, summary in gathered.items():
            lengths = summary.pop("lengths")
            angles = summary.pop("angles")
            summary["computed_sg_counts"] = dict(summary["computed_sg_counts"])
            summary["lattice_parameter_ranges"] = {
                key: [float(min(values)), float(max(values))]
                for key, values in zip(("a", "b", "c"), zip(*lengths, strict=True), strict=True)
            }
            summary["lattice_angle_ranges"] = {
                key: [float(min(values)), float(max(values))]
                for key, values in zip(
                    ("alpha", "beta", "gamma"), zip(*angles, strict=True), strict=True
                )
            }
            summaries[source] = summary
    finally:
        connection.close()
    mismatch_path = REPORT / "external_symmetry_label_mismatches.csv"
    fields = list(mismatch_rows[0]) if mismatch_rows else []
    if fields:
        with mismatch_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(mismatch_rows)
    return summaries


def _exact_match_source_pairs() -> dict[str, int]:
    import sqlite3

    connection = sqlite3.connect(DATABASE)
    try:
        rows = connection.execute(
            """SELECT left_source.source_name, right_source.source_name, COUNT(*)
               FROM structure_matches AS m
               JOIN source_records left_source ON left_source.prototype_id=m.left_prototype_id
               JOIN source_records right_source ON right_source.prototype_id=m.right_prototype_id
               WHERE m.match_type='exact_fingerprint'
               GROUP BY left_source.source_name, right_source.source_name"""
        ).fetchall()
    finally:
        connection.close()
    return {f"{left}::{right}": int(count) for left, right, count in rows}


def _plot_source_coverage(summaries: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    names = list(summaries)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(names, [summaries[name]["count"] for name in names], color=["#277DA1", "#F9844A"])
    axes[0].set_ylabel("Structure records")
    axes[0].set_title("Imported external source coverage")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.25)
    group_totals = Counter()
    for summary in summaries.values():
        group_totals.update(summary["computed_sg_counts"])
    common_groups = [int(group) for group, _ in group_totals.most_common(8)]
    x = list(range(len(common_groups)))
    width = 0.8 / len(names)
    for index, name in enumerate(names):
        values = [summaries[name]["computed_sg_counts"].get(str(group), 0) for group in common_groups]
        axes[1].bar(
            [position + index * width for position in x],
            values,
            width=width,
            label=name,
            color=("#277DA1", "#F9844A")[index],
        )
    axes[1].set_xticks([position + width * (len(names) - 1) / 2 for position in x], common_groups)
    axes[1].set_xlabel("Computed space-group number")
    axes[1].set_ylabel("Structure records")
    axes[1].set_title("Most common computed groups")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    # Plot source-level ranges of a and b; these are useful geometry diagnostics,
    # while c includes vacuum and must be interpreted cautiously.
    parameter_colors = {"a": "#277DA1", "b": "#F9844A", "c": "#43AA8B"}
    ticks = []
    tick_labels = []
    for index, name in enumerate(names):
        ranges = summaries[name]["lattice_parameter_ranges"]
        for offset, axis in enumerate(("a", "b", "c")):
            low, high = ranges[axis]
            x_position = index * 3 + offset
            ticks.append(x_position)
            label = {"jarvis_dft_2d": "JARVIS", "2dmatpedia": "2DMatPedia"}.get(name, name)
            tick_labels.append(f"{label} {axis}")
            axes[2].plot([x_position, x_position], [low, high], linewidth=5, alpha=0.72,
                         color=parameter_colors[axis])
            axes[2].scatter([x_position, x_position], [low, high], s=18,
                            color=parameter_colors[axis])
    axes[2].set_xticks(ticks, tick_labels)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_ylabel("Lattice length (Å)")
    axes[2].set_title("Source-cell length ranges (a, b, c)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].plot([], [], color=parameter_colors["a"], linewidth=5, label="a")
    axes[2].plot([], [], color=parameter_colors["b"], linewidth=5, label="b")
    axes[2].plot([], [], color=parameter_colors["c"], linewidth=5, label="c")
    axes[2].legend(title="Cell axis", fontsize=8)
    axes[2].text(0.02, 0.98, "c often includes vacuum", transform=axes[2].transAxes,
                 ha="left", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "external_source_coverage.png", dpi=180)
    plt.close(fig)


def run() -> dict[str, Any]:
    if not DATABASE.exists():
        raise FileNotFoundError(f"Build the internal training library first: {DATABASE}")
    jarvis, matpedia = _read_external_records()
    started = time.perf_counter()
    imported = add_external_records(DATABASE, [*jarvis, *matpedia])
    import_seconds = time.perf_counter() - started
    overlap = _hash_and_match_audit(jarvis, matpedia)
    source_summaries = _source_summaries()
    _plot_source_coverage(source_summaries)
    checksum = {}
    for name in ("2dmatpedia_v3.json", "d2-12-12-2022.json"):
        path = CACHE / name
        checksum[name] = {
            "bytes": path.stat().st_size,
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
        }
    report = {
        "database": str(DATABASE.relative_to(ROOT)),
        "official_test_accessed": False,
        "sources": {
            "jarvis_dft_2d": {
                "citation": "JARVIS-DFT-2D Figshare v8",
                "doi": JARVIS_REVISION,
                "records_parsed": len(jarvis),
                "checksum": checksum["d2-12-12-2022.json"],
                "license": "Figshare record has no license field; cite source; dataset-specific reuse license remains unverified.",
            },
            "2dmatpedia": {
                "citation": "2DMatPedia Figshare v3",
                "doi": MATPEDIA_REVISION,
                "records_parsed": len(matpedia),
                "checksum": checksum["2dmatpedia_v3.json"],
                "license": "Figshare record has no license field; cite source; dataset-specific reuse license remains unverified.",
            },
        },
        "import": imported,
        "import_runtime_seconds": import_seconds,
        "source_summaries": source_summaries,
        "exact_fingerprint_pairs_by_source": _exact_match_source_pairs(),
        "symmetry_label_policy": "Computed labels from the SymmetrySTEM symmetry procedure drive search. Database-reported space-group numbers are retained separately; disagreements are not overwritten.",
        "symmetry_label_mismatch_csv": "reports/structural_library/external_symmetry_label_mismatches.csv",
        "overlap_audit": overlap,
        "visualization": "reports/structural_library/external_source_coverage.png",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "external_integration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
