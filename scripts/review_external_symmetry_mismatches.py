"""Summarize external space-group label disagreements without changing the DB."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from pymatgen.core import Structure

from symmetrystem.parsing import ParsedStructure
from symmetrystem.symmetry import determine_symmetry

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "artifacts/structural_library/internal_training.sqlite"
MISMATCH_CSV = ROOT / "reports/structural_library/external_symmetry_label_mismatches.csv"
OUT = ROOT / "reports/structural_library/symmetry_mismatch_review"
TOLERANCES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
REPRESENTATIVES = (
    ("jarvis_dft_2d", "JVASP-60237", "small distortion; source SG returns at 0.05 Å"),
    ("2dmatpedia", "2dm-87", "most common 12→2 transition; source SG returns at 0.3 Å"),
    ("2dmatpedia", "2dm-4", "166→12 transition; source SG returns at 0.3 Å"),
)


def _parsed_from_structure(structure: Structure, source: str, record_id: str) -> ParsedStructure:
    if any(not site.is_ordered for site in structure):
        raise ValueError(f"{source}:{record_id} contains partially occupied sites")
    return ParsedStructure(
        lattice_lengths_angstrom=tuple(float(v) for v in structure.lattice.abc),
        lattice_angles_deg=tuple(float(v) for v in structure.lattice.angles),
        species=tuple(str(site.specie.symbol) for site in structure),
        atomic_numbers=tuple(int(site.specie.Z) for site in structure),
        fractional_coordinates=tuple(
            tuple(float(value) for value in site.frac_coords) for site in structure
        ),
        raw_answer=f"external:{source}:{record_id}",
    )


def _load_structure(connection: sqlite3.Connection, source: str, record_id: str):
    row = connection.execute(
        """SELECT p.full_structure_json, p.symmetry_metadata_json,
                  p.lattice_geometry_json, s.source_metadata_json
           FROM prototypes p JOIN source_records s USING(prototype_id)
           WHERE s.source_name=? AND s.source_record_id=?""",
        (source, record_id),
    ).fetchone()
    if row is None:
        raise KeyError(f"record not found: {source}:{record_id}")
    structure, symmetry, lattice, metadata = (json.loads(value) for value in row)
    return Structure.from_dict(structure), symmetry, lattice, metadata


def _audit_tolerances(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    detailed = []
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    with sqlite3.connect(DATABASE) as connection:
        for row in rows:
            structure, _, _, _ = _load_structure(
                connection, row["source"], row["source_record_id"]
            )
            parsed = _parsed_from_structure(
                structure, row["source"], row["source_record_id"]
            )
            reported = int(row["reported_space_group_number"])
            result = {
                "source": row["source"],
                "source_record_id": row["source_record_id"],
                "formula": row["formula"],
                "reported_space_group_number": reported,
                "computed_at_0p01": int(row["computed_space_group_number"]),
            }
            for tolerance in TOLERANCES:
                label = determine_symmetry(
                    parsed,
                    symprec_angstrom=tolerance,
                    angle_tolerance_deg=-1,
                    aperiodic_axis=2,
                ).space_group_number
                result[f"computed_at_{tolerance:g}_angstrom"] = label
                totals[row["source"]][f"matches_at_{tolerance:g}"] += int(
                    label == reported
                )
            totals[row["source"]]["count"] += 1
            detailed.append(result)
    summary = {
        source: {
            "mismatch_records": counter["count"],
            "reported_label_recovered_by_tolerance": {
                f"{tolerance:g}_angstrom": {
                    "count": counter[f"matches_at_{tolerance:g}"],
                    "fraction": counter[f"matches_at_{tolerance:g}"] / counter["count"],
                }
                for tolerance in TOLERANCES
            },
        }
        for source, counter in totals.items()
    }
    return detailed, summary


def _representative_rows() -> list[dict[str, Any]]:
    output = []
    with sqlite3.connect(DATABASE) as connection:
        for source, record_id, reason in REPRESENTATIVES:
            structure, symmetry, lattice, metadata = _load_structure(
                connection, source, record_id
            )
            reported = metadata.get("reported_space_group_number")
            computed = symmetry["space_group_number"]
            parsed = _parsed_from_structure(structure, source, record_id)
            sweep = []
            for tolerance in TOLERANCES:
                label = determine_symmetry(
                    parsed,
                    symprec_angstrom=tolerance,
                    angle_tolerance_deg=-1,
                    aperiodic_axis=2,
                ).space_group_number
                sweep.append({"symprec_angstrom": tolerance, "space_group_number": label})
            output.append(
                {
                    "source": source,
                    "source_record_id": record_id,
                    "formula": structure.composition.reduced_formula,
                    "reason_selected": reason,
                    "reported_space_group_number": reported,
                    "reported_space_group_symbol": metadata.get(
                        "reported_space_group_symbol"
                    ),
                    "computed_space_group_number_at_0p01": computed,
                    "computed_space_group_symbol_at_0p01": symmetry[
                        "international_symbol"
                    ],
                    "number_of_sites": len(structure),
                    "species": sorted(
                        {str(site.specie.symbol) for site in structure}
                    ),
                    "lattice_lengths_angstrom": lattice["lengths_angstrom"],
                    "lattice_angles_degree": lattice["angles_degree"],
                    "symmetry_reliability_in_stored_sweep": symmetry["reliability"][
                        "status"
                    ],
                    "extended_tolerance_sweep": sweep,
                    "fractional_coordinates": [
                        [float(x) for x in site.frac_coords] for site in structure
                    ],
                    "site_species": [str(site.specie.symbol) for site in structure],
                }
            )
    return output


def _plot_patterns(
    transitions: dict[str, Counter[tuple[int, int]]],
    tolerance_summary: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    matpedia_top = transitions.get("2dmatpedia", Counter()).most_common(10)
    labels = [f"{reported} → {computed}" for (reported, computed), _ in matpedia_top]
    counts = [count for _, count in matpedia_top]
    axes[0].barh(list(reversed(labels)), list(reversed(counts)), color="#F9844A")
    axes[0].set_xlabel("Number of records")
    axes[0].set_title("Most common 2DMatPedia label changes")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].set_axisbelow(True)

    for source, summary in tolerance_summary.items():
        xs = list(TOLERANCES)
        ys = [
            summary["reported_label_recovered_by_tolerance"][f"{value:g}_angstrom"][
                "fraction"
            ]
            * 100
            for value in xs
        ]
        label = "JARVIS-DFT-2D" if source == "jarvis_dft_2d" else "2DMatPedia"
        axes[1].plot(xs, ys, marker="o", label=label)
    axes[1].set_xscale("log")
    axes[1].set_xticks(TOLERANCES, [f"{v:g}" for v in TOLERANCES])
    axes[1].set_xlabel("symprec (Å; diagnostic only)")
    axes[1].set_ylabel("Mismatches whose reported SG reappears (%)")
    axes[1].set_title("Reported-label recovery at wider tolerances")
    axes[1].set_ylim(-3, 103)
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "mismatch_patterns.png", dpi=180)
    plt.close(fig)


def _plot_representatives(representatives: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, len(representatives), figsize=(14, 4.5))
    palette = plt.get_cmap("tab10")
    for axis, record in zip(axes, representatives, strict=True):
        colors = {
            symbol: palette(index)
            for index, symbol in enumerate(record["species"])
        }
        # Show a 2x2 periodic tiling in the source fractional a/b coordinates.
        # Site labels retain species identity where projected columns overlap.
        grouped: dict[tuple[float, float], set[str]] = defaultdict(set)
        for site, symbol in zip(
            record["fractional_coordinates"],
            record["site_species"],
            strict=True,
        ):
            grouped[(round(site[0] % 1, 4), round(site[1] % 1, 4))].add(symbol)
        for dx in (0, 1):
            for dy in (0, 1):
                for (x, y), symbols in grouped.items():
                    axis.scatter(
                        x + dx,
                        y + dy,
                        s=95,
                        color=next(colors[symbol] for symbol in sorted(symbols)),
                        edgecolor="black",
                        linewidth=0.5,
                        zorder=2,
                    )
                    axis.text(
                        x + dx,
                        y + dy + 0.07,
                        "/".join(sorted(symbols)),
                        ha="center",
                        fontsize=7,
                    )
        axis.axvline(1, color="gray", linewidth=0.7, alpha=0.5)
        axis.axhline(1, color="gray", linewidth=0.7, alpha=0.5)
        axis.set_xlim(-0.05, 2.05)
        axis.set_ylim(-0.05, 2.05)
        axis.set_aspect("equal")
        axis.set_xlabel("fractional a coordinate")
        axis.set_ylabel("fractional b coordinate")
        axis.set_title(
            f"{record['source_record_id']}  {record['formula']}\n"
            f"reported SG {record['reported_space_group_number']} → "
            f"computed {record['computed_space_group_number_at_0p01']}"
        )
    fig.suptitle("Representative source-cell projections (2×2 periodic tiling)")
    fig.tight_layout()
    fig.savefig(OUT / "representative_projected_structures.png", dpi=180)
    plt.close(fig)


def run() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(MISMATCH_CSV.open(encoding="utf-8")))
    transitions: dict[str, Counter[tuple[int, int]]] = defaultdict(Counter)
    for row in rows:
        transitions[row["source"]][
            (
                int(row["reported_space_group_number"]),
                int(row["computed_space_group_number"]),
            )
        ] += 1
    transition_rows = []
    for source, counts in transitions.items():
        for (reported, computed), count in counts.most_common():
            transition_rows.append(
                {
                    "source": source,
                    "reported_space_group_number": reported,
                    "computed_space_group_number": computed,
                    "count": count,
                }
            )
    with (OUT / "transition_counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(transition_rows[0]))
        writer.writeheader()
        writer.writerows(transition_rows)

    detailed, tolerance_summary = _audit_tolerances(rows)
    with (OUT / "extended_tolerance_sweep.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed[0]))
        writer.writeheader()
        writer.writerows(detailed)
    representatives = _representative_rows()
    json_representatives = []
    for record in representatives:
        json_representatives.append(
            {key: value for key, value in record.items() if key != "fractional_coordinates"}
        )
    (OUT / "representative_structures.json").write_text(
        json.dumps(json_representatives, indent=2) + "\n", encoding="utf-8"
    )
    _plot_patterns(transitions, tolerance_summary)
    _plot_representatives(representatives)

    summary = {
        "database": str(DATABASE.relative_to(ROOT)),
        "official_test_accessed": False,
        "mismatch_counts": {source: sum(counts.values()) for source, counts in transitions.items()},
        "mismatch_fractions_of_source": {"jarvis_dft_2d": 17 / 1103, "2dmatpedia": 943 / 6351},
        "top_transitions": {
            source: [
                {
                    "reported_space_group": pair[0],
                    "computed_space_group": pair[1],
                    "count": count,
                }
                for pair, count in counts.most_common(10)
            ]
            for source, counts in transitions.items()
        },
        "tolerance_sweep": {
            "tolerances_angstrom": list(TOLERANCES),
            "interpretation": "fraction of mismatch records whose source-reported SG is returned by the same symmetry routine at each symprec; wider tolerances are diagnostics and may merge physically distinct positions",
            "by_source": tolerance_summary,
        },
        "representatives": json_representatives,
        "figures": [
            "mismatch_patterns.png",
            "representative_projected_structures.png",
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "README.md").write_text(_render_readme(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _render_readme(summary: dict[str, Any]) -> str:
    lines = [
        "# External space-group mismatch review",
        "",
        "This is a diagnostic review of external reference labels, not a change to the classifier or database. The stored computed space group continues to use `determine_symmetry` with `symprec=0.01 Å`, default angle tolerance, and axis 2 as the aperiodic direction for layer metadata. Source-reported labels are preserved separately. The official test split was not accessed.",
        "",
        "## Most common label changes",
        "",
        "The arrow means source-reported group → SymmetrySTEM-computed group at 0.01 Å.",
        "",
        "| Source | Reported → computed | Count |",
        "|---|---:|---:|",
    ]
    for source, transitions in summary["top_transitions"].items():
        for item in transitions[:5]:
            lines.append(
                f"| {source} | {item['reported_space_group']} → {item['computed_space_group']} | {item['count']} |"
            )
    lines += [
        "",
        "2DMatPedia is dominated by reductions to low-symmetry labels: 12→2 (63 records), 2→1 (41), 164→12 (35), 11→2 (34), and 47→10 (30). JARVIS has only 17 mismatches, with no single transition occurring more than twice.",
        "",
        "## Tolerance check",
        "",
        "A larger `symprec` allows spglib to treat atoms farther apart as symmetry-equivalent. It can reveal small relaxation distortions, but can also erase genuine distortions. It is not a license to replace the classifier's established 0.01 Å label.",
        "",
        "| Source | Reported SG recovered at 0.01 Å | at 0.05 Å | at 0.10 Å | at 0.20 Å |",
        "|---|---:|---:|---:|---:|",
    ]
    for source, info in summary["tolerance_sweep"]["by_source"].items():
        rec = info["reported_label_recovered_by_tolerance"]
        counts = [rec[f"{tol}_angstrom"]["count"] for tol in ("0.01", "0.05", "0.1", "0.2")]
        lines.append(f"| {source} | {counts[0]}/{info['mismatch_records']} | {counts[1]}/{info['mismatch_records']} | {counts[2]}/{info['mismatch_records']} | {counts[3]}/{info['mismatch_records']} |")
    lines += [
        "",
        "For 2DMatPedia, the source label reappears for 778/943 mismatches at 0.10 Å and 821/943 at 0.20 Å. This suggests many source cells carry relaxed distortions that lower the symmetry at 0.01 Å, but cannot prove that the source label is physically preferable. For JARVIS, 15/17 labels reappear at 0.05 Å. The extended sweep is in `extended_tolerance_sweep.csv`.",
        "",
        "## Representative source cells",
        "",
        "The source unit cells were inspected in SQLite and their symmetry was recomputed at the tolerances above. The figure shows projected fractional a/b positions repeated 2×2; labels indicate the species occupying each projected column. It is a structural visualization, not an image simulation.",
        "",
        "| Record | Source label | Computed label (0.01 Å) | Lattice lengths (Å) | Angles (°) | Label recovered at |",
        "|---|---:|---:|---|---|---:|",
    ]
    for record in summary["representatives"]:
        sweep = record["extended_tolerance_sweep"]
        reported_group = int(record["reported_space_group_number"])
        first_recovered = next(
            (
                entry["symprec_angstrom"]
                for entry in sweep
                if entry["space_group_number"] == reported_group
            ),
            None,
        )
        lengths = ", ".join(f"{value:.3f}" for value in record["lattice_lengths_angstrom"])
        angles = ", ".join(f"{value:.2f}" for value in record["lattice_angles_degree"])
        lines.append(
            f"| {record['source_record_id']} ({record['formula']}) | {record['reported_space_group_number']} {record['reported_space_group_symbol']} | {record['computed_space_group_number_at_0p01']} {record['computed_space_group_symbol_at_0p01']} | {lengths} | {angles} | {first_recovered if first_recovered is not None else 'not in sweep'} Å |"
        )
    lines += [
        "",
        "![Mismatch transitions and tolerance recovery](mismatch_patterns.png)",
        "",
        "![Representative projected structures](representative_projected_structures.png)",
        "",
        "## Interpretation and unresolved questions",
        "",
        "These results show that the mismatches are often tolerance-sensitive, especially for 2DMatPedia. A fixed setting at 0.01 Å is required for consistency with the trained labels, so the computed values remain the search labels. Source labels are not silently treated as truth, and no structures or labels were changed. The large tolerances needed for some entries (0.10–0.20 Å) warrant checking upstream relaxation settings and whether the source SG describes a parent/high-symmetry prototype rather than the final relaxed coordinates. The reports do not independently establish which symmetry is physically correct.",
        "",
        "Reproduce with `.venv/bin/python scripts/review_external_symmetry_mismatches.py`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
