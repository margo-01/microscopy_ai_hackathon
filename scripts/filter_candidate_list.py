"""Interactively filter a retrieved candidate CSV by an allowed element pool."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from symmetrystem.structural_library import filter_candidates_by_allowed_elements

ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "reports/structural_library/retrieved_candidates.csv"
OUTPUT_CSV = ROOT / "reports/structural_library/element_filtered_candidates.csv"
SUMMARY_JSON = ROOT / "reports/structural_library/element_filter_summary.json"


def run() -> None:
    """Ask for possible elements and write the compatible rows in rank order."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Candidate list not found at {INPUT_CSV}; generate it with "
            "scripts/build_internal_structural_library.py first."
        )
    with INPUT_CSV.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        if not fieldnames or "element_symbols" not in fieldnames:
            raise ValueError(
                "Candidate CSV lacks element_symbols; regenerate it with the current "
                "build_internal_structural_library.py script."
            )
        candidates = list(reader)

    print(
        "Enter possible element symbols separated by commas (example: B, N, C, Be, O)."
    )
    print("Candidates may use any subset of your list; they do not need to use every element.")
    raw = input("Possible elements: ")
    symbols = [part for part in raw.replace(";", ",").replace(" ", ",").split(",") if part]
    filtered = filter_candidates_by_allowed_elements(candidates, symbols)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered)

    normalized_symbols = sorted({symbol.strip().capitalize() for symbol in symbols})
    summary = {
        "filter_mode": "candidate species must be a subset of the allowed element pool",
        "allowed_elements": normalized_symbols,
        "species_count_constraint": "none; candidate may use any subset of the pool",
        "input_candidates_csv": str(INPUT_CSV.relative_to(ROOT)),
        "candidate_count_before_filter": len(candidates),
        "candidate_count_after_filter": len(filtered),
        "output_candidates_csv": str(OUTPUT_CSV.relative_to(ROOT)),
        "empty_result_relaxed_automatically": False,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Compatible candidates: {len(filtered)} of {len(candidates)}")
    if not filtered:
        print("No candidates matched that element pool; the filter was not relaxed.")
    print(f"Saved filtered list to {OUTPUT_CSV.relative_to(ROOT)}")
    print(f"Filter settings recorded in {SUMMARY_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
