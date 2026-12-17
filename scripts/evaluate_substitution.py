"""Run reconstruct_image on exported rows and score the known/unknown decisions.

Usage, from the repository root, after scripts/export_test_examples.py:
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples --all-elements-present
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples --no-elements

For each <split>_row_NNNN.png the element pool is read from the matching answer
file (element symbols only) before inference; the rest of the answer is read
afterwards, for scoring. Writes results.jsonl and summary.json to
reports/substitution_evaluation/<folder name>/.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.reconstruction import reconstruct_image
from symmetrystem.structural_library import parsed_to_pymatgen

# Loose enough for a substituted, strained framework; species must agree.
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)


def element_pool(answer: str) -> list[str]:
    """Distinct element symbols of the answer's site rows."""
    symbols = set()
    for line in answer.splitlines()[2:]:
        match = re.match(r"^\s*([A-Z][a-z]?)(?:\s+|$)", line)
        if match:
            symbols.add(Element(match.group(1)).symbol)
    return sorted(symbols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-elements", action="store_true", help="run without the element pool (guess mode)"
    )
    parser.add_argument(
        "--all-elements-present",
        action="store_true",
        help="the supplied elements are all present (stoichiometry still unknown)",
    )
    args = parser.parse_args()
    suffix = "_no_elements" if args.no_elements else ("_all_elements" if args.all_elements_present else "")
    output = Path("reports/substitution_evaluation") / (args.folder.name + suffix)
    output.mkdir(parents=True, exist_ok=True)
    images = sorted(args.folder.glob("*_row_*.png"))[: args.limit]
    records = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as handle:
        for path in images:
            answer = path.with_name(path.stem + "_answer.txt").read_text(encoding="utf-8")
            pool = None if args.no_elements else element_pool(answer)
            started = time.perf_counter()
            try:
                result = reconstruct_image(
                    np.asarray(Image.open(path)),
                    pool,
                    require_all_pool_elements=args.all_elements_present and pool is not None,
                )
            except ValueError as error:
                record = {"image": path.name, "status": "error", "error": str(error)}
            else:
                truth = parsed_to_pymatgen(parse_structure_answer(answer))
                ranked = result["ranked_candidates"]
                correct = [
                    rank
                    for rank, item in enumerate(ranked, 1)
                    if MATCHER.fit(truth, Structure.from_dict(item["predicted_structure"]))
                ]
                decision = result["decision"]
                record = {
                    "image": path.name,
                    "true_formula": truth.composition.reduced_formula,
                    "status": decision["status"],
                    "predicted_formula": decision["predicted_formula"],
                    "top_formula": ranked[0]["formula"] if ranked else None,
                    "top_correct": bool(correct and correct[0] == 1),
                    "correct_ranks_in_rendered": correct,
                    "reasons_for_unknown": decision["reasons_for_unknown"],
                    "top_guesses": [guess["formula"] for guess in decision["top_guesses"]],
                    "guesses_are_low_confidence": decision["guesses_are_low_confidence"],
                    "truth_in_top_guesses": any(
                        MATCHER.fit(truth, Structure.from_dict(guess["predicted_structure"]))
                        for guess in decision["top_guesses"]
                    ),
                    "margin_to_next_structure": decision["margin_to_next_structure"],
                    "retrieval_mode": result["candidate_counts"]["retrieval_mode"],
                    "image_lattice": result["substitution"].get("image_lattice"),
                }
            record["seconds"] = round(time.perf_counter() - started, 1)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            records.append(record)
            print(json.dumps(record), flush=True)

    scored = [record for record in records if record["status"] != "error"]
    accepted = [record for record in scored if record["status"] == "accepted"]
    summary = {
        "folder": str(args.folder),
        "images": len(records),
        "errors": len(records) - len(scored),
        "status_counts": dict(Counter(record["status"] for record in scored)),
        "accepted_and_correct": sum(record["top_correct"] for record in accepted),
        "accepted_and_wrong": sum(not record["top_correct"] for record in accepted),
        "ambiguous_with_truth_in_top_guesses": sum(
            record["truth_in_top_guesses"] for record in scored if record["status"] == "ambiguous"
        ),
        "ambiguous_without_truth": sum(
            not record["truth_in_top_guesses"] for record in scored if record["status"] == "ambiguous"
        ),
        "unknown_but_top_was_correct": sum(
            record["top_correct"] for record in scored if record["status"] == "unknown"
        ),
        "correct_structure_among_rendered": sum(bool(record["correct_ranks_in_rendered"]) for record in scored),
        "median_seconds": float(np.median([record["seconds"] for record in records])) if records else None,
        "matcher": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5, "species_must_match": True},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
