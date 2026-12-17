"""Run reconstruct_image on exported rows and score the known/unknown decisions.

Usage, from the repository root, after scripts/export_test_examples.py:
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples --possible-elements
    .venv/bin/python scripts/evaluate_substitution.py data_exports/validation_examples --no-elements

For each <split>_row_NNNN.png the element pool is read from the matching answer
file (element symbols only) before inference. By default the pool is the
exact element set (all elements present, stoichiometry unknown: the normal
mode); --possible-elements treats it as possible elements only (any subset),
and --no-elements runs without it; the rest of the answer is read
afterwards, for scoring. Writes results.jsonl and summary.json to
reports/substitution_evaluation/<folder name>/. Each result also stores stage
diagnostics (true space-group rank, whether the compound or a same-group
framework is in the library) and every rendered candidate's scores, so
scripts/tune_validation_decision.py can re-tune the decision rules offline.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Element, Structure
from threadpoolctl import threadpool_limits

from symmetrystem import reconstruction as reconstruction_module
from symmetrystem import substitution as substitution_module
from symmetrystem.features import combine_feature_groups, image_feature_groups
from symmetrystem.parsing import parse_structure_answer
from symmetrystem.reconstruction import (
    DEFAULT_DATABASE,
    DEFAULT_SG_MODEL,
    reconstruct_image,
)
from symmetrystem.structural_library import parsed_to_pymatgen
from symmetrystem.symmetry import determine_symmetry

# Loose enough for a substituted, strained framework; species must agree.
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
FRAMEWORK_MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, comparator=FrameworkComparator())


def candidate_record(item: dict, truth: Structure) -> dict:
    """Every score of one rendered candidate, for offline re-tuning."""
    fit = item["forward_fit"] or {}
    substitution = item.get("substitution") or {}
    matched = (fit.get("pics_comparison") or {}).get("matched_columns")
    return {
        "formula": item["formula"],
        "framework": substitution.get("framework_formula"),
        "space_group": item["space_group"],
        "final_score": item.get("final_score"),
        "passes": item.get("passes_acceptance_rules"),
        "correct": bool(MATCHER.fit(truth, Structure.from_dict(item["predicted_structure"]))),
        "screen_f1": substitution.get("screen_geometry_f1"),
        "screen_brightness": substitution.get("screen_brightness_error"),
        "prior_penalty": substitution.get("prior_penalty"),
        "render_f1": fit.get("geometry_f1"),
        "render_brightness": None if matched is None else matched["mean_absolute_log_ratio_error"],
        "pattern_correlation": fit.get("pattern_correlation"),
        "pattern_status": fit.get("pattern_status"),
    }


def library_diagnostics(truth: Structure, true_space_group: int, connection) -> dict:
    """Is the compound itself, or a same-space-group framework, in the library?"""
    formula = truth.composition.reduced_formula
    exact = any(
        MATCHER.fit(truth, Structure.from_dict(json.loads(raw)))
        for (raw,) in connection.execute(
            "SELECT full_structure_json FROM prototypes WHERE formula=?", (formula,)
        )
    )
    framework = any(
        FRAMEWORK_MATCHER.fit(truth, Structure.from_dict(json.loads(raw)))
        for (raw,) in connection.execute(
            "SELECT full_structure_json FROM prototypes WHERE space_group_number=?",
            (true_space_group,),
        )
    )
    return {"exact_compound_in_library": exact, "framework_in_library_same_sg": framework}


def element_pool(answer: str) -> list[str]:
    """Distinct element symbols of the answer's site rows."""
    symbols = set()
    for line in answer.splitlines()[2:]:
        match = re.match(r"^\s*([A-Z][a-z]?)(?:\s+|$)", line)
        if match:
            symbols.add(Element(match.group(1)).symbol)
    return sorted(symbols)


# Per-process state, set by init_worker: each worker opens its own database connection.
WORKER: dict = {}


def init_worker(
    no_elements: bool,
    possible_elements: bool,
    all_space_groups: bool,
    log_probability_weight: float | None,
) -> None:
    """Prepare one process: settings, model, database; one thread so workers don't compete."""
    threadpool_limits(1)
    if all_space_groups:
        # Both constants are read at call time, so overriding them here is enough.
        reconstruction_module.SUBSTITUTION_SPACE_GROUPS = sys.maxsize
        substitution_module.SPACE_GROUP_RANK_WEIGHT = 0.0
    if log_probability_weight is not None:
        # Replace the rank penalty by weight x -ln(space-group probability).
        substitution_module.SPACE_GROUP_RANK_WEIGHT = 0.0
        substitution_module.SPACE_GROUP_LOG_PROBABILITY_WEIGHT = log_probability_weight
    WORKER.update(
        no_elements=no_elements,
        possible_elements=possible_elements,
        connection=sqlite3.connect(DEFAULT_DATABASE),
        space_group_model=joblib.load(DEFAULT_SG_MODEL),
    )


def evaluate_image(path: Path) -> dict:
    """Run the pipeline on one exported image and score it against its answer file."""
    answer = path.with_name(path.stem + "_answer.txt").read_text(encoding="utf-8")
    pool = None if WORKER["no_elements"] else element_pool(answer)
    started = time.perf_counter()
    try:
        result = reconstruct_image(
            np.asarray(Image.open(path)),
            pool,
            require_all_pool_elements=not WORKER["possible_elements"],
        )
    except ValueError as error:
        record = {"image": path.name, "status": "error", "error": str(error)}
    else:
        parsed = parse_structure_answer(answer)
        truth = parsed_to_pymatgen(parsed)
        true_space_group = determine_symmetry(parsed).space_group_number
        features = combine_feature_groups(
            image_feature_groups(np.asarray(Image.open(path))),
            tuple(WORKER["space_group_model"]["feature_groups"]),
        )
        probabilities = WORKER["space_group_model"]["model"].predict_proba(features[None])[0]
        order = list(WORKER["space_group_model"]["model"].classes_[np.argsort(probabilities)[::-1]])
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
            "true_space_group": true_space_group,
            "true_space_group_rank": order.index(true_space_group) + 1
            if true_space_group in order
            else None,
            **library_diagnostics(truth, true_space_group, WORKER["connection"]),
            "ranked": [candidate_record(item, truth) for item in ranked],
        }
    record["seconds"] = round(time.perf_counter() - started, 1)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-elements", action="store_true", help="run without the element pool (guess mode)"
    )
    parser.add_argument(
        "--possible-elements",
        action="store_true",
        help="treat the elements as possible only: candidates may use any subset",
    )
    parser.add_argument(
        "--all-space-groups",
        action="store_true",
        help="ablation: search frameworks from every classifier group, without the rank penalty",
    )
    parser.add_argument(
        "--log-probability-weight",
        type=float,
        default=None,
        help="space-group prior from the classifier's probability instead of its rank",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="images processed in parallel, one process each"
    )
    args = parser.parse_args()
    suffix = "_no_elements" if args.no_elements else ("_possible_elements" if args.possible_elements else "")
    if args.all_space_groups:
        suffix += "_all_space_groups"
    if args.log_probability_weight is not None:
        suffix += f"_log_probability_{args.log_probability_weight:g}"
    output = Path("reports/substitution_evaluation") / (args.folder.name + suffix)
    output.mkdir(parents=True, exist_ok=True)
    images = sorted(args.folder.glob("*_row_*.png"))[: args.limit]
    settings = (
        args.no_elements, args.possible_elements, args.all_space_groups, args.log_probability_weight
    )
    records = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as handle:
        if args.workers == 1:
            init_worker(*settings)
            results = map(evaluate_image, images)
        else:
            # imap keeps input order, so results.jsonl matches a sequential run.
            pool = multiprocessing.Pool(args.workers, initializer=init_worker, initargs=settings)
            results = pool.imap(evaluate_image, images)
        for record in results:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            records.append(record)
            print(json.dumps(record), flush=True)
        if args.workers > 1:
            pool.close()
            pool.join()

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
