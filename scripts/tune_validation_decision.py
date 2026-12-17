"""Re-tune the decision rules offline from an evaluate_substitution.py run.

Reads results.jsonl (which stores every rendered candidate's scores), replays the
decision for a grid of settings, and reports:
  * the current settings on all images,
  * settings chosen on half the images and checked on the other half,
  * leave-one-image-out: settings chosen on all-but-one image, scored on that one.

Utility = accepted-right + w * ambiguous-right - accepted-wrong - w * ambiguous-wrong,
where w (--top3-weight, default 1) is how much a top-3 answer counts against a single one.

    python scripts/tune_validation_decision.py reports/substitution_evaluation/<folder>/results.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from symmetrystem.reconstruction import (
    ACCEPTANCE_RULES,
    AMBIGUITY_MARGIN,
    MISSING_PATTERN_ERROR,
    PATTERN_WEIGHT,
)

OUTCOMES = ("acc_right", "acc_wrong", "amb_right", "amb_wrong", "unknown")
GRID = list(
    itertools.product(
        (0.5, 0.6, 0.7, 0.8),  # minimum geometry F1
        (0.1, 0.2, 0.3, 0.5),  # maximum brightness error
        (0.008, 0.015, 0.03, 0.06),  # maximum pattern error
        (0.0, 20.0, 50.0),  # pattern weight
        (0.05, 0.1, 0.2),  # ambiguity margin
    )
)
CURRENT = (
    ACCEPTANCE_RULES["minimum_geometry_f1"],
    ACCEPTANCE_RULES["maximum_brightness_error"],
    ACCEPTANCE_RULES["maximum_pattern_error"],
    PATTERN_WEIGHT,
    AMBIGUITY_MARGIN,
)


def brightness(candidate: dict) -> float:
    """The smaller of the render and screen estimates, as in reconstruction._brightness_error."""
    available = [v for v in (candidate["render_brightness"], candidate["screen_brightness"]) if v is not None]
    return min(available) if available else 0.0


def passes(candidate: dict, f1_min: float, brightness_max: float, pattern_max: float) -> bool:
    if (candidate["render_f1"] or 0.0) < f1_min or brightness(candidate) > brightness_max:
        return False
    correlation = candidate["pattern_correlation"]
    if correlation is None:
        # Older results have no status: a missing pattern then counts as a failure.
        return candidate.get("pattern_status", "lattice_mismatch") == "not_measured"
    return 1.0 - correlation <= pattern_max


def final_score(candidate: dict, weight: float) -> float:
    correlation = candidate["pattern_correlation"]
    pattern_error = MISSING_PATTERN_ERROR if correlation is None else max(0.0, 1.0 - correlation)
    f1 = candidate["screen_f1"] if candidate["screen_f1"] is not None else candidate["render_f1"]
    return (1.0 - (f1 or 0.0)) + brightness(candidate) + weight * pattern_error + (candidate["prior_penalty"] or 0.0)


def decide(record: dict, setting: tuple) -> str:
    f1_min, brightness_max, pattern_max, weight, margin = setting
    passing = sorted(
        ((final_score(c, weight), c) for c in record["ranked"] if passes(c, f1_min, brightness_max, pattern_max)),
        key=lambda pair: pair[0],
    )
    distinct, seen = [], set()
    for score, candidate in passing:
        key = (candidate["formula"], candidate["space_group"])
        if key not in seen:
            seen.add(key)
            distinct.append((score, candidate))
    if not distinct:
        return "unknown"
    if len(distinct) > 1 and distinct[1][0] - distinct[0][0] < margin:
        return "amb_right" if any(c["correct"] for _, c in distinct[:3]) else "amb_wrong"
    return "acc_right" if distinct[0][1]["correct"] else "acc_wrong"


def tally(records: list[dict], setting: tuple) -> dict:
    counts = dict.fromkeys(OUTCOMES, 0)
    for record in records:
        counts[decide(record, setting)] += 1
    return counts


TOP3_WEIGHT = 1.0


def utility(counts: dict) -> float:
    w = TOP3_WEIGHT
    return counts["acc_right"] + w * counts["amb_right"] - counts["acc_wrong"] - w * counts["amb_wrong"]


def best(records: list[dict]) -> tuple:
    # Ties go to the stricter brightness limit, then the stricter F1.
    return max(GRID, key=lambda s: (utility(tally(records, s)), -s[1], s[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--top3-weight", type=float, default=1.0)
    args = parser.parse_args()
    global TOP3_WEIGHT
    TOP3_WEIGHT = args.top3_weight
    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    records = [r for r in records if "ranked" in r]
    if not records:
        raise SystemExit("No per-candidate scores in this file: rerun evaluate_substitution.py.")

    def show(label: str, rs: list[dict], setting: tuple) -> None:
        counts = tally(rs, setting)
        print(f"{label:<28} {setting}  {counts}  utility {utility(counts):.1f}")

    print(f"{len(records)} images; settings = (F1 min, brightness max, pattern max, pattern weight, margin)")
    show("current, all images", records, CURRENT)
    half_a, half_b = records[0::2], records[1::2]
    for name, fit, check in (("A", half_a, half_b), ("B", half_b, half_a)):
        setting = best(fit)
        show(f"chosen on {name}, on {name}", fit, setting)
        show(f"chosen on {name}, on the other", check, setting)

    held_out, chosen = dict.fromkeys(OUTCOMES, 0), []
    for index, record in enumerate(records):
        setting = best(records[:index] + records[index + 1 :])
        chosen.append(setting)
        held_out[decide(record, setting)] += 1
    current = tally(records, CURRENT)
    print(f"leave-one-image-out, held out: {held_out}  utility {utility(held_out):.1f}")
    print(f"  (current settings on all images: utility {utility(current):.1f})")
    print("  most often chosen:", Counter(chosen).most_common(3))


if __name__ == "__main__":
    main()
