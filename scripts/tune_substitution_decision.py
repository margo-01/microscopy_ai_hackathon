"""Offline re-scoring of leave-one-out records under alternative weights and thresholds.

Usage: python scripts/tune_substitution_decision.py COMPOUND.jsonl FRAMEWORK.jsonl
(records written by scripts/leave_one_out_substitution.py, which store every score)."""
import itertools
import json
import sys


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def final(c, weight, missing=0.02):
    brightness = c["render_brightness"] if c["render_brightness"] is not None else (c["screen_brightness"] or 0.0)
    pattern = missing if c["pattern_correlation"] is None else max(0.0, 1 - c["pattern_correlation"])
    f1 = c["screen_f1"] if c["screen_f1"] is not None else c["render_f1"]
    return (1 - f1) + brightness + weight * pattern + (c["prior_penalty"] or 0.0)


def decide(record, weight, margin, max_pattern_error):
    passing = []
    for c in record.get("ranked", []):
        if not c["passes"]:
            continue
        if max_pattern_error is not None and (
            c["pattern_correlation"] is None or 1 - c["pattern_correlation"] > max_pattern_error
        ):
            continue
        passing.append((final(c, weight), c))
    if not passing:
        return "unknown", []
    passing.sort(key=lambda item: item[0])
    distinct, seen = [], set()
    for score, c in passing:
        key = (c["formula"], c["framework"])
        if key in seen:
            continue
        seen.add(key)
        distinct.append((score, c))
    if len(distinct) > 1 and distinct[1][0] - distinct[0][0] < margin:
        return "ambiguous", [c["correct"] for _, c in distinct[:3]]
    return "accepted", [distinct[0][1]["correct"]]


def evaluate(records, weight, margin, max_pattern_error):
    out = {"accepted_right": 0, "accepted_wrong": 0, "ambiguous_right_in_top3": 0, "ambiguous_without": 0, "unknown": 0}
    for record in records:
        status, guesses = decide(record, weight, margin, max_pattern_error)
        if status == "unknown":
            out["unknown"] += 1
        elif status == "accepted":
            out["accepted_right" if guesses[0] else "accepted_wrong"] += 1
        else:
            out["ambiguous_right_in_top3" if any(guesses) else "ambiguous_without"] += 1
    return out


compound = load(sys.argv[1])
framework = load(sys.argv[2])
print("weight margin max_pattern_err | compound removed: right wrong amb+ amb- unk | framework removed: right wrong amb+ amb- unk")
rows = []
for weight, margin, cut in itertools.product((0, 5, 20, 50, 100), (0.0, 0.05, 0.1, 0.2), (None, 0.004, 0.008)):
    a = evaluate(compound, weight, margin, cut)
    b = evaluate(framework, weight, margin, cut)
    rows.append((weight, margin, cut, a, b))
    print(f"{weight:5} {margin:5} {cut!s:6} | {a['accepted_right']:3} {a['accepted_wrong']:3} {a['ambiguous_right_in_top3']:3} {a['ambiguous_without']:3} {a['unknown']:3} |"
          f" {b['accepted_right']:3} {b['accepted_wrong']:3} {b['ambiguous_right_in_top3']:3} {b['ambiguous_without']:3} {b['unknown']:3}")
