"""Leave-one-out test of substitution on rendered training structures.

Usage, from the repository root:
    .venv/bin/python scripts/leave_one_out_substitution.py 30 OUTPUT.jsonl compound
    .venv/bin/python scripts/leave_one_out_substitution.py 30 OUTPUT.jsonl framework exact

Arguments: sample size, output JSON Lines path, "compound" (remove the compound)
or "framework" (also remove same-space-group structures of the same framework),
and optionally "exact" to pass require_all_pool_elements=True. Uses the internal
training structures of the library, rendered with AtomVision plus a 1-pixel
blur and Gaussian noise; this is optimistic about brightness (same renderer as
the scoring) and pessimistic about the classifiers (renders differ in style
from the dataset images they were trained on).

For each sampled training prototype: render it with AtomVision at the dataset
settings, add blur and noise, remove every library structure with the same
reduced formula, and run reconstruct_image with the true elements as the pool.
Then score: accepted and correct, accepted and wrong, or unknown; and whether
the same framework (other elements) remains in the library.
"""
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
from pymatgen.core import Structure
from scipy.ndimage import gaussian_filter

from symmetrystem.reconstruction import _render_candidate, reconstruct_image

DB = Path("artifacts/structural_library/internal_training.sqlite")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/substitution_evaluation/leave_one_out.jsonl")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
MODE = sys.argv[3] if len(sys.argv) > 3 else "compound"  # or "framework": also drop same-SG analogs
EXACT_POOL = len(sys.argv) > 4 and sys.argv[4] == "exact"
rng = np.random.default_rng(7)

con = sqlite3.connect(DB)
library = con.execute(
    "SELECT p.prototype_id, p.formula, p.space_group_number, p.full_structure_json, s.source_name "
    "FROM prototypes p JOIN source_records s USING(prototype_id) GROUP BY p.prototype_id"
).fetchall()
internal = [row for row in library if row[4] == "microscopygpt_c2db_stem"]
by_group: dict[int, list] = {}
for row in library:
    by_group.setdefault(row[2], []).append(row)

species_matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
framework_matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, comparator=FrameworkComparator())

OUT.parent.mkdir(parents=True, exist_ok=True)
def _candidate_record(item, truth):
    """Every score of one rendered candidate, so weights can be re-tuned offline."""
    fit = item["forward_fit"] or {}
    substitution = item.get("substitution") or {}
    matched = (fit.get("pics_comparison") or {}).get("matched_columns")
    return {
        "formula": item["formula"],
        "framework": substitution.get("framework_formula"),
        "final_score": item.get("final_score"),
        "passes": item.get("passes_acceptance_rules"),
        "correct": bool(species_matcher.fit(truth, Structure.from_dict(item["predicted_structure"]))),
        "screen_f1": substitution.get("screen_geometry_f1"),
        "screen_brightness": substitution.get("screen_brightness_error"),
        "prior_penalty": substitution.get("prior_penalty"),
        "render_f1": fit.get("geometry_f1"),
        "render_brightness": None if matched is None else matched["mean_absolute_log_ratio_error"],
        "pattern_correlation": fit.get("pattern_correlation"),
    }


done = set()
if OUT.exists():
    done = {json.loads(line)["prototype_id"] for line in OUT.read_text().splitlines() if line.strip()}
picked = rng.choice(len(internal), size=N, replace=False)
for index in picked:
    prototype_id, formula, group, raw, _ = internal[index]
    if prototype_id in done:
        continue
    truth = Structure.from_dict(json.loads(raw))
    rendered, _, _ = _render_candidate({"full_structure": truth.as_dict()}, 0.05, (256, 256))
    image = gaussian_filter(rendered, 1.0)
    image = image / image.max() * 225 + 12 + rng.normal(0, 7, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    pool = sorted({site.specie.symbol for site in truth})
    analog_formulas = {
        row[1]
        for row in by_group.get(group, [])
        if row[1] != formula and framework_matcher.fit(truth, Structure.from_dict(json.loads(row[3])))
    }
    framework_left = bool(analog_formulas)
    excluded = {formula} | (analog_formulas if MODE == "framework" else set())
    started = time.perf_counter()
    try:
        result = reconstruct_image(
            image, pool, exclude_formulas=excluded, require_all_pool_elements=EXACT_POOL
        )
        decision = result["decision"]
        predicted = decision["predicted_structure"]
        top = result["ranked_candidates"][0]
        correct_top = species_matcher.fit(truth, Structure.from_dict(top["predicted_structure"]))
        record = {
            "status": decision["status"],
            "predicted_formula": decision["predicted_formula"],
            "top_formula": top["formula"],
            "top_correct": bool(correct_top),
            "accepted_correct": bool(predicted is not None and correct_top),
            "reasons": decision["reasons_for_unknown"],
            "route": result["candidate_counts"]["retrieval_mode"],
            "decision_margin": decision["margin_to_next_structure"],
            "top_guesses_correct": [
                bool(species_matcher.fit(truth, Structure.from_dict(guess["predicted_structure"])))
                for guess in decision["top_guesses"]
            ],
            "ranked": [_candidate_record(item, truth) for item in result["ranked_candidates"]],
            "correct_in_ranked": [
                rank
                for rank, item in enumerate(result["ranked_candidates"], 1)
                if species_matcher.fit(truth, Structure.from_dict(item["predicted_structure"]))
            ],
        }
    except Exception as error:  # noqa: BLE001 - record and continue the batch
        record = {"status": "error", "error": f"{type(error).__name__}: {error}"}
    record.update(
        {
            "prototype_id": prototype_id,
            "true_formula": formula,
            "true_space_group": group,
            "pool": pool,
            "framework_with_other_elements_in_library": framework_left and MODE == "compound",
            "mode": MODE,
            "exact_pool": EXACT_POOL,
            "seconds": round(time.perf_counter() - started, 1),
        }
    )
    with OUT.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
