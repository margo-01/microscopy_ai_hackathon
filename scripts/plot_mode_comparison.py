"""Compare the three element modes: correct, correct in the top 3, wrong, unknown.

Usage, from the repository root, after evaluate_substitution.py has run on one
folder in all three modes:
    python scripts/plot_mode_comparison.py reports/substitution_evaluation/test_examples

Reads <base>/summary.json (all elements), <base>_possible_elements/summary.json
and <base>_no_elements/summary.json; prints a table and writes
<base>_mode_comparison.png and <base>_mode_comparison.json.

Categories per image:
  correct           a single accepted answer that matches the true structure
  correct in top 3  a top 3 that contains the true structure
  wrong             an accepted answer or a top 3 without the true structure
  unknown           no candidate passed the checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODES = (
    ("All elements", ""),
    ("Possible elements", "_possible_elements"),
    ("No elements", "_no_elements"),
)
CATEGORIES = ("Correct", "Correct in top 3", "Wrong", "Unknown")
COLOURS = ("#2e8b57", "#8fd19e", "#d9534f", "#b0b0b0")


def categories(summary: dict) -> dict[str, int]:
    status = summary.get("status_counts", {})
    return {
        "Correct": summary["accepted_and_correct"],
        "Correct in top 3": summary["ambiguous_with_truth_in_top_guesses"],
        "Wrong": summary["accepted_and_wrong"] + summary["ambiguous_without_truth"],
        "Unknown": status.get("unknown", 0) + summary.get("errors", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="evaluation folder of the all-elements run")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    rows = []
    for label, suffix in MODES:
        path = Path(f"{args.base}{suffix}") / "summary.json"
        if not path.exists():
            print(f"missing {path}: skipped")
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        counts = categories(summary)
        rows.append({"mode": label, "images": summary["images"], **counts})

    if not rows:
        raise SystemExit("No summaries found.")
    header = f"{'mode':<18}{'images':>7}" + "".join(f"{c:>18}" for c in CATEGORIES)
    print(header)
    for row in rows:
        cells = "".join(f"{row[c]:>10} ({100 * row[c] / row['images']:4.1f}%)" for c in CATEGORIES)
        print(f"{row['mode']:<18}{row['images']:>7}{cells}")
    Path(f"{args.base}_mode_comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 1.4 + 1.1 * len(rows)), constrained_layout=True)
    labels = [row["mode"] for row in rows][::-1]
    lefts = [0.0] * len(rows)
    for category, colour in zip(CATEGORIES, COLOURS):
        shares = [100 * row[category] / row["images"] for row in rows][::-1]
        counts = [row[category] for row in rows][::-1]
        bars = axis.barh(labels, shares, left=lefts, color=colour, label=category, height=0.6)
        for bar, share, count in zip(bars, shares, counts):
            if share >= 6:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{count}\n{share:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                )
        lefts = [left + share for left, share in zip(lefts, shares)]
    images = rows[0]["images"]
    axis.set_xlim(0, 100)
    axis.set_xlabel(f"Share of {images} images (%)")
    axis.set_title(args.title or f"SymmetrySTEM by element mode ({images} images)", loc="left")
    axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    out = Path(f"{args.base}_mode_comparison.png")
    figure.savefig(out, dpi=160)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
