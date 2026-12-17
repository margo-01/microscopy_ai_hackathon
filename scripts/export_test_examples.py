"""Save a few dataset rows (image + answer only) for offline runs.

Usage, from the repository root:
    .venv/bin/python scripts/export_test_examples.py --start-index 6 --count 3
    .venv/bin/python scripts/export_test_examples.py --split validation --count 40

``--split test`` (default) takes official test rows by position. ``--split
validation`` takes rows of the official train split whose IDs are in the
grouped validation manifest (reports/splits/train_validation_seed42.json), in
stream order. Writes lossless PNGs and answer text to data_exports/<split>_examples/.
Questions and messages are not loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = "knc6/microscopygpt-c2db-stem"
REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
OUTPUT_DIR = Path("data_exports/test_examples")
SPLIT_MANIFEST = "reports/splits/train_validation_seed42.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-index", type=int, default=6, help="zero-based test row")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()

    from datasets import load_dataset

    output_dir = OUTPUT_DIR if args.split == "test" else Path("data_exports/validation_examples")
    if args.split == "test":
        stream = load_dataset(DATASET, split="test", streaming=True, revision=REVISION)
        rows = list(stream.select_columns(["image", "answer"]).skip(args.start_index).take(args.count))
    else:
        split_manifest = json.loads(Path(SPLIT_MANIFEST).read_text(encoding="utf-8"))
        validation_ids = set(split_manifest["validation_ids"])
        stream = load_dataset(DATASET, split="train", streaming=True, revision=split_manifest["revision"])
        rows = []
        for row in stream.select_columns(["id", "image", "answer"]):
            if str(row["id"]) in validation_ids:
                rows.append(row)
                if len(rows) >= args.start_index + args.count:
                    break
        rows = rows[args.start_index :]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for offset, row in enumerate(rows):
        number = args.start_index + offset + 1
        image = np.asarray(row["image"])
        stem = f"{args.split}_row_{number:04d}"
        Image.fromarray(image).save(output_dir / f"{stem}.png")
        (output_dir / f"{stem}_answer.txt").write_text(str(row["answer"]), encoding="utf-8")
        manifest.append(
            {
                "row_number_1based": number,
                "file": f"{stem}.png",
                "shape": list(image.shape),
                "dtype": str(image.dtype),
            }
        )
    (output_dir / "manifest.json").write_text(
        json.dumps({"dataset": DATASET, "revision": REVISION, "split": args.split, "rows": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} {args.split} rows to {output_dir}")


if __name__ == "__main__":
    main()
