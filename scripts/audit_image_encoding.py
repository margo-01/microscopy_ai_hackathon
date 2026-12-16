"""Audit encoded image values on a bounded deterministic training sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi

DATASET = "knc6/microscopygpt-c2db-stem"
REPORT_DIR = Path("reports/image_encoding_audit")


def audit(sample_size: int = 200, seed: int = 42) -> dict[str, object]:
    """Stream a bounded sample of training images and summarize their pixel encoding."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    revision = HfApi().dataset_info(DATASET).sha
    stream = load_dataset(
        DATASET,
        split="train",
        streaming=True,
        revision=revision,
    ).select_columns(["id", "image"])
    # Streaming shuffle buffers only a bounded number of records, avoiding a full download.
    rows = stream.shuffle(seed=seed, buffer_size=max(sample_size, 100)).take(sample_size)

    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for row in rows:
        identifier = str(row.get("id", ""))
        try:
            image = row["image"]
            pixels = np.asarray(image)
            if pixels.ndim != 2:
                failures.append(
                    {"id": identifier, "error": f"expected grayscale 2D image, got {pixels.shape}"}
                )
                continue
            values = pixels.astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                failures.append({"id": identifier, "error": "non-finite pixel value"})
                continue
            quantiles = np.quantile(values, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
            records.append(
                {
                    "id": identifier,
                    "mode": getattr(image, "mode", "array"),
                    "shape": list(pixels.shape),
                    "dtype": str(pixels.dtype),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "unique_values": int(np.unique(pixels).size),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "fraction_zero": float(np.mean(values == 0)),
                    "fraction_dtype_max": float(np.mean(values == np.iinfo(pixels.dtype).max))
                    if np.issubdtype(pixels.dtype, np.integer)
                    else None,
                    "quantiles_0_1_5_25_50_75_95_99_100": quantiles.tolist(),
                }
            )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            failures.append({"id": identifier, "error": f"{type(exc).__name__}: {exc}"})

    if not records:
        raise RuntimeError("no images were successfully audited")
    metric_names = ("min", "max", "mean", "std", "fraction_zero", "fraction_dtype_max")
    metrics = {
        key: [record[key] for record in records if record[key] is not None]
        for key in metric_names
    }
    summary: dict[str, object] = {
        "dataset": DATASET,
        "revision": revision,
        "split": "train",
        "columns_read": ["id", "image"],
        "official_test_accessed": False,
        "seed": seed,
        "sample_size_requested": sample_size,
        "sample_size_audited": len(records),
        "shuffle_buffer_size": max(sample_size, 100),
        "images_containing_dtype_max": sum(
            record["fraction_dtype_max"] > 0 for record in records
        ),
        "failures": failures,
        "image_modes": dict(_counts(record["mode"] for record in records)),
        "image_shapes": dict(_counts(str(record["shape"]) for record in records)),
        "dtypes": dict(_counts(record["dtype"] for record in records)),
        "aggregate_pixel_metrics": {
            key: {
                "min": float(np.min(values)),
                "p05": float(np.quantile(values, 0.05)),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(np.max(values)),
            }
            for key, values in metrics.items()
        },
        "records": records,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "image_encoding_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (REPORT_DIR / "README.md").write_text(_render_report(summary), encoding="utf-8")
    return summary


def _counts(values: object) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:  # type: ignore[union-attr]
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _render_report(result: dict[str, object]) -> str:
    aggregate = result["aggregate_pixel_metrics"]
    lines = [
        "# Training image encoding audit",
        "",
        f"Dataset revision: `{result['revision']}`",
        (
            f"Training images audited: {result['sample_size_audited']} / "
            f"{result['sample_size_requested']}; seed {result['seed']}"
        ),
        "",
        (
        "Only `id` and `image` were selected from the official training split. The sample was "
        "stream-shuffled with a bounded buffer; image bytes were decoded in memory and were not "
        "saved. The buffer makes this reproducible and bounded, but the sample is not a uniform "
        "random sample over the entire split and may retain stream-order bias. The official test "
        "split was not accessed."
        ),
        "",
        "## Encoding consistency",
        "",
        f"Modes: `{result['image_modes']}`",
        f"Shapes: `{result['image_shapes']}`",
        f"Dtypes: `{result['dtypes']}`",
        f"Images containing their dtype maximum: `{result['images_containing_dtype_max']}`",
        "",
        "Per-image aggregate distributions (across image-level summary statistics):",
        "",
        "| Statistic | Minimum | 5th percentile | Median | 95th percentile | Maximum |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, values in aggregate.items():
        lines.append(
            f"| {key} | {values['min']:.4g} | {values['p05']:.4g} | "
            f"{values['median']:.4g} | {values['p95']:.4g} | {values['max']:.4g} |"
        )
    lines.extend(
        [
            "",
            (
                "These describe encoded pixel values, not calibrated electron counts. Image-level "
                "mean/range variation can reflect specimen composition, rendering gain, normalization, "
                "clipping, or background; this audit alone cannot distinguish them. A zero or "
                "dtype-maximum pixel is not by itself proof of clipping."
            ),
            "",
            f"Decode/shape failures: `{result['failures']}`",
            "",
            "Full per-image metrics and IDs are in `image_encoding_audit.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    result = audit(arguments.sample_size, arguments.seed)
    print(
        f"revision={result['revision']} images={result['sample_size_audited']} "
        f"failures={len(result['failures'])}"
    )
    print(f"report={REPORT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
