"""Evaluate ranked space-group suggestions with grouped out-of-fold predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from train_baselines import _load_records

from symmetrystem.features import combine_feature_groups

OUTPUT_DIR = Path("reports/space_group_suggestions")
SPLIT_COUNT = 4
SUGGESTION_COUNT = 10
TOP_K = (1, 3, 5, 10)
FOREST_PARAMETERS = {
    "n_estimators": 250,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "n_jobs": 4,
    "random_state": 42,
}


def _rank_rows(
    rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    classes: np.ndarray,
    *,
    partition: str,
    fold: int | None,
) -> list[dict[str, object]]:
    """Attach each image's top-ranked labels and their uncalibrated RF scores."""
    ranking_indices = np.argsort(probabilities, axis=1)[:, ::-1]
    ranked_rows = []
    for row_index, row in enumerate(rows):
        ranked_classes = classes[ranking_indices[row_index, :SUGGESTION_COUNT]]
        ranked_scores = probabilities[row_index, ranking_indices[row_index, :SUGGESTION_COUNT]]
        matches = np.flatnonzero(ranked_classes == row["space_group"])
        ranked_rows.append(
            {
                "partition": partition,
                "fold": fold,
                "id": row["id"],
                "true_space_group": int(row["space_group"]),
                "correct_rank": int(matches[0] + 1) if len(matches) else None,
                "suggestions": [
                    {
                        "space_group": int(label),
                        "score": float(score),
                    }
                    for label, score in zip(ranked_classes, ranked_scores, strict=True)
                ],
                "available_space_group_count": len(classes),
            }
        )
    return ranked_rows


def _summary(rows: list[dict[str, object]], all_label_count: int) -> dict[str, object]:
    """Compute shortlist coverage and average list size for a set of images."""
    ranks = np.asarray(
        [row["correct_rank"] if row["correct_rank"] is not None else np.inf for row in rows],
        dtype=np.float64,
    )
    return {
        "image_count": len(rows),
        "true_group_unavailable_count": int(np.sum(~np.isfinite(ranks))),
        "true_group_unavailable_fraction": float(np.mean(~np.isfinite(ranks))),
        "top_k_coverage": {
            str(k): float(np.mean(ranks <= k))
            for k in TOP_K
        },
        "average_reciprocal_rank": float(
            np.mean(np.where(np.isfinite(ranks), 1.0 / ranks, 0.0))
        ),
        "correct_group_rank_median": (
            float(np.median(ranks[np.isfinite(ranks)]))
            if np.isfinite(ranks).any()
            else None
        ),
        "shortlist_sizes": {
            str(k): {
                "candidate_groups": min(k, all_label_count),
                "fraction_of_label_vocabulary": min(k, all_label_count) / all_label_count,
            }
            for k in TOP_K
        },
        "classes_available_per_image": {
            "minimum": min(row["available_space_group_count"] for row in rows),
            "maximum": max(row["available_space_group_count"] for row in rows),
        },
    }


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = [
        "partition",
        "fold",
        "id",
        "true_space_group",
        "correct_rank",
        *[
            field
            for index in range(1, SUGGESTION_COUNT + 1)
            for field in (f"space_group_{index}", f"score_{index}")
        ],
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            result: dict[str, object] = {
                "partition": row["partition"],
                "fold": row["fold"],
                "id": row["id"],
                "true_space_group": row["true_space_group"],
                "correct_rank": row["correct_rank"],
            }
            for index in range(SUGGESTION_COUNT):
                if index < len(row["suggestions"]):
                    suggestion = row["suggestions"][index]
                    result[f"space_group_{index + 1}"] = suggestion["space_group"]
                    result[f"score_{index + 1}"] = suggestion["score"]
                else:
                    result[f"space_group_{index + 1}"] = ""
                    result[f"score_{index + 1}"] = ""
            writer.writerow(result)


def run() -> dict[str, object]:
    """Generate material-grouped OOF and fixed-validation ranked suggestions."""
    started = perf_counter()
    partitions, metadata = _load_records()
    train_rows = partitions["train"]
    validation_rows = partitions["validation"]
    x_train = np.vstack(
        [
            combine_feature_groups(
                row["features"],
                ("intensity", "spectral", "angular", "geometry", "pics", "pair_distance"),
            )
            for row in train_rows
        ]
    )
    y_train = np.asarray([row["space_group"] for row in train_rows], dtype=np.int64)
    group_ids = np.asarray([row["material_group"] for row in train_rows], dtype=str)
    all_label_count = len(np.unique(y_train))
    splitter = StratifiedGroupKFold(
        n_splits=SPLIT_COUNT,
        shuffle=True,
        random_state=42,
    )
    oof_rows: list[dict[str, object]] = []
    fold_sizes = []
    for fold_number, (fit_indices, predict_indices) in enumerate(
        splitter.split(x_train, y_train, groups=group_ids),
        start=1,
    ):
        if set(group_ids[fit_indices]) & set(group_ids[predict_indices]):
            raise RuntimeError(f"material-group leakage in fold {fold_number}")
        model = RandomForestClassifier(**FOREST_PARAMETERS)
        model.fit(x_train[fit_indices], y_train[fit_indices])
        fold_probabilities = model.predict_proba(x_train[predict_indices])
        rows = [train_rows[index] for index in predict_indices]
        oof_rows.extend(
            _rank_rows(
                rows,
                fold_probabilities,
                np.asarray(model.classes_),
                partition="train_oof",
                fold=fold_number,
            )
        )
        fold_sizes.append(
            {
                "fold": fold_number,
                "fit_records": len(fit_indices),
                "oof_records": len(predict_indices),
                "fit_class_count": len(model.classes_),
            }
        )
        print(f"Completed grouped fold {fold_number}/{SPLIT_COUNT}", flush=True)

    validation_feature_groups = (
        "intensity",
        "spectral",
        "angular",
        "geometry",
        "pics",
        "pair_distance",
    )
    validation_model = RandomForestClassifier(**FOREST_PARAMETERS)
    validation_model.fit(x_train, y_train)
    x_validation = np.vstack(
        [
            combine_feature_groups(row["features"], validation_feature_groups)
            for row in validation_rows
        ]
    )
    validation_probabilities = validation_model.predict_proba(x_validation)
    validation_ranked_rows = _rank_rows(
        validation_rows,
        validation_probabilities,
        np.asarray(validation_model.classes_),
        partition="existing_validation",
        fold=None,
    )
    all_rows = oof_rows + validation_ranked_rows
    summary = {
        "material_grouped_out_of_fold": _summary(oof_rows, all_label_count),
        "previously_used_validation": _summary(validation_ranked_rows, all_label_count),
    }
    report: dict[str, object] = {
        "dataset_revision": metadata["revision"],
        "source_split": "official train only",
        "official_test_accessed": False,
        "label_definition": "3D spglib space-group number at symprec=0.01 angstrom",
        "feature_groups": list(validation_feature_groups),
        "feature_count": int(x_train.shape[1]),
        "space_group_vocabulary_size": all_label_count,
        "ranked_suggestion_count": SUGGESTION_COUNT,
        "folds": fold_sizes,
        "metrics": summary,
        "validation_caveat": "The existing validation fold was already used during feature experiments; material-grouped OOF is the primary estimate.",
        "score_caveat": "Random Forest scores are uncalibrated ranking scores, not probabilities that a space group is physically correct.",
        "ranking_csv": str(OUTPUT_DIR / "ranked_suggestions.csv"),
        "runtime_seconds": perf_counter() - started,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(all_rows, OUTPUT_DIR / "ranked_suggestions.csv")
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "README.md").write_text(_render_report(report), encoding="utf-8")
    _save_figure(summary, OUTPUT_DIR / "top_k_coverage.png")
    return report


def _save_figure(summary: dict[str, object], path: Path) -> None:
    """Plot group coverage against the number of suggested candidates."""
    x_values = np.asarray(TOP_K)
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for split_name, metrics in summary.items():
        coverage = [metrics["top_k_coverage"][str(k)] for k in TOP_K]
        axis.plot(x_values, coverage, marker="o", linewidth=2, label=split_name.replace("_", " "))
    axis.set_xticks(x_values)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Suggested space-group count")
    axis.set_ylabel("Fraction containing the true group")
    axis.set_title("Space-group shortlist coverage")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _render_report(report: dict[str, object]) -> str:
    metrics = report["metrics"]
    lines = [
        "# Ranked space-group suggestions",
        "",
        f"Dataset revision: {report['dataset_revision']}; official test accessed: no.",
        f"Model: 80-feature Random Forest; ranking {report['space_group_vocabulary_size']} labels; each image's top {report['ranked_suggestion_count']} suggestions and scores are in ranked_suggestions.csv.",
        "Primary evaluation: four-fold material-grouped out-of-fold predictions from the official training partition. The fixed validation fold is shown separately and has already informed feature comparisons.",
        "",
        "| Suggested groups | OOF coverage | Candidate-list size | Share of label vocabulary | Previously used validation coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in TOP_K:
        oof = metrics["material_grouped_out_of_fold"]
        validation = metrics["previously_used_validation"]
        shortlist = oof["shortlist_sizes"][str(k)]
        lines.append(
            f"| {k} | {oof['top_k_coverage'][str(k)]:.3f} | {shortlist['candidate_groups']} | "
            f"{shortlist['fraction_of_label_vocabulary']:.1%} | "
            f"{validation['top_k_coverage'][str(k)]:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Material-grouped OOF mean reciprocal rank: {metrics['material_grouped_out_of_fold']['average_reciprocal_rank']:.3f}.",
            f"Median rank of the true group when found: {metrics['material_grouped_out_of_fold']['correct_group_rank_median']}.",
            f"The true label was absent from a fold model for {metrics['material_grouped_out_of_fold']['true_group_unavailable_count']} OOF images ({metrics['material_grouped_out_of_fold']['true_group_unavailable_fraction']:.1%}); these count as misses in all top-k coverage values.",
            "",
            "The scores in the CSV are the forest's uncalibrated ranking scores. They are useful for ordering a candidate list, not probabilities that the true 3D space group is correct. Labels are provisional at the stated spglib tolerance and image-only projection limits remain.",
            "Use a fixed top-k shortlist for now; score-thresholded lists would rely on probability calibration that we have not established. The CSV includes a row per training image with out-of-fold rankings, and a row per existing validation image with the selected fitted model's rankings.",
            "The OOF evaluation keeps material groups intact. Reduced-composition grouped stress testing was reported separately in the model comparison; it is not used as an inference feature.",
            "",
            "Figure: top_k_coverage.png. Reproduce with .venv/bin/python scripts/evaluate_space_group_suggestions.py.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["metrics"], indent=2))
    print(f"Suggestions: {OUTPUT_DIR / 'ranked_suggestions.csv'}")
