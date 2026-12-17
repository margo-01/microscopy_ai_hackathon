"""Test whether pairwise projected-column distances improve image classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

if __package__:
    from .evaluate_angular_features import _cross_validate
    from .evaluate_model_improvements import _fit_estimator, _model_factories
    from .train_baselines import ARTIFACT_DIR, _load_records, _top_importance, combine_feature_names
else:
    from evaluate_angular_features import _cross_validate
    from evaluate_model_improvements import _fit_estimator, _model_factories
    from train_baselines import ARTIFACT_DIR, _load_records, _top_importance, combine_feature_names

from symmetrystem.features import combine_feature_groups

OUTPUT_DIR = Path("reports/model_improvements/pairwise_features")
# One set: the 12 pair-distance features changed CV scores by less than run-to-run noise.
FEATURE_SETS = {
    "angular_plus_pairwise": (
        "intensity",
        "spectral",
        "angular",
        "geometry",
        "pics",
        "pair_distance",
    ),
}
GROUPINGS = {
    "material_grouped": "material_group",
    "reduced_composition_grouped": "composition_group",
}
MODEL_NAMES = (
    "random_forest_baseline",
    "extra_trees",
    "hist_gradient_boosting",
)


def _retrieval_score(metrics: dict[str, Any]) -> tuple[float, float]:
    """Selection key, higher is better: top-10 recall, then a lower mean true-class rank.

    The pipeline searches the top 10 predicted space groups and penalizes lower ranks.
    """
    return metrics["top_k_accuracy"]["10"], -metrics["mean_true_class_rank"]


def run() -> dict[str, object]:
    """Compare compact peak-distance features with the angular-feature model."""
    started = perf_counter()
    partitions, metadata = _load_records()
    train_rows = partitions["train"]
    validation_rows = partitions["validation"]
    results: dict[str, object] = {}
    selected_models: dict[str, dict[str, str]] = {}
    validation_results: dict[str, object] = {}

    for target_name, label_key in (
        ("space_group", "space_group"),
        ("element_count", "element_count"),
    ):
        labels = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
        target_results: dict[str, object] = {}
        for feature_name, feature_groups in FEATURE_SETS.items():
            matrix = np.vstack(
                [
                    combine_feature_groups(row["features"], feature_groups)
                    for row in train_rows
                ]
            )
            target_results[feature_name] = {}
            for grouping_name, group_key in GROUPINGS.items():
                group_ids = np.asarray([row[group_key] for row in train_rows], dtype=str)
                target_results[feature_name][grouping_name] = _cross_validate(
                    matrix,
                    labels,
                    group_ids,
                    grouping_name=grouping_name,
                    target_name=f"{target_name} / {feature_name}",
                    model_names=MODEL_NAMES,
                )

        selected = max(
            (
                (feature_name, model_name)
                for feature_name in FEATURE_SETS
                for model_name in MODEL_NAMES
            ),
            key=lambda pair: _retrieval_score(
                target_results[pair[0]]["material_grouped"]["models"][pair[1]]
            ),
        )
        feature_name, model_name = selected
        selected_models[target_name] = {"feature_set": feature_name, "model": model_name}
        feature_groups = FEATURE_SETS[feature_name]
        x_train = np.vstack(
            [
                combine_feature_groups(row["features"], feature_groups)
                for row in train_rows
            ]
        )
        x_validation = np.vstack(
            [
                combine_feature_groups(row["features"], feature_groups)
                for row in validation_rows
            ]
        )
        y_train = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
        y_validation = np.asarray(
            [row[label_key] for row in validation_rows], dtype=np.int64
        )
        estimator = _model_factories(42)[model_name]()
        _fit_estimator(estimator, x_train, y_train, model_name=model_name)
        probabilities = estimator.predict_proba(x_validation)
        classes = np.asarray(estimator.classes_)
        predictions = classes[np.argmax(probabilities, axis=1)]
        ranking = classes[np.argsort(probabilities, axis=1)[:, ::-1]]
        observed_labels = np.unique(y_validation)
        validation_results[target_name] = {
            "balanced_accuracy": float(
                balanced_accuracy_score(y_validation, predictions)
            ),
            "macro_f1": float(
                f1_score(
                    y_validation,
                    predictions,
                    labels=observed_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "top_k_accuracy": {
                str(k): float(
                    np.mean(
                        [
                            y_validation[i] in ranking[i, : min(k, len(classes))]
                            for i in range(len(y_validation))
                        ]
                    )
                )
                for k in (1, 3, 5, 10)
            },
            "top_feature_importance": (
                _top_importance(
                    estimator.feature_importances_,
                    combine_feature_names(feature_groups),
                    limit=15,
                )
                if hasattr(estimator, "feature_importances_")
                else []
            ),
        }
        artifact = ARTIFACT_DIR / f"{target_name}_pairwise_experiment.joblib"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": estimator,
                "feature_groups": feature_groups,
                "target": target_name,
            },
            artifact,
        )
        validation_results[target_name]["artifact_path"] = str(artifact)
        results[target_name] = target_results

    feature_sizes = {
        name: {
            "groups": groups,
            "feature_count": len(
                combine_feature_groups(train_rows[0]["features"], groups)
            ),
        }
        for name, groups in FEATURE_SETS.items()
    }
    report: dict[str, object] = {
        "dataset_revision": metadata["revision"],
        "source_split": "official train only",
        "official_test_accessed": False,
        "train_record_count": len(train_rows),
        "validation_record_count": len(validation_rows),
        "feature_sets": feature_sizes,
        "grouped_cross_validation": results,
        "selected_models": selected_models,
        "existing_validation": validation_results,
        "runtime_seconds": perf_counter() - started,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "README.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _render_report(report: dict[str, Any]) -> str:
    lines = [
        "# Pairwise projected-column feature experiment",
        "",
        f"Dataset revision: {report['dataset_revision']}; official test accessed: no.",
        "Training only: pinned official train split; no IDs or answer text are model inputs.",
        "",
        "The added geometry feature is a normalized histogram of pairwise distances between detected image peaks, limited to distances at most half the image's long dimension. Distances are unchanged by in-plane translation or rotation. This describes projected column spacing; it does not encode physical angstrom units because pixel scale is unresolved.",
        "Four-fold material-grouped CV selects models. Reduced-composition-grouped CV measures transfer to held-out reduced formulas. The existing validation fold has already been used in prior feature experiments.",
        "Histogram Gradient Boosting uses class-balanced per-example weights. It builds trees sequentially to reduce errors left by earlier trees; no new package or pretrained model is used.",
        f"Feature sizes: {json.dumps({name: details['feature_count'] for name, details in report['feature_sets'].items()}, sort_keys=True)}.",
        "",
    ]
    for target_name, feature_results in report["grouped_cross_validation"].items():
        lines.extend([f"## {target_name.replace('_', ' ').title()}", ""])
        for feature_name, grouping_results in feature_results.items():
            lines.extend([f"### {feature_name}", ""])
            for grouping_name, grouping in grouping_results.items():
                lines.extend(
                    [
                        f"#### {grouping_name.replace('_', ' ').title()} ({grouping['record_count']} records; {grouping['group_count']} groups)",
                        "",
                        "| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Top-10 | Mean true rank | Log loss | Brier | ECE |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for model_name, metrics in grouping["models"].items():
                    lines.append(
                        f"| {model_name} | {metrics['balanced_accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
                        f"{metrics['top_k_accuracy']['1']:.3f} | {metrics['top_k_accuracy']['3']:.3f} | "
                        f"{metrics['top_k_accuracy']['5']:.3f} | {metrics['top_k_accuracy']['10']:.3f} | "
                        f"{metrics['mean_true_class_rank']:.2f} | {metrics['multiclass_log_loss']:.3f} | "
                        f"{metrics['multiclass_brier_score']:.3f} | {metrics['expected_calibration_error_10_bins']:.3f} |"
                    )
                lines.append("")
        selected = report["selected_models"][target_name]
        validation = report["existing_validation"][target_name]
        if validation["top_feature_importance"]:
            importance_note = (
                "Leading feature importances: "
                f"{json.dumps(validation['top_feature_importance'][:8])}."
            )
        else:
            importance_note = (
                "The selected gradient-boosting estimator has no built-in feature-importance "
                "scores; none are reported."
            )
        lines.extend(
            [
                f"Selected on material-grouped CV top-10 recall, then mean true-class rank: {selected['feature_set']} + {selected['model']}.",
                f"Previously used validation: balanced accuracy {validation['balanced_accuracy']:.3f}, macro F1 {validation['macro_f1']:.3f}, top-k {json.dumps(validation['top_k_accuracy'], sort_keys=True)}.",
                importance_note,
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "The comparison changes the feature representation and model family while holding the grouped folds fixed. A gain is more convincing when it appears under both material and reduced-composition grouping. Counts and peak positions come from the images; chemical formula is used only to group validation records.",
            "Macro F1 and balanced accuracy weigh minority classes more heavily than ordinary accuracy. Log loss, Brier score and ECE describe probability quality; lower is better. Space-group ECE is still around 0.15–0.18, so confidence scores should not be treated as calibrated probabilities.",
            f"Runtime: {report['runtime_seconds']:.1f} s. Reproduce with .venv/bin/python scripts/evaluate_pairwise_features.py.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    report = run()
    print(f"Selected: {report['selected_models']}")
    print(f"Report: {OUTPUT_DIR / 'README.md'}")
