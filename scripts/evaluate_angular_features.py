"""Test whether rotationally invariant Fourier harmonics improve classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .evaluate_model_improvements import (
        _classification_metrics,
        _fit_estimator,
        _model_factories,
    )
    from .train_baselines import ARTIFACT_DIR, _load_records, _top_importance, combine_feature_names
else:
    from evaluate_model_improvements import (
        _classification_metrics,
        _fit_estimator,
        _model_factories,
    )
    from train_baselines import ARTIFACT_DIR, _load_records, _top_importance, combine_feature_names

from symmetrystem.features import combine_feature_groups

OUTPUT_DIR = Path("reports/model_improvements/angular_features")
FEATURE_SETS = {
    "baseline_64": ("intensity", "spectral", "geometry", "pics"),
    "angular_augmented": ("intensity", "spectral", "angular", "geometry", "pics"),
}
GROUPINGS = {
    "material_grouped": "material_group",
    "reduced_composition_grouped": "composition_group",
}
N_FOLDS = 4


def _cross_validate(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    grouping_name: str,
    target_name: str,
    model_names: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Collect pooled out-of-fold scores without splitting related records."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(splitter.split(matrix, labels, groups=groups))
    classes = np.unique(labels)
    results: dict[str, object] = {}
    factories = _model_factories(42)
    selected_factories = {
        name: factory
        for name, factory in factories.items()
        if model_names is None or name in model_names
    }
    for model_name, factory in selected_factories.items():
        probabilities = np.zeros((len(labels), len(classes)), dtype=np.float64)
        eligible = np.zeros_like(probabilities, dtype=bool)
        class_columns = {label: index for index, label in enumerate(classes)}
        for fold_number, (train_index, test_index) in enumerate(folds, start=1):
            if set(groups[train_index]) & set(groups[test_index]):
                raise RuntimeError(f"group leakage in {grouping_name} fold {fold_number}")
            estimator = factory()
            _fit_estimator(
                estimator,
                matrix[train_index],
                labels[train_index],
                model_name=model_name,
            )
            fold_probabilities = estimator.predict_proba(matrix[test_index])
            for model_column, label in enumerate(estimator.classes_):
                column = class_columns[label]
                probabilities[test_index, column] = fold_probabilities[:, model_column]
                eligible[test_index, column] = True
            print(
                f"{target_name} / {grouping_name} / {model_name}: fold {fold_number}/{N_FOLDS}",
                flush=True,
            )
        results[model_name] = _classification_metrics(
            labels, probabilities, classes, eligible
        )
    return {
        "record_count": len(labels),
        "group_count": len(np.unique(groups)),
        "models": results,
    }


def _fit_and_evaluate(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    *,
    target_name: str,
    label_key: str,
    feature_set: str,
    model_name: str,
) -> dict[str, object]:
    feature_groups = FEATURE_SETS[feature_set]
    x_train = np.vstack(
        [combine_feature_groups(row["features"], feature_groups) for row in train_rows]
    )
    x_validation = np.vstack(
        [combine_feature_groups(row["features"], feature_groups) for row in validation_rows]
    )
    y_train = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
    y_validation = np.asarray([row[label_key] for row in validation_rows], dtype=np.int64)
    estimator = _model_factories(42)[model_name]()
    _fit_estimator(estimator, x_train, y_train, model_name=model_name)
    probabilities = estimator.predict_proba(x_validation)
    classes = np.asarray(estimator.classes_)
    predictions = classes[np.argmax(probabilities, axis=1)]
    rankings = classes[np.argsort(probabilities, axis=1)[:, ::-1]]
    observed_labels = np.unique(y_validation)
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(y_validation, predictions)),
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
                        y_validation[i] in rankings[i, : min(k, len(classes))]
                        for i in range(len(y_validation))
                    ]
                )
            )
            for k in (1, 3, 5)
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
    artifact = ARTIFACT_DIR / f"{target_name}_angular_experiment.joblib"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, artifact)
    result["artifact_path"] = str(artifact)
    return result


def run() -> dict[str, object]:
    """Compare feature sets and classifiers using material and chemistry groups."""
    started = perf_counter()
    partitions, metadata = _load_records()
    train_rows = partitions["train"]
    validation_rows = partitions["validation"]
    all_results: dict[str, object] = {}
    selected_models: dict[str, dict[str, str]] = {}
    validation_results: dict[str, object] = {}

    for target_name, label_key in (
        ("space_group", "space_group"),
        ("element_count", "element_count"),
    ):
        labels = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
        feature_results: dict[str, object] = {}
        for feature_name, feature_groups in FEATURE_SETS.items():
            matrix = np.vstack(
                [
                    combine_feature_groups(row["features"], feature_groups)
                    for row in train_rows
                ]
            )
            feature_results[feature_name] = {}
            for grouping_name, group_key in GROUPINGS.items():
                groups = np.asarray([row[group_key] for row in train_rows], dtype=str)
                feature_results[feature_name][grouping_name] = _cross_validate(
                    matrix,
                    labels,
                    groups,
                    grouping_name=grouping_name,
                    target_name=f"{target_name} / {feature_name}",
                )

        selected_feature, selected_model = max(
            (
                (feature_name, model_name)
                for feature_name in FEATURE_SETS
                for model_name in feature_results[feature_name]["material_grouped"]["models"]
            ),
            key=lambda pair: feature_results[pair[0]]["material_grouped"]["models"][
                pair[1]
            ]["macro_f1"],
        )
        selected_models[target_name] = {
            "feature_set": selected_feature,
            "model": selected_model,
        }
        validation_results[target_name] = _fit_and_evaluate(
            train_rows,
            validation_rows,
            target_name=target_name,
            label_key=label_key,
            feature_set=selected_feature,
            model_name=selected_model,
        )
        all_results[target_name] = feature_results

    feature_sizes = {
        name: {
            "groups": list(groups),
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
        "selection_rule": "Highest pooled out-of-fold macro F1 under material-grouped CV; composition-grouped CV is a stress test.",
        "selected_models": selected_models,
        "cross_validation": all_results,
        "existing_validation": validation_results,
        "runtime_seconds": perf_counter() - started,
        "caveat": "The existing validation fold has informed earlier feature experiments; grouped CV is the primary comparison.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "README.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _render_report(report: dict[str, object]) -> str:
    lines = [
        "# Angular Fourier feature experiment",
        "",
        f"Dataset revision: {report['dataset_revision']}; official test accessed: no.",
        f"Training/validation records: {report['train_record_count']}/{report['validation_record_count']}.",
        "",
        "The baseline radial FFT descriptor discards direction. The added descriptor measures angular harmonics of Fourier power within radial frequency bands. Harmonic magnitudes remove arbitrary image rotation; even harmonic orders also remove reflection orientation. These are fixed image-only descriptors.",
        "Four-fold grouped cross-validation compares feature sets and CPU tree models. Material-grouped CV selects the model; reduced-composition-grouped CV tests transfer to formulas absent from each training fold.",
        "",
    ]
    for target_name, feature_results in report["cross_validation"].items():
        lines.extend([f"## {target_name.replace('_', ' ').title()}", ""])
        for feature_name, grouping_results in feature_results.items():
            lines.extend([f"### {feature_name}", ""])
            for grouping_name, grouping in grouping_results.items():
                lines.extend(
                    [
                        f"#### {grouping_name.replace('_', ' ').title()} ({grouping['record_count']} records; {grouping['group_count']} groups)",
                        "",
                        "| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for model_name, metrics in grouping["models"].items():
                    lines.append(
                        f"| {model_name} | {metrics['balanced_accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
                        f"{metrics['top_k_accuracy']['1']:.3f} | {metrics['top_k_accuracy']['3']:.3f} | "
                        f"{metrics['top_k_accuracy']['5']:.3f} | {metrics['multiclass_log_loss']:.3f} | "
                        f"{metrics['multiclass_brier_score']:.3f} | {metrics['expected_calibration_error_10_bins']:.3f} |"
                    )
                lines.append("")
        selected = report["selected_models"][target_name]
        validation = report["existing_validation"][target_name]
        lines.extend(
            [
                f"Selected by material-grouped CV: {selected['feature_set']} + {selected['model']}.",
                f"Previously used validation: balanced accuracy {validation['balanced_accuracy']:.3f}, macro F1 {validation['macro_f1']:.3f}, top-k {json.dumps(validation['top_k_accuracy'], sort_keys=True)}.",
                f"Leading feature importances: {json.dumps(validation['top_feature_importance'][:8])}.",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "Higher top-k means the true label is more often retained near the top of a ranked candidate list. Higher macro F1 means better precision/recall balance across observed classes. Lower log loss, Brier score and expected calibration error indicate better probability quality.",
            "A class absent from a fold's training labels is excluded from that fold's top-k ranking and counts as a failure.",
            f"Runtime: {report['runtime_seconds']:.1f} s. Reproduce with .venv/bin/python scripts/evaluate_angular_features.py.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    output = run()
    print(f"Selected: {output['selected_models']}")
    print(f"Report: {OUTPUT_DIR / 'README.md'}")
