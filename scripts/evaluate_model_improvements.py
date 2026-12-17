"""Compare small CPU classifier variants with grouped cross-validation."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

if __package__:
    from .train_baselines import (
        ARTIFACT_DIR,
        RANDOM_FOREST_PARAMETERS,
        _load_records,
        _top_importance,
        combine_feature_names,
    )
else:
    from train_baselines import (
        ARTIFACT_DIR,
        RANDOM_FOREST_PARAMETERS,
        _load_records,
        _top_importance,
        combine_feature_names,
    )

from symmetrystem.features import combine_feature_groups

RESULT_PATH = Path("reports/model_improvements/results.json")
REPORT_PATH = Path("reports/model_improvements/README.md")
N_FOLDS = 4
TOP_K = (1, 3, 5, 10)


def _model_factories(seed: int) -> dict[str, Any]:
    """Return a small, predeclared set of CPU tree models for comparison."""
    return {
        "random_forest_baseline": lambda: RandomForestClassifier(
            **{**RANDOM_FOREST_PARAMETERS, "n_estimators": 250, "random_state": seed}
        ),
        "random_forest_leaf1": lambda: RandomForestClassifier(
            **{
                **RANDOM_FOREST_PARAMETERS,
                "n_estimators": 250,
                "min_samples_leaf": 1,
                "random_state": seed,
            }
        ),
        "random_forest_unweighted": lambda: RandomForestClassifier(
            **{
                **RANDOM_FOREST_PARAMETERS,
                "n_estimators": 250,
                "class_weight": None,
                "random_state": seed,
            }
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=250,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=4,
            random_state=seed,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        ),
    }


def _fit_estimator(
    estimator: Any,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    model_name: str,
) -> Any:
    """Fit gradient boosting with per-example class weights."""
    if model_name == "hist_gradient_boosting":
        weights = compute_sample_weight(class_weight="balanced", y=labels)
        estimator.fit(features, labels, sample_weight=weights)
    else:
        estimator.fit(features, labels)
    return estimator


def _classification_metrics(
    truth: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray,
    eligible_classes: np.ndarray,
) -> dict[str, object]:
    """Summarize pooled out-of-fold probabilities and classification decisions."""
    predictions = classes[np.argmax(probabilities, axis=1)]
    rank_scores = np.where(eligible_classes, probabilities, -1.0)
    ranking = classes[np.argsort(rank_scores, axis=1)[:, ::-1]]
    labels = np.unique(truth)
    one_hot = np.zeros_like(probabilities)
    class_to_column = {label: index for index, label in enumerate(classes)}
    for row_index, label in enumerate(truth):
        one_hot[row_index, class_to_column[label]] = 1.0
    confidence = probabilities.max(axis=1)
    correct = predictions == truth
    calibration_error = 0.0
    calibration_bins = []
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidence >= lower) & (
            (confidence < upper) if upper < 1 else (confidence <= upper)
        )
        if selected.any():
            bin_accuracy = float(correct[selected].mean())
            bin_confidence = float(confidence[selected].mean())
            calibration_error += float(selected.mean()) * abs(bin_accuracy - bin_confidence)
            calibration_bins.append(
                {
                    "count": int(selected.sum()),
                    "mean_confidence": bin_confidence,
                    "accuracy": bin_accuracy,
                }
            )
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=labels, average="macro", zero_division=0)),
        "top_k_accuracy": {
            str(k): float(
                np.mean(
                    [
                        truth[i]
                        in ranking[i, : min(k, int(eligible_classes[i].sum()))]
                        for i in range(len(truth))
                    ]
                )
            )
            for k in TOP_K
        },
        # 1-based position of the true class in each image's ranking, averaged over images.
        "mean_true_class_rank": float(np.mean(np.argmax(ranking == truth[:, None], axis=1) + 1)),
        "multiclass_log_loss": float(log_loss(truth, clipped, labels=classes)),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "expected_calibration_error_10_bins": calibration_error,
        "calibration_bins": calibration_bins,
    }


def _cross_validate(
    matrix: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    grouping_name: str,
    target_name: str,
) -> dict[str, object]:
    """Collect one out-of-fold probability per record without group leakage."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(splitter.split(matrix, labels, groups=group_ids))
    classes = np.unique(labels)
    candidate_results: dict[str, object] = {}
    for model_name, factory in _model_factories(42).items():
        probabilities = np.zeros((len(labels), len(classes)), dtype=np.float64)
        eligible_classes = np.zeros_like(probabilities, dtype=bool)
        fold_summaries = []
        for fold_number, (train_index, test_index) in enumerate(folds, start=1):
            if set(group_ids[train_index]) & set(group_ids[test_index]):
                raise RuntimeError(f"group leakage in {grouping_name} fold {fold_number}")
            estimator = factory()
            _fit_estimator(
                estimator,
                matrix[train_index],
                labels[train_index],
                model_name=model_name,
            )
            fold_probabilities = estimator.predict_proba(matrix[test_index])
            class_columns = {label: index for index, label in enumerate(classes)}
            for estimator_column, label in enumerate(estimator.classes_):
                probabilities[test_index, class_columns[label]] = fold_probabilities[:, estimator_column]
                eligible_classes[test_index, class_columns[label]] = True
            fold_prediction = estimator.classes_[np.argmax(fold_probabilities, axis=1)]
            fold_summaries.append(
                {
                    "fold": fold_number,
                    "train_records": len(train_index),
                    "validation_records": len(test_index),
                    "train_classes": len(estimator.classes_),
                    "validation_classes": len(np.unique(labels[test_index])),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(labels[test_index], fold_prediction)
                    ),
                }
            )
            print(
                f"{target_name} / {grouping_name} / {model_name}: fold {fold_number}/{N_FOLDS}",
                flush=True,
            )
        candidate_results[model_name] = {
            **_classification_metrics(labels, probabilities, classes, eligible_classes),
            "folds": fold_summaries,
        }
    return {
        "record_count": len(labels),
        "group_count": len(np.unique(group_ids)),
        "fold_count": N_FOLDS,
        "models": candidate_results,
    }


def _fit_selected_model(
    records: list[dict[str, Any]],
    label_key: str,
    model_name: str,
    *,
    output_path: Path,
) -> dict[str, object]:
    """Fit a selected model on the training fold and evaluate the fixed validation fold."""
    train = [combine_feature_groups(row["features"], ("intensity", "spectral", "geometry", "pics")) for row in records if row["partition"] == "train"]
    validation = [combine_feature_groups(row["features"], ("intensity", "spectral", "geometry", "pics")) for row in records if row["partition"] == "validation"]
    y_train = np.asarray([row[label_key] for row in records if row["partition"] == "train"], dtype=np.int64)
    y_validation = np.asarray([row[label_key] for row in records if row["partition"] == "validation"], dtype=np.int64)
    estimator = _model_factories(42)[model_name]()
    _fit_estimator(
        estimator,
        np.vstack(train),
        y_train,
        model_name=model_name,
    )
    probabilities = estimator.predict_proba(np.vstack(validation))
    classes = np.asarray(estimator.classes_)
    truth_classes = np.unique(y_validation)
    predictions = classes[np.argmax(probabilities, axis=1)]
    rankings = classes[np.argsort(probabilities, axis=1)[:, ::-1]]
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_validation, predictions)),
        "macro_f1": float(f1_score(y_validation, predictions, labels=truth_classes, average="macro", zero_division=0)),
        "top_k_accuracy": {
            str(k): float(np.mean([y_validation[i] in rankings[i, : min(k, len(classes))] for i in range(len(y_validation))]))
            for k in TOP_K
        },
        "train_class_count": len(classes),
        "validation_records": len(y_validation),
        "top_feature_importance": (
            _top_importance(
                estimator.feature_importances_,
                combine_feature_names(("intensity", "spectral", "geometry", "pics")),
                limit=15,
            )
            if hasattr(estimator, "feature_importances_")
            else []
        ),
    }
    import joblib

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, output_path)
    return metrics


def run() -> dict[str, object]:
    """Compare models on train-fold CV and fit the CV-selected model once."""
    started = perf_counter()
    partitions, metadata = _load_records()
    train_rows = [{**row, "partition": "train"} for row in partitions["train"]]
    validation_rows = [{**row, "partition": "validation"} for row in partitions["validation"]]
    all_rows = train_rows + validation_rows
    feature_groups = ("intensity", "spectral", "geometry", "pics")
    matrix = np.vstack(
        [combine_feature_groups(row["features"], feature_groups) for row in train_rows]
    )
    cv_results: dict[str, object] = {}
    selected_models: dict[str, str] = {}
    validation_results: dict[str, object] = {}
    for target_name, label_key in (("space_group", "space_group"), ("element_count", "element_count")):
        labels = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
        target_cv: dict[str, object] = {}
        for grouping_name, group_key in (
            ("material_grouped", "material_group"),
            ("reduced_composition_grouped", "composition_group"),
        ):
            groups = np.asarray([row[group_key] for row in train_rows], dtype=str)
            target_cv[grouping_name] = _cross_validate(
                matrix,
                labels,
                groups,
                grouping_name=grouping_name,
                target_name=target_name,
            )
        material_models = target_cv["material_grouped"]["models"]
        selected_name = max(
            material_models,
            key=lambda name: material_models[name]["macro_f1"],
        )
        selected_models[target_name] = selected_name
        output_path = ARTIFACT_DIR / f"{target_name}_improved.joblib"
        validation_results[target_name] = _fit_selected_model(
            all_rows,
            label_key,
            selected_name,
            output_path=output_path,
        )
        cv_results[target_name] = target_cv
    result: dict[str, object] = {
        "dataset_revision": metadata["revision"],
        "source_split": "official train only",
        "training_partition_records": len(train_rows),
        "existing_validation_records": len(validation_rows),
        "official_test_accessed": False,
        "features": list(feature_groups),
        "feature_count": int(matrix.shape[1]),
        "grouping_definitions": {
            "material_grouped": "existing leakage-aware material/structure groups from the pinned split manifest",
            "reduced_composition_grouped": "all records with the same reduced chemical formula are held in one fold; composition is split metadata only, not a model input",
        },
        "model_selection": "Select the model with highest pooled out-of-fold macro F1 under material-grouped CV; report reduced-composition grouping as a stress test.",
        "selected_models": selected_models,
        "cross_validation": cv_results,
        "selected_model_existing_validation": validation_results,
        "runtime_seconds": perf_counter() - started,
        "caveat": "The existing validation split has already been used for earlier feature ablations; new grouped CV is the primary comparison for this experiment.",
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    REPORT_PATH.write_text(_render_report(result), encoding="utf-8")
    return result


def _render_report(result: dict[str, object]) -> str:
    lines = [
        "# Grouped model improvement experiment",
        "",
        f"Dataset revision: `{result['dataset_revision']}`; official test accessed: no.",
        f"Training fold: {result['training_partition_records']} records; existing validation: {result['existing_validation_records']} records.",
        f"Features: {result['feature_count']} fixed image-only measurements: {', '.join(result['features'])}.",
        "",
        "The four-way cross-validation selects a model by pooled out-of-fold macro F1 under the existing material/structure groups. The reduced-formula grouping is a harder chemistry-transfer stress test and is not used to select the model.",
        "The earlier validation fold has already informed the first feature ablation; treat the grouped cross-validation as the primary comparison here.",
        "",
    ]
    for target_name, target_cv in result["cross_validation"].items():
        lines.extend([f"## {target_name.replace('_', ' ').title()}", ""])
        for grouping_name, grouping_result in target_cv.items():
            lines.extend(
                [
                    f"### {grouping_name.replace('_', ' ').title()} ({grouping_result['record_count']} records, {grouping_result['group_count']} groups)",
                    "",
                    "| Model | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for model_name, metrics in grouping_result["models"].items():
                lines.append(
                    f"| {model_name} | {metrics['balanced_accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
                    f"{metrics['top_k_accuracy']['1']:.3f} | {metrics['top_k_accuracy']['3']:.3f} | "
                    f"{metrics['top_k_accuracy']['5']:.3f} | {metrics['multiclass_log_loss']:.3f} | "
                    f"{metrics['multiclass_brier_score']:.3f} | {metrics['expected_calibration_error_10_bins']:.3f} |"
                )
            lines.append("")
        selected_name = result["selected_models"][target_name]
        fixed = result["selected_model_existing_validation"][target_name]
        lines.extend(
            [
                f"Selected from material-grouped CV by macro F1: `{selected_name}`.",
                f"On the previously used validation fold: balanced accuracy `{fixed['balanced_accuracy']:.3f}`, macro F1 `{fixed['macro_f1']:.3f}`, top-k `{json.dumps(fixed['top_k_accuracy'], sort_keys=True)}`.",
                f"Training classes: {fixed['train_class_count']}; top feature importances: `{json.dumps(fixed['top_feature_importance'][:8])}`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "Top-k asks whether the true label appears in the k highest-probability classes. Macro F1 weighs each observed class equally. Multiclass log loss and Brier score penalize overconfident wrong probabilities; lower is better. ECE summarizes the gap between confidence and accuracy in ten confidence bins; lower is better, though bins can be noisy for small samples.",
            "Composition-grouped performance estimates transfer to reduced formulas absent from the training fold. This is intentionally harder than ordinary random or material-grouped validation and may be low when the same chemical system is informative about structure.",
            "Composition is used only to form splits; no formula or ID is an inference feature. Space-group labels remain tolerance-sensitive, and a 2D projection cannot uniquely reveal all 3D symmetry.",
            f"Runtime: {result['runtime_seconds']:.1f} s. Reproduce with `.venv/bin/python scripts/evaluate_model_improvements.py`.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    report = run()
    print(f"Selected models: {report['selected_models']}")
    print(f"Report: {REPORT_PATH}")
