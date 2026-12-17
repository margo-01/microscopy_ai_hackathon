"""Train image-only CPU baselines on the pinned grouped development split."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from math import gcd
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from symmetrystem.features import combine_feature_groups, feature_names, image_feature_groups
from symmetrystem.parsing import parse_structure_answer
from symmetrystem.symmetry import determine_symmetry

DATASET = "knc6/microscopygpt-c2db-stem"
SPLIT_PATH = Path("reports/splits/train_validation_seed42.json")
OUTPUT_DIR = Path("reports/model_baselines")
ARTIFACT_DIR = Path("artifacts/model_baselines")
FEATURE_GROUPS = {
    "intensity": ("intensity",),
    "spectral": ("spectral",),
    "geometry": ("geometry",),
    "pics": ("pics",),
    "combined": ("intensity", "spectral", "geometry", "pics"),
    "combined_with_angular": ("intensity", "spectral", "angular", "geometry", "pics"),
    "combined_with_pair_distance": (
        "intensity",
        "spectral",
        "angular",
        "geometry",
        "pics",
        "pair_distance",
    ),
}
RANDOM_SEED = 42
SPACE_GROUP_SYMPREC_ANGSTROM = 0.01
RANDOM_FOREST_PARAMETERS = {
    "n_estimators": 250,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "n_jobs": 4,
    "random_state": RANDOM_SEED,
}


def _load_records() -> tuple[dict[str, list[dict[str, Any]]], dict[str, object]]:
    """Stream official training images and derive labels using the fixed group manifest."""
    from datasets import load_dataset

    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if manifest.get("dataset") != DATASET or manifest.get("split_source") != "official train only":
        raise ValueError("split manifest does not describe the expected official training source")
    train_ids = set(manifest["train_ids"])
    validation_ids = set(manifest["validation_ids"])
    if train_ids & validation_ids:
        raise RuntimeError("split manifest contains IDs in both partitions")
    if manifest.get("official_test_accessed") is not False:
        raise RuntimeError("split manifest does not certify that the official test was untouched")

    stream = load_dataset(
        DATASET,
        split="train",
        streaming=True,
        revision=manifest["revision"],
    ).select_columns(["id", "answer", "image"])
    records: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    failures: list[dict[str, str]] = []
    seen: set[str] = set()
    target_record_count = len(train_ids) + len(validation_ids)
    group_assignment = manifest["group_assignment"]
    feature_failure_count = 0
    for row in stream:
        identifier = str(row["id"])
        if identifier not in train_ids and identifier not in validation_ids:
            continue
        if identifier in seen:
            failures.append({"id": identifier, "failure": "duplicate ID in official training stream"})
            continue
        seen.add(identifier)
        try:
            structure = parse_structure_answer(row["answer"])
            symmetry = determine_symmetry(
                structure,
                symprec_angstrom=SPACE_GROUP_SYMPREC_ANGSTROM,
            )
            image = np.asarray(row["image"])
            if image.ndim != 2 or image.shape != (256, 256):
                raise ValueError(f"expected a 256x256 grayscale image, received {image.shape}")
            groups = image_feature_groups(image)
            if symmetry.space_group_number is None:
                raise ValueError("spglib returned no space-group label at the configured tolerance")
        except (KeyError, TypeError, ValueError, IndexError) as error:
            failures.append(
                {"id": identifier, "failure": f"{type(error).__name__}: {error}"}
            )
            continue

        feature_failure_count += int(bool(groups["pics"][0]))

        partition = "train" if identifier in train_ids else "validation"
        species_counts = Counter(structure.species)
        composition_divisor = gcd(*species_counts.values())
        reduced_composition = ";".join(
            f"{symbol}:{count // composition_divisor}"
            for symbol, count in sorted(species_counts.items())
        )
        records[partition].append(
            {
                "id": identifier,
                "material_group": group_assignment[identifier],
                "composition_group": reduced_composition,
                "space_group": int(symmetry.space_group_number),
                "layer_group": symmetry.layer_group_number,
                "element_count": structure.species_count,
                "structure": structure,
                "image": image if partition == "validation" else None,
                "features": groups,
            }
        )
        if len(seen) % 500 == 0:
            print(
                f"Processed {len(seen)}/{target_record_count} selected training images",
                flush=True,
            )

    expected_ids = train_ids | validation_ids
    missing = sorted(expected_ids - seen)
    if missing:
        failures.extend({"id": identifier, "failure": "ID absent from pinned train stream"} for identifier in missing)
    if failures:
        preview = failures[:10]
        raise RuntimeError(
            f"feature/label loading failed for {len(failures)} records; first failures: {preview}"
        )

    if len(records["train"]) != len(train_ids) or len(records["validation"]) != len(validation_ids):
        raise RuntimeError("loaded record counts do not match the grouped split manifest")
    _check_label_distributions(records, manifest)
    metadata = {
        "revision": manifest["revision"],
        "train_record_count": len(records["train"]),
        "validation_record_count": len(records["validation"]),
        "official_test_accessed": False,
        "id_feature_used": False,
        "answer_used_as_feature": False,
        "pics_detection_failure_count": feature_failure_count,
    }
    return records, metadata


def _check_label_distributions(
    records: dict[str, list[dict[str, Any]]], manifest: dict[str, object]
) -> None:
    """Warn, with the count differences, if reconstructed labels differ from the split audit.

    A warning, not an error: a few structures within 0.001 Å of the symprec edge can
    change space group between spglib/numpy builds (2 of 3,155 did on a fresh env).
    """
    for partition in ("train", "validation"):
        rows = records[partition]
        expected = manifest[partition]
        for label_key, manifest_key in (("space_group", "space_group"), ("element_count", "species_count")):
            observed = Counter(str(row[label_key]) for row in rows)
            difference = {
                label: observed.get(label, 0) - expected[manifest_key].get(label, 0)
                for label in sorted(set(observed) | set(expected[manifest_key]))
            }
            difference = {label: count for label, count in difference.items() if count}
            if difference:
                print(
                    f"WARNING: {partition} {label_key} labels differ from the split manifest "
                    f"(recomputed - manifest): {difference}",
                    flush=True,
                )


def _evaluate(
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> dict[str, object]:
    estimator.fit(x_train, y_train)
    prediction = estimator.predict(x_validation)
    probabilities = estimator.predict_proba(x_validation)
    model_classes = np.asarray(estimator.classes_)
    all_labels = np.unique(np.concatenate((y_train, y_validation)))
    order = np.argsort(probabilities, axis=1)[:, ::-1]
    top_labels = model_classes[order]
    top_k_accuracy = {
        str(k): float(
            np.mean([truth in top_labels[index, : min(k, top_labels.shape[1])] for index, truth in enumerate(y_validation)])
        )
        for k in (1, 3, 5)
    }
    matrix = confusion_matrix(y_validation, prediction, labels=all_labels)
    validation_labels = np.unique(y_validation)
    report = classification_report(
        y_validation,
        prediction,
        labels=validation_labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_validation, prediction)),
        "macro_f1": float(
            f1_score(
                y_validation,
                prediction,
                labels=np.unique(y_validation),
                average="macro",
                zero_division=0,
            )
        ),
        "top_k_accuracy": top_k_accuracy,
        "class_labels": [int(label) for label in all_labels],
        "train_class_labels": [int(label) for label in model_classes],
        "validation_class_support": {
            str(int(label)): int((y_validation == label).sum()) for label in all_labels
        },
        "confusion_matrix": matrix.tolist(),
        "per_class_report": report,
        "predictions": [int(label) for label in prediction],
        "probabilities": probabilities.tolist(),
        "model": estimator,
    }


def _fit_baselines(records: dict[str, list[dict[str, Any]]]) -> dict[str, object]:
    results: dict[str, object] = {}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for target_name, label_key in (
        ("space_group", "space_group"),
        ("element_count", "element_count"),
    ):
        train_rows = records["train"]
        validation_rows = records["validation"]
        y_train = np.asarray([row[label_key] for row in train_rows], dtype=np.int64)
        y_validation = np.asarray([row[label_key] for row in validation_rows], dtype=np.int64)
        dummy = DummyClassifier(strategy="prior")
        dummy_result = _evaluate(
            dummy,
            np.zeros((len(train_rows), 1)),
            y_train,
            np.zeros((len(validation_rows), 1)),
            y_validation,
        )
        dummy_result.pop("predictions")
        dummy_result.pop("probabilities")
        dummy_result.pop("model")
        feature_results: dict[str, object] = {}
        for feature_group, subgroups in FEATURE_GROUPS.items():
            x_train = np.vstack(
                [combine_feature_groups(row["features"], subgroups) for row in train_rows]
            )
            x_validation = np.vstack(
                [combine_feature_groups(row["features"], subgroups) for row in validation_rows]
            )
            model = RandomForestClassifier(**RANDOM_FOREST_PARAMETERS)
            fitted = _evaluate(model, x_train, y_train, x_validation, y_validation)
            model_object = fitted.pop("model")
            fitted.pop("predictions")
            fitted.pop("probabilities")
            fitted["feature_count"] = int(x_train.shape[1])
            fitted["top_feature_importance"] = _top_importance(
                model_object.feature_importances_,
                combine_feature_names(subgroups),
                limit=15,
            )
            feature_results[feature_group] = fitted
            if feature_group == "combined":
                import joblib

                joblib.dump(model_object, ARTIFACT_DIR / f"{target_name}_random_forest.joblib")
        results[target_name] = {
            "dummy_prior": dummy_result,
            "random_forest_by_feature_group": feature_results,
        }
    return results


def combine_feature_names(subgroups: tuple[str, ...]) -> list[str]:
    """Concatenate stable names in the same order as combine_feature_groups."""
    names = feature_names()
    return [name for group_name in subgroups for name in names[group_name]]


def _top_importance(
    importances: np.ndarray,
    names: list[str],
    *,
    limit: int,
) -> list[dict[str, object]]:
    order = np.argsort(importances)[::-1][:limit]
    return [
        {"feature": names[index], "importance": float(importances[index])}
        for index in order
    ]


def run_training() -> dict[str, object]:
    """Load the grouped split, extract image-only features and fit baseline classifiers."""
    started = perf_counter()
    records, metadata = _load_records()
    results = _fit_baselines(records)
    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    report: dict[str, object] = {
        "dataset": DATASET,
        "dataset_revision": metadata["revision"],
        "source_split": "official train only",
        "split_manifest": str(SPLIT_PATH),
        "split_seed": manifest["seed"],
        "split_grouping": manifest["grouping"],
        "symprec_angstrom_for_space_group_labels": SPACE_GROUP_SYMPREC_ANGSTROM,
        "labels": {
            "space_group": "3D spglib space group number; provisional at the stated symprec",
            "element_count": "number of distinct elements parsed from the answer; label only",
        },
        "inference_features": "image only; identifiers and answer strings are not model inputs",
        "preprocessing": "fixed image statistics, radial Fourier spectrum, column geometry and relative PICS feature definitions; no data-fitted scaler",
        "feature_groups": FEATURE_GROUPS,
        "feature_names": feature_names(),
        "training_configuration": {
            "random_forest": RANDOM_FOREST_PARAMETERS,
            "dummy_strategy": "prior class-frequency ranking",
            "cpu_workers": RANDOM_FOREST_PARAMETERS["n_jobs"],
            "available_cpu_count": os.cpu_count(),
            "xgboost_trained": False,
        },
        "metadata": metadata,
        "results": results,
        "runtime_seconds": perf_counter() - started,
        "saved_model_artifacts": {
            "space_group": str(ARTIFACT_DIR / "space_group_random_forest.joblib"),
            "element_count": str(ARTIFACT_DIR / "element_count_random_forest.joblib"),
        },
        "official_test_accessed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "README.md").write_text(_render_markdown(report), encoding="utf-8")
    _save_figures(report, OUTPUT_DIR)
    return report


def _render_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Image-only CPU baseline classifiers",
        "",
        f"Dataset revision: `{report['dataset_revision']}`; source: official `train` split only.",
        (
            f"Grouped split: {report['metadata']['train_record_count']} train / "
            f"{report['metadata']['validation_record_count']} validation records."
        ),
        "Official test accessed: no.",
            f"PICS peak detection failures represented by the feature flag: {report['metadata']['pics_detection_failure_count']}.",
        "",
        "## What was trained",
        "",
        (
            "Two separate classifiers predict (1) the supplied-cell number of distinct elements "
            "and (2) the 3D space-group number recomputed with spglib at `symprec=0.01 Å`. The "
            "space-group labels are provisional because the M0 tolerance sweep found many "
            "tolerance-sensitive structures. Answer strings and IDs supply labels/split membership "
            "only; neither is used as an input feature."
        ),
        "",
        (
            "A prior-frequency dummy classifier provides a simple baseline. Random Forests are "
            "trained separately on intensity statistics, radial Fourier spectrum, angular "
            "harmonics, peak geometry, pair distances, relative PICS features and selected "
            "combinations. The radial spectrum is a binned FFT power distribution; it is "
            "translation invariant and approximately rotation invariant. "
            "Raw image intensity statistics remain separate, so intensity-range variation is not "
            "silently normalized away. PICS quantiles are explicitly relative to each image's "
            "median integrated column signal."
        ),
        "",
        "Random Forest parameters: `" + json.dumps(RANDOM_FOREST_PARAMETERS, sort_keys=True) + "`.",
        "All feature definitions are fixed; no feature scaling or feature selection was fitted on validation.",
        "",
        "## Validation results",
        "",
    ]
    for target_name, result in report["results"].items():
        lines.extend(
            [
                f"### {target_name.replace('_', ' ').title()}",
                "",
                "| Feature set | Balanced accuracy | Macro F1 | Top-1 | Top-3 | Top-5 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        dummy = result["dummy_prior"]
        lines.append(
            f"| Prior dummy | {dummy['balanced_accuracy']:.3f} | {dummy['macro_f1']:.3f} | "
            f"{dummy['top_k_accuracy']['1']:.3f} | {dummy['top_k_accuracy']['3']:.3f} | "
            f"{dummy['top_k_accuracy']['5']:.3f} |"
        )
        for feature_group, score in result["random_forest_by_feature_group"].items():
            lines.append(
                f"| {feature_group} ({score['feature_count']} features) | "
                f"{score['balanced_accuracy']:.3f} | {score['macro_f1']:.3f} | "
                f"{score['top_k_accuracy']['1']:.3f} | {score['top_k_accuracy']['3']:.3f} | "
                f"{score['top_k_accuracy']['5']:.3f} |"
            )
        lines.extend(
            [
                "",
                "Validation support by class: `" + json.dumps(dummy["validation_class_support"], sort_keys=True) + "`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation and limits",
            "",
            (
                "Balanced accuracy averages recall across classes, so rare classes count as much "
                "as common ones. Macro F1 balances precision and recall for each class before "
            "averaging over classes represented in validation. Top-k accuracy asks whether the true label appears among the model's "
                "k highest-probability labels. Validation classes absent from training cannot be "
                "predicted; labels missing from validation cannot be evaluated there."
            ),
            "",
            (
                "This is a CPU baseline, not a reconstruction system. It does not infer atomic "
                "coordinates or element identities. Element identity/Z should be a later multi-label "
                "task after these count/space-group baselines. No pretrained model or official test "
                "data was used."
            ),
            "",
            "Confusion matrices: `confusion_matrices.png`. Metric overview: `metrics.png`.",
            f"Runtime: {report['runtime_seconds']:.1f} s on this machine.",
            "Model artifacts are saved under the ignored `artifacts/model_baselines/` directory.",
            "",
            "Reproduce with `.venv/bin/python scripts/train_baselines.py`.",
            "",
        ]
    )
    return "\n".join(lines)


def _save_figures(report: dict[str, object], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    feature_group_names = [
        name
        for name in FEATURE_GROUPS
        if name in report["results"]["element_count"]["random_forest_by_feature_group"]
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, target_name in zip(axes, ("element_count", "space_group"), strict=True):
        target_results = report["results"][target_name]
        scores = target_results["random_forest_by_feature_group"]
        x = np.arange(len(feature_group_names))
        accuracy = [scores[name]["balanced_accuracy"] for name in feature_group_names]
        macro = [scores[name]["macro_f1"] for name in feature_group_names]
        axis.bar(x - 0.18, accuracy, width=0.36, label="Balanced accuracy")
        axis.bar(x + 0.18, macro, width=0.36, label="Macro F1")
        axis.axhline(
            target_results["dummy_prior"]["balanced_accuracy"],
            color="black",
            linestyle="--",
            linewidth=1,
            label="Dummy balanced accuracy",
        )
        axis.set_xticks(x, feature_group_names, rotation=30, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(target_name.replace("_", " ").title())
        axis.set_ylabel("Validation score")
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "metrics.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, target_name in zip(axes, ("element_count", "space_group"), strict=True):
        score = report["results"][target_name]["random_forest_by_feature_group"]["combined"]
        matrix = np.asarray(score["confusion_matrix"], dtype=np.float64)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
        axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        labels = [str(label) for label in score["class_labels"]]
        axis.set_xticks(np.arange(len(labels)), labels, rotation=90)
        axis.set_yticks(np.arange(len(labels)), labels)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(f"{target_name.replace('_', ' ').title()} — combined features")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = run_training()
    for target_name, result in report["results"].items():
        combined = result["random_forest_by_feature_group"]["combined"]
        print(
            f"{target_name}: dummy_macro_f1={result['dummy_prior']['macro_f1']:.3f} "
            f"rf_macro_f1={combined['macro_f1']:.3f} "
            f"rf_top3={combined['top_k_accuracy']['3']:.3f}"
        )
    print(f"report={OUTPUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
