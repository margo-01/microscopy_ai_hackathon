#!/bin/bash
# Rebuild everything the pipeline needs that is not in git: validation PNGs,
# the two classifiers and the structural library. Steps whose output exists
# are skipped. Streams the Hugging Face dataset (network) and downloads about
# 38 MB from Figshare. Steps 3-5 also rewrite their tracked reports; compare
# with `git diff --stat reports/` to check the rebuild matches.
#   PYTHON=/path/to/python scripts/build_artifacts.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
CACHE=cache/external_structures
mkdir -p "$CACHE"

download() {  # url, output path, expected md5 (Figshare computed_md5)
    if [ ! -f "$2" ]; then
        curl -fL --retry 3 -o "$2.part" "$1"
        mv "$2.part" "$2"
    fi
    echo "$3  $2" | md5sum -c -
}

echo "== 1/5 external structure snapshots (DOIs pinned in integrate_external_structures.py)"
download https://ndownloader.figshare.com/files/38521268 "$CACHE/jarvis_dft_2d_v8.zip" d0ef2601c2d0459e2f2190a53e672c15
download https://ndownloader.figshare.com/files/14399918 "$CACHE/2dmatpedia_v3.json" 4b201c32a308010d5024f44c3d6709fa

echo "== 2/5 validation PNGs (rows 7-246, matching the tracked answer files)"
if [ ! -f data_exports/validation_examples/validation_row_0246.png ]; then
    "$PYTHON" scripts/export_test_examples.py --split validation --start-index 6 --count 240
fi

echo "== 3/5 classifiers"
if [ ! -f artifacts/model_baselines/space_group_pairwise_experiment.joblib ] \
    || [ ! -f artifacts/model_baselines/element_count_pairwise_experiment.joblib ]; then
    "$PYTHON" scripts/evaluate_pairwise_features.py
fi

echo "== 4-5/5 structural library (internal, then external records)"
STAMP=artifacts/structural_library/.complete
if [ ! -f "$STAMP" ]; then
    # A library left by an interrupted run fails the build script's reuse check.
    rm -f artifacts/structural_library/internal_training.sqlite
    "$PYTHON" scripts/build_internal_structural_library.py
    "$PYTHON" scripts/integrate_external_structures.py
    touch "$STAMP"
fi
echo "== done"
