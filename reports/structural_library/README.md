# Structural reference library and retrieval example

> **Report snapshot note:** the retrieval results and FFT figure below were generated before the peak-detector cleanup documented in `METHODS.md`. The detector now uses radial-median whitening, wider local-maximum suppression, and a weak-peak cutoff. The pinned dataset could not be reloaded in the current offline environment, so these saved validation rankings are historical and have not been recomputed with the updated detector.

## Beginner's guide

The ML dataset teaches a model from image/label examples. The structural library stores candidate atomic arrangements. Prediction ranks space groups from image-derived features; retrieval searches the library for structures carrying those labels. A ranked label is a soft search hint, not a structural answer.

All records preserve the source cell and orientation. An optional 3D primitive cell is stored beside it, not in place of it, because cell standardization can reorder axes or reduce atom counts. Labels use the classifier's spglib settings: symprec 0.01 Å, default angle tolerance, and layer aperiodic axis 2. Label tolerance sweeps measure stability, not physical truth.

Internal training duplicates were collapsed using exact rounded source-cell fingerprints and a species-aware pymatgen StructureMatcher (`ltol=0.02`, `stol=0.10`, `angle_tol=1°`, primitive cells, no scaling/supercells). External source records remain separate so their reported lattice constants and angles are preserved. Validation entries are never inserted into the library.

## Schema and search

SQLite tables store full structures, optional 3D primitive structures and mappings, source IDs/revision/split/license status, space/layer groups and Hall metadata, tolerance-stability diagnostics, species counts, Wyckoff letters/equivalent sites, lattice matrices/lengths/angles, projected fractional columns, element occupancy matrices and relative per-column `sum(occupancy * Z^1.7)` signatures. Image positions have no calibrated angstrom/pixel scale. The Z-based signature is a model-derived descriptor, not absolute PICS.

```mermaid
flowchart LR
  I[Image-derived features] --> C[Frozen SG and element-count classifiers]
  C --> R[Top-5 SG and ranked element counts]
  R --> Q[SQLite candidate lookup]
  Q --> P[Optional user element-pool filter]
  P --> G[Projected lattice-shape ranking]
  G --> H[Candidate cells with lattice metrics]
  H --> F[Later: PICS screen and forward simulation]
  V[Validation structure] -. evaluation only .-> E[Prototype recall metrics]
```

## One validation-image retrieval

Query record: `NbCl2-89b4b6ddbab0_1x1x1_001` (the answer is shown only for post-retrieval evaluation). Classifier retrained: no. Official test accessed: no.

| Retrieval setting | Candidate prototypes |
|---|---:|
| Top 3 predicted space groups | 1209 |
| Top 5 predicted space groups | 3195 |

Candidate source record counts in the full library: {'2dmatpedia': 6351, 'jarvis_dft_2d': 1103, 'microscopygpt_c2db_stem': 2524}.
Retrieved candidates include `a`, `b`, `c` in Å and `alpha`, `beta`, `gamma` in degrees in `retrieved_candidates.csv`; these are the original database cell metrics, not metrics re-standardized by our importer.
The CSV also lists `element_symbols` and `species_count`. To apply a user-supplied allowed-element pool after retrieval, run `.venv/bin/python scripts/filter_candidate_list.py` and enter symbols separated by commas. Candidate species must be a subset of the entered pool; the filter does not require every selected element or an equal element count, and it preserves the classifier ranking.

Candidate counts per predicted label: SG 187: 632, SG 38: 178, SG 156: 399, SG 12: 750, SG 164: 1236.

Element-count classifier ranking: 2 elements (0.827), 3 elements (0.171), 4 elements (0.002), 1 elements (0.000). Scores are uncalibrated ranking values; alternate counts remain available.

The FFT estimator found 32 reciprocal peaks. Candidates are sorted by space-group rank, element-count rank, then scale-free lattice-shape error. Absolute Å/pixel is not calibrated; the candidate-implied scale column is diagnostic only and does not filter candidates.

Candidate-budget comparison: each cell is `recalled framework matches / all 8 framework matches available in this library`; this is one validation image, not a population estimate.

| Budget | SG only | SG + count | SG + count + lattice |
|---:|---:|---:|---:|
| 10 | 0/8 | 0/8 | 0/8 |
| 25 | 0/8 | 0/8 | 0/8 |
| 50 | 0/8 | 0/8 | 0/8 |
| 100 | 0/8 | 0/8 | 0/8 |
| 250 | 0/8 | 0/8 | 1/8 |

Tolerance sweep over 9970 prototypes: {'tolerance_sensitive_or_incomplete': 3256, 'stable_over_tested_tolerances': 6714}. Tolerance stability is a reproducibility diagnostic, not a guarantee that the label is correct.

Example query (using the saved top-three classifier ranks):

```python
from symmetrystem.structural_library import query_by_space_groups
candidates = query_by_space_groups(
    'artifacts/structural_library/internal_training.sqlite',
    [(187, 0.393), (38, 0.122), (156, 0.111)],
)
print(len(candidates))  # 1209 source-specific candidate records in this example
```

Correct-prototype check over the full library: 0 chemically matching and 8 species-agnostic framework matches were available. Top-3/top-5 recall was exact n/a/n/a and framework 0.75/0.75. `n/a` means no matching prototype exists in the library, so recall cannot be measured. Framework matches in the true space group: 2.

Runtime: build and symmetry diagnostics reused (not timed); classifier inference 0.0305 s; element-count inference 0.0278 s; top-5 SQLite search 0.4669 s; count and lattice ranking 4.24 s; full-library prototype-match audit 8.63 s. A reused database was already revision-matched. Fresh build time includes pairwise duplicate matching and multiple symmetry tolerances.

![Validation retrieval example](retrieval_example.png)

![Structural library space-group counts](library_space_group_counts.png)

![Validation image and its detected reciprocal-space peaks](lattice_periodicity_example.png)

## External sources and safeguards

Imported sources: JARVIS-DFT-2D Figshare v8 (1,103 structures) and 2DMatPedia Figshare v3 (6,351 structures). Pinned local snapshots, checksums, source IDs, source-reported symmetry labels and license notes are in `external_integration.json`; exact/matcher overlap records are in `external_structure_overlaps.csv`. The validation overlap audit used only the pinned official training stream's `id` and `answer` fields. No official test data were accessed.

Computed labels differ from source-reported groups for 17 JARVIS and 943 2DMatPedia records; the source labels remain provenance, and SymmetrySTEM's 0.01 Å labels drive search. Review the transitions in `external_symmetry_label_mismatches.csv` and `symmetry_mismatch_review/`. The train/validation overlap audit found no external structural matches under the documented matcher; test overlap is unknown. Dataset-specific reuse licenses remain unverified.

![External source coverage, groups and cell lengths](external_source_coverage.png)

Sources: [JARVIS-DFT documentation](https://jarvis-materials-design.github.io/dbdocs/jarvisdft/), [JARVIS atom format tutorial](https://github.com/JARVIS-Materials-Design/jarvis/blob/master/docs/source/tutorials.rst), [2DMatPedia data paper](https://www.nature.com/articles/s41597-019-0097-3).

## Limitations and next decision gate

Lattice-shape error is a heuristic ranking feature, not a probability. Fourier harmonics and missing motif peaks can lead to an incorrect peak-to-cell assignment; the free uniform scale means this does not yet validate absolute lattice constants. Full source a,b,c and angle values remain available for review. A projection cannot determine z, vacuum c, or all species. Validation prototype recall is overlap-aware: the split has no detected external matches under the stated fingerprint and matcher rules, but test-set overlap remains unknown because the test set was not accessed. Candidate volume is not equivalent to candidate correctness. Source-dataset reuse licenses remain unverified from the dataset landing-page metadata; cite both sources and confirm terms before redistribution.

Reproduce from the repository root with `.venv/bin/python scripts/build_internal_structural_library.py`. The command streams only the pinned official training split, uses the existing saved classifier without retraining, and writes the SQLite database under ignored `artifacts/`.
