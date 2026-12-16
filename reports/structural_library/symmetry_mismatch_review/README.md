# External space-group mismatch review

This is a diagnostic review of external reference labels, not a change to the classifier or database. The stored computed space group continues to use `determine_symmetry` with `symprec=0.01 Å`, default angle tolerance, and axis 2 as the aperiodic direction for layer metadata. Source-reported labels are preserved separately. The official test split was not accessed.

## Most common label changes

The arrow means source-reported group → SymmetrySTEM-computed group at 0.01 Å.

| Source | Reported → computed | Count |
|---|---:|---:|
| jarvis_dft_2d | 164 → 12 | 2 |
| jarvis_dft_2d | 12 → 2 | 2 |
| jarvis_dft_2d | 162 → 2 | 2 |
| jarvis_dft_2d | 25 → 3 | 2 |
| jarvis_dft_2d | 11 → 2 | 2 |
| 2dmatpedia | 12 → 2 | 63 |
| 2dmatpedia | 2 → 1 | 41 |
| 2dmatpedia | 164 → 12 | 35 |
| 2dmatpedia | 11 → 2 | 34 |
| 2dmatpedia | 47 → 10 | 30 |

2DMatPedia is dominated by reductions to low-symmetry labels: 12→2 (63 records), 2→1 (41), 164→12 (35), 11→2 (34), and 47→10 (30). JARVIS has only 17 mismatches, with no single transition occurring more than twice.

## Tolerance check

A larger `symprec` allows spglib to treat atoms farther apart as symmetry-equivalent. It can reveal small relaxation distortions, but can also erase genuine distortions. It is not a license to replace the classifier's established 0.01 Å label.

| Source | Reported SG recovered at 0.01 Å | at 0.05 Å | at 0.10 Å | at 0.20 Å |
|---|---:|---:|---:|---:|
| jarvis_dft_2d | 0/17 | 15/17 | 15/17 | 15/17 |
| 2dmatpedia | 0/943 | 511/943 | 778/943 | 821/943 |

For 2DMatPedia, the source label reappears for 778/943 mismatches at 0.10 Å and 821/943 at 0.20 Å. This suggests many source cells carry relaxed distortions that lower the symmetry at 0.01 Å, but cannot prove that the source label is physically preferable. For JARVIS, 15/17 labels reappear at 0.05 Å. The extended sweep is in `extended_tolerance_sweep.csv`.

## Representative source cells

The source unit cells were inspected in SQLite and their symmetry was recomputed at the tolerances above. The figure shows projected fractional a/b positions repeated 2×2; labels indicate the species occupying each projected column. It is a structural visualization, not an image simulation.

| Record | Source label | Computed label (0.01 Å) | Lattice lengths (Å) | Angles (°) | Label recovered at |
|---|---:|---:|---|---|---:|
| JVASP-60237 (Te2Au) | 164 P-3m1 | 12 C2/m | 3.999, 3.998, 23.010 | 89.85, 90.00, 120.00 | 0.05 Å |
| 2dm-87 (GaTe) | 12 C2/m | 2 P-1 | 4.114, 5.444, 23.425 | 75.81, 79.25, 67.80 | 0.3 Å |
| 2dm-4 (MoCl2) | 166 R-3m | 12 C2/m | 3.167, 5.482, 21.439 | 101.00, 90.00, 90.00 | 0.3 Å |

![Mismatch transitions and tolerance recovery](mismatch_patterns.png)

![Representative projected structures](representative_projected_structures.png)

## Interpretation and unresolved questions

These results show that the mismatches are often tolerance-sensitive, especially for 2DMatPedia. A fixed setting at 0.01 Å is required for consistency with the trained labels, so the computed values remain the search labels. Source labels are not silently treated as truth, and no structures or labels were changed. The large tolerances needed for some entries (0.10–0.20 Å) warrant checking upstream relaxation settings and whether the source SG describes a parent/high-symmetry prototype rather than the final relaxed coordinates. The reports do not independently establish which symmetry is physically correct.

Reproduce with `.venv/bin/python scripts/review_external_symmetry_mismatches.py`.
