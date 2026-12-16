# Training structure and symmetry audit

Dataset: `knc6/microscopygpt-c2db-stem`  
Revision: `0db756fb10712364f3f870e17dea2ae18442ee37`  
Split: `train`; fields read: `id`, `answer`; records: 3155  
Parsed: 3155; parse failures: 0; spglib returned no label: 0

## Interpretation

1197 of 3155 records kept one space-group number across all six tolerances; 1958 changed at least once. Stability is not proof of correctness.
Layer-group labels were stable across all tolerances for 1197 of 3155 records; 1958 changed at least once. Between 0.01 and 0.02 Å, 364 records changed layer-group label.
The longest supplied lattice axis was axis 2 for 3155 of 3155 records; the minimum longest/second-longest length ratio was 1.448. Layer labels use axis 2 as aperiodic, so verify that this geometric indicator agrees with physical slab orientation.
Layer groups were calculated separately with the third axis treated as aperiodic. The cell convention and printed coordinate precision remain assumptions.
Between 0.01 and 0.02 Å, 364 records (11.5%) changed space-group label; therefore the provisional 0.01 Å label should not be used as a hard constraint without uncertainty handling.

### Pairwise space-group changes

Counts show records whose labels differ between each pair of tolerances.

| tolerance pair (Å) | changed records |
|---|---:|
| 0.001 → 0.005 | 877 |
| 0.001 → 0.010 | 1399 |
| 0.001 → 0.020 | 1693 |
| 0.001 → 0.050 | 1764 |
| 0.001 → 0.100 | 1958 |
| 0.005 → 0.010 | 550 |
| 0.005 → 0.020 | 856 |
| 0.005 → 0.050 | 933 |
| 0.005 → 0.100 | 1198 |
| 0.010 → 0.020 | 364 |
| 0.010 → 0.050 | 471 |
| 0.010 → 0.100 | 784 |
| 0.020 → 0.050 | 124 |
| 0.020 → 0.100 | 466 |
| 0.050 → 0.100 | 359 |

## Space-group counts by `symprec` (Å)

| symprec | group: count |
|---:|---|
| 0.001 | 1: 348, 10: 23, 11: 73, 111: 4, 115: 273, 12: 585, 123: 70, 127: 22, 129: 212, 14: 33, 2: 60, 25: 28, 3: 1, 31: 27, 38: 590, 4: 4, 47: 4, 5: 33, 53: 3, 55: 2, 59: 301, 6: 93, 65: 24, 7: 23, 8: 317, 99: 2 |
| 0.005 | 1: 241, 10: 23, 11: 78, 111: 4, 115: 273, 12: 372, 123: 70, 127: 22, 129: 212, 14: 33, 156: 156, 164: 312, 187: 242, 191: 2, 2: 65, 25: 29, 3: 1, 31: 19, 38: 358, 4: 6, 47: 4, 5: 20, 53: 3, 55: 2, 59: 309, 6: 77, 65: 22, 7: 24, 8: 174, 99: 2 |
| 0.010 | 1: 117, 10: 24, 11: 89, 111: 7, 115: 273, 12: 421, 123: 77, 127: 23, 129: 215, 14: 33, 143: 1, 156: 191, 164: 389, 17: 1, 187: 398, 191: 16, 2: 68, 25: 42, 28: 3, 3: 1, 31: 11, 38: 203, 4: 7, 47: 6, 5: 50, 53: 3, 55: 2, 59: 325, 6: 40, 65: 13, 7: 25, 8: 78, 99: 3 |
| 0.020 | 1: 52, 10: 28, 11: 87, 111: 15, 115: 275, 12: 420, 123: 96, 127: 25, 129: 225, 13: 1, 14: 33, 143: 1, 147: 1, 150: 1, 156: 189, 157: 2, 162: 79, 164: 398, 17: 4, 187: 399, 189: 61, 191: 26, 2: 59, 25: 47, 28: 6, 31: 14, 35: 1, 38: 130, 4: 13, 47: 3, 5: 16, 53: 3, 59: 326, 6: 30, 65: 4, 7: 22, 8: 62, 99: 1 |
| 0.050 | 1: 23, 10: 29, 11: 89, 111: 15, 115: 275, 12: 449, 123: 102, 127: 26, 129: 231, 13: 1, 14: 31, 143: 1, 147: 1, 150: 1, 156: 175, 157: 2, 162: 79, 164: 416, 17: 8, 187: 399, 189: 56, 191: 36, 2: 45, 25: 43, 28: 7, 31: 17, 35: 1, 38: 123, 4: 14, 47: 3, 5: 20, 53: 3, 55: 1, 59: 333, 6: 26, 65: 4, 7: 18, 8: 52 |
| 0.100 | 1: 20, 10: 31, 11: 89, 111: 15, 115: 275, 12: 257, 123: 106, 127: 26, 129: 233, 13: 1, 14: 31, 143: 1, 147: 1, 150: 1, 156: 211, 157: 2, 162: 79, 164: 613, 17: 10, 187: 491, 189: 52, 191: 40, 2: 40, 25: 45, 28: 6, 3: 1, 31: 23, 35: 1, 38: 33, 4: 12, 47: 2, 5: 20, 53: 3, 55: 1, 59: 332, 6: 19, 65: 3, 7: 12, 8: 17 |

## Layer-group counts by `symprec` (Å)

| symprec | group: count |
|---:|---|
| 0.001 | 1: 348, 10: 33, 11: 69, 13: 317, 14: 22, 15: 73, 17: 33, 18: 585, 2: 60, 23: 12, 27: 16, 32: 27, 35: 590, 37: 4, 4: 24, 42: 3, 44: 2, 46: 301, 47: 24, 5: 23, 55: 2, 57: 4, 59: 273, 6: 1, 61: 70, 63: 22, 64: 212, 8: 1, 9: 4 |
| 0.005 | 1: 243, 10: 20, 11: 63, 13: 174, 14: 22, 15: 78, 17: 33, 18: 370, 2: 65, 23: 12, 27: 17, 32: 19, 35: 358, 37: 4, 4: 14, 42: 3, 44: 2, 46: 309, 47: 22, 5: 24, 55: 2, 57: 4, 59: 273, 6: 1, 61: 70, 63: 22, 64: 212, 69: 156, 72: 312, 78: 242, 8: 1, 80: 2, 9: 6 |
| 0.010 | 1: 117, 10: 50, 11: 36, 13: 78, 14: 24, 15: 89, 17: 33, 18: 421, 2: 68, 20: 1, 23: 14, 27: 28, 3: 1, 31: 3, 32: 11, 35: 203, 37: 6, 4: 4, 42: 3, 44: 2, 46: 325, 47: 13, 5: 25, 55: 3, 57: 7, 59: 273, 61: 77, 63: 23, 64: 215, 65: 1, 69: 191, 72: 389, 78: 398, 80: 16, 9: 7 |
| 0.020 | 1: 52, 10: 16, 11: 28, 13: 62, 14: 28, 15: 87, 17: 33, 18: 420, 2: 59, 20: 4, 23: 12, 26: 1, 27: 35, 31: 6, 32: 14, 35: 130, 37: 3, 4: 2, 42: 3, 46: 326, 47: 4, 5: 22, 55: 1, 57: 15, 59: 275, 61: 96, 63: 25, 64: 225, 65: 1, 66: 1, 68: 1, 69: 189, 7: 1, 70: 2, 71: 79, 72: 398, 78: 399, 79: 61, 80: 26, 9: 13 |
| 0.050 | 1: 23, 10: 20, 11: 22, 13: 52, 14: 29, 15: 89, 17: 31, 18: 449, 2: 45, 20: 8, 23: 6, 26: 1, 27: 37, 31: 7, 32: 17, 35: 123, 37: 3, 4: 4, 42: 3, 44: 1, 46: 333, 47: 4, 5: 18, 57: 15, 59: 275, 61: 102, 63: 26, 64: 231, 65: 1, 66: 1, 68: 1, 69: 175, 7: 1, 70: 2, 71: 79, 72: 416, 78: 399, 79: 56, 80: 36, 9: 14 |
| 0.100 | 1: 20, 10: 20, 11: 18, 13: 17, 14: 31, 15: 89, 17: 31, 18: 257, 2: 40, 20: 10, 23: 5, 26: 1, 27: 40, 31: 6, 32: 23, 35: 33, 37: 2, 4: 1, 42: 3, 44: 1, 46: 332, 47: 3, 5: 12, 57: 15, 59: 275, 61: 106, 63: 26, 64: 233, 65: 1, 66: 1, 68: 1, 69: 211, 7: 1, 70: 2, 71: 79, 72: 613, 78: 491, 79: 52, 8: 1, 80: 40, 9: 12 |

## Supplied-cell counts

Distinct elements per supplied cell: `{1: 11, 2: 2007, 3: 1019, 4: 118}`
Sites per supplied cell: `{2: 44, 3: 1027, 4: 694, 5: 173, 6: 487, 7: 134, 8: 301, 9: 99, 10: 88, 11: 20, 12: 88}`
Element presence counts are in the JSON report. These answer-derived values are training labels, not inference inputs.

## Coordinate perturbation probe

A deterministic 30-record subset was perturbed independently by ±0.0005 in fractional coordinates, with fixed lattice and 100 trials per structure. 
Mean exact-label retention: 0.323. This measures sensitivity to added jitter, not correctness against unrounded ground truth.

Detailed per-record tolerance transitions and layer-group counts are in `dataset_symmetry_audit.json`.

## Reproduction

Run `.venv/bin/python scripts/audit_training_symmetry.py`. The script pins the dataset revision and selects only `id` and `answer`.
