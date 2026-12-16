# Training image encoding audit

Dataset revision: `0db756fb10712364f3f870e17dea2ae18442ee37`
Training images audited: 200 / 200; seed 42

Only `id` and `image` were selected from the official training split. The sample was stream-shuffled with a bounded buffer; image bytes were decoded in memory and were not saved. The buffer makes this reproducible and bounded, but the sample is not a uniform random sample over the entire split and may retain stream-order bias. The official test split was not accessed.

## Encoding consistency

Modes: `{'L': 200}`
Shapes: `{'[256, 256]': 200}`
Dtypes: `{'uint8': 200}`
Images containing their dtype maximum: `0`

Per-image aggregate distributions (across image-level summary statistics):

| Statistic | Minimum | 5th percentile | Median | 95th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| min | 0 | 0 | 0 | 2 | 8 |
| max | 240 | 242 | 246 | 249 | 251 |
| mean | 21.67 | 31.22 | 49.5 | 76.28 | 96.37 |
| std | 26.16 | 33.79 | 44.31 | 51.82 | 53.91 |
| fraction_zero | 0 | 0 | 3.052e-05 | 0.0001678 | 0.0003357 |
| fraction_dtype_max | 0 | 0 | 0 | 0 | 0 |

These describe encoded pixel values, not calibrated electron counts. Image-level mean/range variation can reflect specimen composition, rendering gain, normalization, clipping, or background; this audit alone cannot distinguish them. A zero or dtype-maximum pixel is not by itself proof of clipping.

Decode/shape failures: `[]`

Full per-image metrics and IDs are in `image_encoding_audit.json`.
