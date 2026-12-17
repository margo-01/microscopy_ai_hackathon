# One-example reconstruction walkthrough

This walkthrough uses the previously authorized fourth test example, a 256×256 image. The figure follows the data through image-only prediction, training-library retrieval, an AtomVision forward render, peak detection, geometric registration and relative column-signal comparison.

**Peak-panel status:** the saved `walkthrough.png` and the counts in its example narrative were generated with the earlier 0.35 threshold and border exclusion. The separate [`peak_threshold_check.png`](peak_threshold_check.png) shows the updated sweep: reconstruction now starts at 0.15 and includes edge maxima in overlays. The full walkthrough could not be refreshed because dataset access was unavailable in the last run.

## Example and results

The reference answer describes **NiHS₂**, with Ni₂H₂S₄ in the supplied cell (two Ni, two H and four S sites). This full composition and the reference space group were read only to describe/evaluate the example after inference. As in the earlier authorized demonstration, the distinct symbols H, Ni and S were also supplied as the allowed-element pool for retrieval; no test IDs, question text or messages were loaded.

The image-only models returned these top-five space-group scores: 59 (0.333), 11 (0.150), 25 (0.121), 2 (0.070) and 115 (0.052). The scores are uncalibrated ranking values. The true label, SG 1, was absent from the top five. The separate element-count model ranked 3 species first (0.934), then 2 (0.065); the reference contains 3 species.

The leading retrieved structure was **NiS₃**, SG 11, from the internal training library. It uses only Ni and S, which is allowed by the supplied pool, but omits H. The model-preferred count is now the primary retrieval tier: search the top-five SGs for three-species candidates first, then search all model-ranked SGs for that same count. Only if that tier has no library candidates does retrieval fall back to the next predicted count with available structures. In this example the internal training library has no three-species H/Ni/S candidates, even across the model's full SG list, so NiS₃ is explicitly a **two-species library fallback**, not a candidate treated as equally plausible to the model-preferred count. The classifier's count score is still uncalibrated, so this is a ranking policy rather than a claim of certainty.

### Peak-threshold check

The earlier walkthrough used threshold fraction 0.35 and border exclusion, showing only 23 maxima and retaining 13 complete interior columns. This obscured dimmer peaks and omitted edge peaks from the overlay. The diagnostic sweep now includes border maxima in the visualization and uses the same edge rule as reconstruction. Since the cutoff is `median + fraction × (99th percentile − median)`, decreasing the fraction admits dimmer peaks:

| Threshold fraction | Detected maxima | Complete interior columns for PICS |
|---:|---:|---:|
| 0.35 | 31 | 16 |
| 0.25 | 33 | 18 |
| 0.20 | 41 | 21 |
| 0.15 | 48 | 23 |
| 0.10 | 49 | 24 |

This is why reconstruction now starts at 0.15. At 0.10 the sweep finds only one additional maximum; these counts alone cannot establish whether it is a real weak column or noise. Peaks whose Voronoi regions touch the crop boundary remain excluded from integrated PICS because their signal is truncated. The sweep is one example, not a universal threshold calibration.

AtomVision rendered that candidate with `power_factor=1.7`, `output_size=256×256` and `px_scale=0.05 Å/pixel` (12.75 Å from first to last pixel center). Its idealized simulation has 48 detected peaks, of which 24 complete interior columns were used for intensity analysis. The test image has 23 detected peaks, of which 13 complete interior columns were retained. “Detected peaks” are bright image maxima; they are not individually proven atoms. The candidate's projected columns are model positions, not observations.

Geometry-only alignment matched 13 column pairs, with F1=0.703 and recall=1.0. The overlay in the figure shows that some simulated columns remain unmatched, so the geometry is imperfect even though every retained image column had a nearby candidate position under the matcher.

For the matched pairs, each column integral was background-corrected and divided by its image's median interior-column integral. The median absolute log-ratio error was 0.183 (about a 20% typical multiplicative discrepancy), and Spearman rank correlation was 0.697. By candidate-assigned species, the median relative Ni signal was 1.03 in the image versus 1.24 in the simulation; the S medians were 0.80 versus 0.76. These are relative grayscale proxies, not calibrated Nellist PICS cross sections. The candidate is still wrong, so this score is a diagnostic, not successful identification.

## Figure and data files

- [`walkthrough.png`](walkthrough.png): the full six-stage visual walkthrough.
- [`peak_threshold_check.png`](peak_threshold_check.png): the threshold sweep with all detected maxima and complete PICS columns.
- [`peak_threshold_check.json`](peak_threshold_check.json): counts and encoded-gray cutoff for each threshold.
- [`test_image.png`](test_image.png): input STEM image by itself.
- [`atomvision_simulation.png`](atomvision_simulation.png): raw fixed-scale forward render.
- [`matched_pics_values.csv`](matched_pics_values.csv): the 13 matched target/simulation relative column values and candidate-projected species labels.
- [`walkthrough.json`](walkthrough.json): model scores, composition summary, candidate, geometry and PICS metrics. The raw answer and image pixels are not stored here.

The JSON also records the preferred count, how many candidates were available at that count, whether the alternate-count fallback was used, and its reason.

## How to read the panels

1. **Test image:** the noisy input image supplied to the classifiers.
2. **Peak finding:** red circles mark all detected local maxima. Cyan dots mark complete interior columns retained for integrated-signal comparison; boundary-truncated regions are excluded.
3. **Forward simulation:** the candidate's idealized AtomVision image, using the known image scale. It does not reproduce all noise and image augmentations.
4. **Geometry-only alignment:** cyan circles are input columns; red crosses are candidate projected columns after an in-plane rotation/translation fit based only on positions. Yellow crosses mark the matched subset. The renderer pixels and input pixels are not forced into a pixel-perfect overlay.
5. **Relative PICS-inspired comparison:** each point is one matched column. The x-axis is the simulated column integral divided by the simulation median; y is the test-image integral divided by the input median. The dashed diagonal is equal signal. Blue and orange distinguish the candidate's projected Ni and S columns.
6. **Summary:** lists the model suggestions, reference composition for context, leading retrieved structure, peak counts and relative signal metrics.

The source scripts are `scripts/create_reconstruction_walkthrough.py` and `scripts/diagnose_peak_thresholds.py`. The threshold diagnostic streams only the same previously used example's image field. The full walkthrough refresh reuses the already saved, previously authorized element pool and reference summary, then streams only the image; rerunning either script requires dataset access. No classifier training or external structural library is involved.
