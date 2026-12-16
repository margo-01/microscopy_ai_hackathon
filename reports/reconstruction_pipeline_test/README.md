# PICS-centered reconstruction prototype check

## What this run evaluates

The CPU prototype combines the frozen image-only space-group and element-count classifiers, an internal-training-only structure search, and AtomVision forward renders. The test images were the first three rows of dataset revision `0db756fb10712364f3f870e17dea2ae18442ee37`'s test stream. As explicitly authorized for this demonstration, only the distinct element symbols in each answer were exposed to the prototype as a possible-element pool. Test IDs, questions and messages were not loaded. The complete answer structures were parsed only after ranking to calculate evaluation outcomes. No external reference structures were included.

This is a small pipeline smoke evaluation, not an estimate of general accuracy. The classifiers were frozen and not retrained. Runtime is CPU wall time per inference call.

## How the forward score works

1. Column centers and integrated, background-subtracted signals are detected independently in the input and AtomVision images.
2. A rotation/reflection/translation is fit between the two sets of column centers using geometry only. The intensity values do not influence alignment.
3. For each image, each column's signal is divided by that image's median signal over all detected interior columns. This removes one global brightness multiplier while preserving relative differences among columns.
4. If there are at least five matched columns and geometry F1 is at least 0.5, the candidate uses the median absolute log ratio of matched relative signals. Otherwise, if each image has at least five detected columns, the full distributions of relative column signals are compared by a log-relative Wasserstein distance. If neither condition is met, ranking falls back to geometry alone.

These are PICS-inspired relative column-integral comparisons, not absolute Nellist PICS cross sections: the encoded images lack calibrated detector/current values and physical pixel area. Distribution comparison is deliberately species-agnostic; it can compare whether signal populations are similar but cannot identify which peak belongs to which element. The species summaries are candidate-projected signatures for geometry-matched columns only.

## Results

| Measure | Result |
| --- | ---: |
| Examples | 3 |
| Mean CPU inference time | 5.02 s/image |
| Space-group top-1 accuracy | 1/3 |
| Space-group top-5 recall | 2/3 |
| Element-count top-1 accuracy | 1/3 |
| Examples with reliable matched-PICS ranking | 0/3 |
| Examples whose leading render used distribution-PICS | 2/3 |
| Exact prototype present in full internal library | 0/3 |
| Species-agnostic framework present in full internal library | 3/3 |
| Framework with only the supplied possible species present | 0/3 |
| Framework candidate in retrieved list | 0/3 |
| Framework candidate in 8-render shortlist | 0/3 |

The allowed element sets were correct for these examples, by the user's instruction. Even with that favorable information, the internal training library had no species-compatible framework match for any example. The first two examples had their true space group in the top five; the third did not.

For the leading render in examples 1–3, the geometry F1 scores were approximately 0.12, 0.22 and 0.09. There were 10, 4 and 16 detected input columns compared with 39, 23 and 161 simulated columns. The leading render therefore used distribution-PICS in examples 1 and 3, and geometry-only fallback in example 2. None passed the matched-PICS reliability threshold. The broad differences in detected column counts and weak registrations mean these PICS scores are exploratory ordering signals, not evidence that the leading candidate is correct.

## Files

- `results.json`: full per-example predictions, coverage checks, diagnostics and caveats.
- `ranked_candidates.csv`: forward shortlist and per-candidate score summaries.
- `pics_comparison.png`: input-vs-simulation relative PICS distributions (top row) and matched-column comparisons where available (bottom row).

## Reproduce

From the repository root, with the project environment active and access to the pinned Hugging Face dataset revision:

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_reconstruction_pipeline.py
```

The script streams only `image` and `answer`, selects three rows, and performs the explicitly authorized test demonstration. It overwrites the three report files above. It does not download or add external structures or alter model artifacts.

## Limitations and next work

- Three examples are too few to estimate performance or compare scoring methods statistically.
- AtomVision's effective field of view is searched over a pixel-scale grid and is not physically calibrated. Previous renderer checks also showed unresolved scale discrepancies.
- Voronoi-cell integrals are sensitive to peak detection, background, overlap, clipping and crop. Encoded grayscale levels are not calibrated HAADF intensity.
- The simulated/input column-count mismatch and low geometry F1 suggest registration or rendering problems; distribution-only PICS removes one-to-one correspondence but cannot repair an unsuitable candidate or simulator.
- The current eight-render budget and strict top-five space-group retrieval can exclude the correct structure before forward comparison.
- Structural retrieval found framework analogues only when ignoring species; the allowed pool excluded all analogues. A larger, leakage-audited library and carefully justified isostructural substitution handling are needed.
- No pixel residual contributes to this prototype's forward ranking. Pixel-space comparison can be revisited only after scale, crop and simulator settings are validated.
