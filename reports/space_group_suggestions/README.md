# Ranked space-group suggestions

Dataset revision: 0db756fb10712364f3f870e17dea2ae18442ee37; official test accessed: no.
Model: 80-feature Random Forest; ranking 33 labels; each image's top 10 suggestions and scores are in ranked_suggestions.csv.
Primary evaluation: four-fold material-grouped out-of-fold predictions from the official training partition. The fixed validation fold is shown separately and has already informed feature comparisons.

| Suggested groups | OOF coverage | Candidate-list size | Share of label vocabulary | Previously used validation coverage |
|---:|---:|---:|---:|---:|
| 1 | 0.598 | 1 | 3.0% | 0.590 |
| 3 | 0.826 | 3 | 9.1% | 0.827 |
| 5 | 0.901 | 5 | 15.2% | 0.908 |
| 10 | 0.958 | 10 | 30.3% | 0.968 |

Material-grouped OOF mean reciprocal rank: 0.724.
Median rank of the true group when found: 1.0.
The true label was absent from a fold model for 105 OOF images (4.2%); these count as misses in all top-k coverage values.

The scores in the CSV are the forest's uncalibrated ranking scores. They are useful for ordering a candidate list, not probabilities that the true 3D space group is correct. Labels are provisional at the stated spglib tolerance and image-only projection limits remain.
Use a fixed top-k shortlist for now; score-thresholded lists would rely on probability calibration that we have not established. The CSV includes a row per training image with out-of-fold rankings, and a row per existing validation image with the selected fitted model's rankings.
The OOF evaluation keeps material groups intact. Reduced-composition grouped stress testing was reported separately in the model comparison; it is not used as an inference feature.

Figures: `top_3_coverage.png` and `top_5_coverage.png` show the two shortlist sizes separately; `top_k_coverage.png` shows the full curve. Recreate the focused figures without downloading data using `.venv/bin/python scripts/plot_space_group_suggestions.py`. Recreate the full ranking and all figures using `.venv/bin/python scripts/evaluate_space_group_suggestions.py`.
