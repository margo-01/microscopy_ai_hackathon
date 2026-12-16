# Project decisions

## Structural reference library

- Store prototype structures in a local SQLite database. Keep original lattice, cell setting and source orientation as canonical; store a non-idealized spglib primitive-cell view and site mappings as an additional representation. Do not assume a 3D primitive-cell reduction preserves the physical layer-normal axis.
- Use the classifier label procedure for every library record: 3D space group and layer group from `determine_symmetry`, `symprec=0.01 Å`, default angle tolerance, and nonperiodic axis 2. Store a six-value tolerance sweep as a stability diagnostic, not as validation of physical truth.
- Deduplicate only records from the internal training partition using the split project's exact rounded fingerprint and species-aware `StructureMatcher` tolerances (`ltol=0.02`, `stol=0.10`, angle `1°`, primitive cells, no scaling/supercells). Keep all source IDs in a linked table. Never use validation structures to fit or deduplicate the library.
- Keep classifier space groups as soft retrieval hints. Report both chemically exact and species-agnostic framework candidate recall; they answer different questions. Candidate count is not candidate quality.
- Keep JARVIS and 2DMatPedia local JSON adapters separate from ingestion. External data require organizer permission, explicit per-record provenance/licence review, and an overlap audit before they enter a searchable library.

## Space-group shortlist interface

- Treat the space-group classifier as a ranker for candidate search. Start with a fixed top-5 shortlist: the true group was present in 90.1% of four-fold material-grouped out-of-fold training predictions, while top-3 coverage was 82.6%. Keep the full ranked list/scores for later tuning and do not interpret scores as calibrated probabilities.
- This is a model-only coverage measurement. It does not establish candidate-structure recall or prove that 5 groups are sufficient for retrieval; measure those once a permitted training-only candidate library is defined. Keep rare classes and provisional spglib labels visible.

## Development environment

- Use Python 3.11 in a project-local Conda environment at `.venv/` to match the repository instructions and isolate dependencies.
- Define the package with `pyproject.toml`, using the `src/` layout and pytest tests under `tests/`.
- Keep M0 dependencies CPU-compatible. Do not add XGBoost, GPU frameworks, model checkpoints, or download the dataset as part of environment setup.
- Ignore virtual environments, generated reports, caches, artifacts, and Python test/lint outputs in version control.

## Dataset simulation assumptions

- Use MicroscopyGPT's published forward-model description only as a hypothesis for the dataset: projected `Z^1.7` weighting, normalized Gaussian PSF reported as 0.5 Å wide, at least 25 Å field of view, (001) projection, and additional noise/blur/intensity variation. Verify implementation details against the dataset and renderer before using these values in code.
- Treat downloaded grayscale pixel values as encoded image levels, not calibrated intensities. Preserve raw levels until normalization/clipping behavior is characterized.
- Do not use answer-side formula, question text, or material IDs as image-only inference features. Structural parsing uses the answer only to produce training labels.
- Track species count and element identity as separate supervised targets. Element labels may be represented by atomic number or symbol and trained as multi-label presence hypotheses; image-derived element confidence must remain soft because intensity scale and overlap can confound Z-based interpretation.
- Do not treat a spglib space-group number at one tolerance as ground truth until its tolerance sensitivity, coordinate precision, cell setting, and failures have been audited. Report 3D space groups separately from layer groups and projected plane symmetry.

## Training/validation split

- Pin the dataset revision and build the development split from the official training metadata only; select `id` and `answer`, never image bytes or official test records.
- Use seed 42 and a 20% validation target. Keep records together when they share the material-ID base key, a rounded exact structure fingerprint, or a match under pymatgen `StructureMatcher` (`ltol=0.02`, `stol=0.10`, `angle_tol=1°`, primitive-cell matching, no scaling or supercells). The matcher pairs are conservative leakage groups and should be reviewed because structural similarity does not prove duplicate images or identical polymorphs.
- Use the `symprec=0.01 Å` space-group label only as a split-stratification variable, not as an inference input or definitive physical truth. The selected fold is deterministic and closest to 20%; rare labels and element coverage are not guaranteed.
- The revision-pinned manifest and report are `reports/splits/train_validation_seed42.json` and `reports/train_validation_split.md`.

## M0 label handling

- Keep 3D space-group and 2D layer-group labels separate. The full training audit found the third supplied lattice axis to be longest for all 3155 records, supporting (but not proving) the axis-2 nonperiodic convention for this slab dataset.
- Treat both symmetry labels as provisional: 1197/3155 records are stable across six tested tolerances; 1958 vary. At 0.01→0.02 Å, 364 labels change in each label family. Do not hard-filter candidates with a single label until reference-label validity is checked.
- The audit emitted spglib exact-position diagnostics without null returned labels. Because the affected records were not mapped, retain this as an unresolved issue rather than silently interpreting it as either harmless or fatal.

## M0.5 external software and simulator

- Pin AtomVision upstream source to `83d2f89bcfc6a9a53476318a4659d952ea272f76`; the inspected renderer file matches both the AtomGPTLab fork and the `atomvision==2023.5.6` package by SHA256. Use the small renderer only for the documented training-only reproduction until simulator agreement is demonstrated.
- Initial three-image diagnostics used a scale grid that excluded lower values and wrapped rotated/transformed pixels across image boundaries. Do not use those figures as comparison results.
- AutoMat's retrieval concept is separable from its agent, but its supplied template collection and metadata filters are not approved image-only inference inputs. Its inspected STEM2CIF heuristic has hard-coded calibration/species and arbitrary out-of-plane coordinates; do not reuse its generated 3D structure as recovered truth.
- No external weights or candidate structure databases were downloaded. MatterSim/ALIGNN remain deferred; commit and weight provenance checks remain open.

## Expanded external structural references

- Following organizer guidance and user authorization, import pinned JARVIS-DFT-2D Figshare v8 and 2DMatPedia Figshare v3 structure records into the searchable SQLite library. Keep each external source cell as a separate record so its cell constants and angles remain directly inspectable.
- Search uses the same computed space-group procedure as the classifier (spglib `symprec=0.01 Å`, default angle tolerance, axis 2 aperiodic for layer-group metadata). Preserve source-reported space-group labels separately; do not silently substitute them for computed labels.
- Audit exact source-cell fingerprints and StructureMatcher overlaps against internal train and validation only. No official test structures may be accessed for the external-overlap audit. This check found zero matches to train/validation, but cannot establish test independence. A later, explicitly authorized three-image demonstration is described in `reports/reconstruction_pipeline_test/README.md`; its test answers were excluded from inference except for the user-permitted element-symbol pool.
- Observed computed/source-reported SG mismatch rates (17/1,103 JARVIS; 943/6,351 2DMatPedia) are material limitations. Computed labels currently drive search for consistency with the model; inspect mismatches and cell conventions before interpreting them as scientific truth.
- A wider diagnostic sweep found source labels return for 778/943 2DMatPedia mismatches by 0.10 Å and 15/17 JARVIS mismatches by 0.05 Å. Some representatives need 0.30 Å. Keep the trained 0.01 Å labeling unchanged: a broader cutoff may hide real distortions and is not an independent ground-truth check. Details: `reports/structural_library/symmetry_mismatch_review/`.
- Source records' license metadata on the downloaded Figshare releases are empty. Keep citations, checksums and this license uncertainty in the provenance report; do not redistribute the downloaded snapshots without confirming applicable source terms.

## User-supplied suspected elements

- Interpret entered element symbols as an allowed pool. Keep a candidate if its species are a subset of that pool; the candidate need not contain every selected element and no species-count equality is imposed.
- Apply this as an optional filter after space-group retrieval. Preserve classifier rank, source provenance and lattice metrics. Do not retrain or modify image-derived predictions from this human-supplied prior.
- If the filter yields zero records, report zero and preserve the input choice; do not silently broaden the pool. Record the input pool and before/after counts in a sidecar JSON report.

## Candidate ranking by image periodicity

- Connect the existing frozen space-group and element-count classifiers. Space-group rank remains primary; element-count rank is a secondary soft preference and never removes alternate counts.
- Compare windowed-FFT reciprocal peak-pair shape (length ratio and acute angle) to each candidate's projected in-plane reciprocal-cell shape. Preserve source lattice constants and angles for inspection; the score is exploratory and not a probability.
- Do not impose an absolute lattice-spacing cutoff until pixel-to-angstrom calibration is independently validated. A per-candidate scale implied by a Fourier peak pair is diagnostic only because harmonics and basis extinctions make peak assignments ambiguous.
- Reduce FFT clutter by radial-median whitening, 7-bin local-max suppression, 5-bin non-maximum spacing, a 0.1% raw-power floor, and a 12-direction cap. This addresses adjacent detections and weak noise peaks; validation on cached real images remains necessary before relying on the result.
- Evaluate at equal candidate budgets against space-group-only and space-group-plus-count ordering on validation. Do not touch the official test set.
- For the approved first comparison, use relative PICS-inspired column sums, not absolute cross sections. Integrate target signal within periodic Voronoi regions centered on projected candidate columns; compare against summed `Z^1.7` model weights with one gain and area-scaled background. This follows PICS's whole-column integration idea but does not reproduce calibrated Nellist PICS because image counts, detector calibration and physical pixel scale are unavailable.
- After expanding the scale search and masking non-wrapping overlap, the correct structure ranked first for all three examples in a three-candidate pool (pixel NRMSE 0.223, 0.824 and 0.260). Relative PICS-inspired ranks were 1/3, 2/3 and 2/3. These are still optimistic, target-fitted diagnostics and do not validate the renderer.
- Best scales of 0.050–0.055 Å/pixel imply 12.75–14.03 Å fields of view, below the paper's stated ≥25 Å. Treat image alignment as improved but physical calibration unresolved. Keep AtomVision out of the pipeline until the dataset generator settings and structure-cell convention explain this discrepancy.
- For a ten-image PICS diagnostic, detect and integrate image peaks without rendering pixels, then compare relative column signals against projected `sum(Z^1.7)` weights. Keep distribution-only ranking separate from geometry-conditioned species assignment. The distribution-only paired-structure top-1 result was 2/10.
- Permit a candidate's point geometry to translate among origins with the same geometric match score, since a projected lattice can be chemically misregistered at an equivalent origin. Record geometry-only and intensity-selected scores separately. The intensity-selected score reuses the measured signal to choose the origin, so it is an optimistic candidate-scoring diagnostic and cannot be reported as independent validation.
- Keep this work as a bounded CPU training-split experiment, not a core reconstruction-pipeline integration. The selected-origin median per-image correlation was 0.98 versus 0.46 for geometry-only assignments, but the sample is small, origin search may overfit, and the 0.050 Å/pixel fitted scale leaves simulator calibration unresolved. Detailed methods and figures are in `reports/pics_species_comparison/`.
- For a separate matched-peak diagnostic, compare two orthogonal 1D profiles around isolated interior columns. Normalize each background-corrected profile by its line integral for shape/width comparison, and separately compare within-image ratios of profile area and peak height. Exclude profiles whose centers are within 16 pixels of another column or within 6 pixels of an image boundary. Do not call 1D profile integrals absolute PICS.
- In the same ten training examples, 164 usable directional profiles had median shape correlation 0.972 and median RMS widths 2.38 pixels (target) versus 2.31 pixels (AtomVision). Pairwise line-area and peak-height ratio Spearman correlations were 0.41 and 0.33 overall; for the 160 pairs between columns with different element sets, they were 0.66 and 0.57. These ratios share column measurements and are not independent samples; treat them as an exploratory diagnostic, not a species classifier. Results and figures are in `reports/pics_line_profiles/`.
- For the first approved classifier baseline, use fixed image-only feature groups (raw intensity, radial FFT spectrum, column geometry, relative PICS-inspired integrated weights, and their combination), a prior dummy, and CPU Random Forests. Use the pinned seed-42 grouped split; derive element-count and `symprec=0.01 Å` space-group labels from training answers, but never pass IDs or answers as features. Save models only under ignored `artifacts/` and report validation metrics in `reports/model_baselines/`. This is an initial comparison, not a decision to use predictions as hard retrieval filters.
- The initial combined Random Forest exceeded the prior baseline on validation top-1 and macro F1 for both targets. Keep the 3D space-group target provisional, report class imbalance and absent-validation classes, and do not infer atomic identities from element count. The experiment is CPU-only and accessed only the pinned official train partition; next evaluate layer groups and generalization under composition/prototype holdouts before expanding the classifier.
- Use four global even Fourier angular moments (orders 2, 4, 6, 8) as an image-only descriptor in the next baseline: grouped CV improved space-group top-1/top-3 from 0.525/0.756 to 0.592/0.823. Add the normalized detected-peak pair-distance histogram as a separate feature group; it gave a smaller but consistent gain across material and reduced-composition grouping. Keep the 64-, 68- and 80-feature comparisons in separate reports, and retain the 80-feature model only as an experimental baseline pending candidate-retrieval evaluation.
- Current experimental selections from pooled material-grouped out-of-fold macro F1: space-group Random Forest with angular and pair-distance features; element-count Histogram Gradient Boosting with angular features. Reduced-composition-grouped folds are a transfer stress test, not an input feature or tuning target. Do not use predictions as hard filters until candidate recall is measured.
- Define macro F1 over labels represented in the evaluated partition. The original report included zero-support validation labels, which depressed its space-group macro F1 from 0.269 to 0.237. The stored report and plot have been corrected from per-class scores; predictions and other metrics did not change.


## PICS-centered reconstruction prototype

- Keep the frozen SG and element-count models as soft ranks, retrieve internal-training prototypes only, and use the user-supplied possible-element pool as set inclusion. Render a bounded shortlist with AtomVision.
- Do not use pixel-by-pixel residuals for this first end-to-end forward rank. Detect and integrate columns in input and render independently, fit geometric correspondence without intensity values, normalize each image's column integrals by its own full-population median, then rank by matched relative PICS only above a fixed geometry/count threshold. If correspondence is poor, compare full distributions; if column populations are sparse, report geometry fallback.
- These scores are relative PICS-inspired encoded-image quantities, not absolute scattering cross sections. The three-image user-authorized test diagnostic had zero reliable matched-PICS rankings and poor geometry registration, so no claim of successful forward identification is made. See `reports/reconstruction_pipeline_test/`.
