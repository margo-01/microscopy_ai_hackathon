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
- Audit exact source-cell fingerprints and StructureMatcher overlaps against internal train and validation only. No official test structures may be accessed for the external-overlap audit. This check found zero matches to train/validation, but cannot establish test independence. A later, explicitly authorized test demonstration is described in `reports/reconstruction_walkthrough/README.md`; answer-derived element symbols were supplied as the permitted retrieval pool, while other structure truth was used only for description/evaluation.
- Observed computed/source-reported SG mismatch rates (17/1,103 JARVIS; 943/6,351 2DMatPedia) are material limitations. Computed labels currently drive search for consistency with the model; inspect mismatches and cell conventions before interpreting them as scientific truth.
- A wider diagnostic sweep found source labels return for 778/943 2DMatPedia mismatches by 0.10 Å and 15/17 JARVIS mismatches by 0.05 Å. Some representatives need 0.30 Å. Keep the trained 0.01 Å labeling unchanged: a broader cutoff may hide real distortions and is not an independent ground-truth check. Details: `reports/structural_library/symmetry_mismatch_review/`.
- Source records' license metadata on the downloaded Figshare releases are empty. Keep citations, checksums and this license uncertainty in the provenance report; do not redistribute the downloaded snapshots without confirming applicable source terms.

## User-supplied suspected elements

- Interpret entered element symbols as an allowed pool. Keep a candidate if its species are a subset of that pool; the candidate need not contain every selected element and no species-count equality is imposed.
- Apply this as an optional filter after space-group retrieval. Preserve classifier rank, source provenance and lattice metrics. Do not retrain or modify image-derived predictions from this human-supplied prior.
- If the filter yields zero records, report zero and preserve the input choice; do not silently broaden the pool. Record the input pool and before/after counts in a sidecar JSON report.

## Candidate ranking by image periodicity

- Original benchmark ordering (superseded for forward reconstruction by the 2026-12-17 count-tier decision below): space-group rank first and element-count rank secondary. This remains the ordering used in the separate historical lattice-ranking comparison.
- Compare windowed-FFT reciprocal peak-pair shape (length ratio and acute angle) to each candidate's projected in-plane reciprocal-cell shape. Preserve source lattice constants and angles for inspection; the score is exploratory and not a probability.
- Do not impose an absolute lattice-spacing cutoff until pixel-to-angstrom calibration is independently validated. A per-candidate scale implied by a Fourier peak pair is diagnostic only because harmonics and basis extinctions make peak assignments ambiguous.
- Reduce FFT clutter by radial-median whitening, 7-bin local-max suppression, 5-bin non-maximum spacing, a 0.1% raw-power floor, and a 12-direction cap. This addresses adjacent detections and weak noise peaks; validation on cached real images remains necessary before relying on the result.
- Evaluate at equal candidate budgets against space-group-only and space-group-plus-count ordering on validation. Do not touch the official test set.
- For the approved first comparison, use relative PICS-inspired column sums, not absolute cross sections. Integrate target signal within periodic Voronoi regions centered on projected candidate columns; compare against summed `Z^1.7` model weights with one gain and area-scaled background. This follows PICS's whole-column integration idea but does not reproduce calibrated Nellist PICS because image counts, detector calibration and physical pixel scale are unavailable.

### 2026-12-17 — Make the predicted species count the primary retrieval tier

- Supersede the earlier SG-first/count-secondary ordering in the forward-reconstruction path. Search candidates matching the model's top-ranked distinct-element count within the top-five SG suggestions first.
- If that preferred-count tier is empty, expand across all SG classes ranked by the classifier while retaining the preferred count. Only if that still yields no compatible internal-training prototypes, fall back to the next model-ranked species count with available structures.
- Record preferred count, tier sizes, fallback count and reason in the prediction output. Do not call the model score calibrated confidence; this ordered policy is a retrieval preference, not proof of composition.
- In the NiHS₂ walkthrough example, the preferred count is three but the internal training library has no H/Ni/S ternary prototypes; the displayed NiS₃ candidate is therefore explicitly an alternate-count fallback. See `reports/reconstruction_walkthrough/`.
- After expanding the scale search and masking non-wrapping overlap, the correct structure ranked first for all three examples in a three-candidate pool (pixel NRMSE 0.223, 0.824 and 0.260). Relative PICS-inspired ranks were 1/3, 2/3 and 2/3. These are still optimistic, target-fitted diagnostics and do not validate the renderer.
- Best scales of 0.050–0.055 Å/pixel imply 12.75–14.03 Å fields of view, below the paper's stated ≥25 Å. Treat image alignment as improved but physical calibration unresolved. Keep AtomVision out of the pipeline until the dataset generator settings and structure-cell convention explain this discrepancy.

### 2026-12-16 — Use the supplied generator pixel scale for AtomVision

- The project user supplied the test-image generator settings: `power_factor=1.7`, `output_size=[256,256]`, `px_scale=0.05 Å/pixel`, and `cell_size=50 Å`.
- Fix the reconstruction renderer to 0.05 Å/pixel and pass `power_factor=1.7` explicitly. For AtomVision's `px_scale × (N−1)` convention, the square rendered span is 12.75 Å. Do not force the paper's ≥25 Å statement when reproducing these images; the supplied settings are the applicable source.
- Treat `cell_size=50 Å` as upstream structure cropping, not a pixel-space image window. On one training structure, direct-cell and JARVIS-cropped renders agreed at correlation 0.999 after pose registration; this supports retaining direct-cell rendering for efficiency, while leaving orientation and boundary details to verify.
- Remaining differences are attributed only as hypotheses to crop/orientation details and dataset augmentations (noise, blur, intensity scaling, clipping) until tested. See `reports/atomvision_reproduction/scale_geometry_diagnostic.md`.
- For a ten-image PICS diagnostic, detect and integrate image peaks without rendering pixels, then compare relative column signals against projected `sum(Z^1.7)` weights. Keep distribution-only ranking separate from geometry-conditioned species assignment. The distribution-only paired-structure top-1 result was 2/10.
- Permit a candidate's point geometry to translate among origins with the same geometric match score, since a projected lattice can be chemically misregistered at an equivalent origin. Record geometry-only and intensity-selected scores separately. The intensity-selected score reuses the measured signal to choose the origin, so it is an optimistic candidate-scoring diagnostic and cannot be reported as independent validation.
- Keep this work as a bounded CPU training-split experiment, not a core reconstruction-pipeline integration. The selected-origin median per-image correlation was 0.98 versus 0.46 for geometry-only assignments, but the sample is small and origin search may overfit. The scale used was 0.050 Å/pixel, later confirmed by the user as the generator setting; that confirmation does not resolve other simulator differences.
- For a separate matched-peak diagnostic, compare two orthogonal 1D profiles around isolated interior columns. Normalize each background-corrected profile by its line integral for shape/width comparison, and separately compare within-image ratios of profile area and peak height. Exclude profiles whose centers are within 16 pixels of another column or within 6 pixels of an image boundary. Do not call 1D profile integrals absolute PICS.
- In the same ten training examples, 164 usable directional profiles had median shape correlation 0.972 and median RMS widths 2.38 pixels (target) versus 2.31 pixels (AtomVision). Pairwise line-area and peak-height ratio Spearman correlations were 0.41 and 0.33 overall; for the 160 pairs between columns with different element sets, they were 0.66 and 0.57. These ratios share column measurements and are not independent samples; treat them as an exploratory diagnostic, not a species classifier.
- For the first approved classifier baseline, use fixed image-only feature groups (raw intensity, radial FFT spectrum, column geometry, relative PICS-inspired integrated weights, and their combination), a prior dummy, and CPU Random Forests. Use the pinned seed-42 grouped split; derive element-count and `symprec=0.01 Å` space-group labels from training answers, but never pass IDs or answers as features. Save models only under ignored `artifacts/` and report validation metrics in `reports/model_baselines/`. This is an initial comparison, not a decision to use predictions as hard retrieval filters.
- The initial combined Random Forest exceeded the prior baseline on validation top-1 and macro F1 for both targets. Keep the 3D space-group target provisional, report class imbalance and absent-validation classes, and do not infer atomic identities from element count. The experiment is CPU-only and accessed only the pinned official train partition; next evaluate layer groups and generalization under composition/prototype holdouts before expanding the classifier.
- Use four global even Fourier angular moments (orders 2, 4, 6, 8) as an image-only descriptor in the next baseline: grouped CV improved space-group top-1/top-3 from 0.525/0.756 to 0.592/0.823. Add the normalized detected-peak pair-distance histogram as a separate feature group; it gave a smaller but consistent gain across material and reduced-composition grouping. Keep the 64-, 68- and 80-feature comparisons in separate reports, and retain the 80-feature model only as an experimental baseline pending candidate-retrieval evaluation.
- Current experimental selections from pooled material-grouped out-of-fold macro F1: space-group Random Forest with angular and pair-distance features; element-count Histogram Gradient Boosting with angular features. Reduced-composition-grouped folds are a transfer stress test, not an input feature or tuning target. Do not use predictions as hard filters until candidate recall is measured.
- Define macro F1 over labels represented in the evaluated partition. The original report included zero-support validation labels, which depressed its space-group macro F1 from 0.269 to 0.237. The stored report and plot have been corrected from per-class scores; predictions and other metrics did not change.


## PICS-centered reconstruction prototype

- Keep the frozen SG and element-count models as soft ranks, retrieve internal-training prototypes only, and use the user-supplied possible-element pool as set inclusion. Render a bounded shortlist with AtomVision.
- Do not use pixel-by-pixel residuals for this first end-to-end forward rank. Detect and integrate columns in input and render independently, fit geometric correspondence without intensity values, normalize each image's column integrals by its own full-population median, then rank by matched relative PICS only above a fixed geometry/count threshold. If correspondence is poor, compare full distributions; if column populations are sparse, report geometry fallback.
- These scores are relative PICS-inspired encoded-image quantities, not absolute scattering cross sections. The focused user-authorized walkthrough has a matched-PICS score, but its leading candidate is a decoy and its geometry is imperfect. No claim of successful forward identification is made. See `reports/reconstruction_walkthrough/`.

### 2026-12-17 — Search every library source during reconstruction

- At the user's direction, `reconstruct_image` now retrieves candidates from all library sources: development-training structures, JARVIS-DFT-2D v8 and 2DMatPedia v3 (9,970 prototypes in total), instead of training structures only. Pass `library_sources=(INTERNAL_TRAIN_SOURCE,)` to restrict it.
- Each ranked candidate now records its `source_name`. The evaluation script's library-coverage audit also uses all sources.
- Open caveats: overlap between external records and the official test set is not audited; external dataset licences remain unverified; the same material from different sources is kept as separate prototypes, which enlarges candidate tiers.

### 2026-12-17 — Fix candidate shortlisting, ranking and column grouping

- Shortlist: within the retrieved tier, candidates were effectively ordered by prototype ID, so the 8-render budget went to arbitrary structures. They are now ordered by a render-free pre-screen: the normalized L1 difference between pair-distance profiles (0–6 Å, per column) of the detected image columns and the candidate's projected columns tiled over the same 12.75 Å field at the known 0.05 Å/pixel. Columns below 0.15 of the brightest Z^1.7 weight are treated as undetectable. Space-group rank breaks ties. On 60 synthetic Gaussian-column images built from library structures (random rotation, offset and noise; no AtomVision), the true structure was first in its tier in 48% of images and within the first 8 in 83%, versus 8% and 35% for the old ID order (median tier size 42). This synthetic check has no simulator mismatch and is optimistic; validate on real images.
- Final ranking: candidates are sorted by score tier (matched PICS, PICS distribution, geometry-only, unscored) and within a tier by that tier's own measure. Previously, when no candidate had a matched-PICS score, Wasserstein distances and negative F1 values shared one sort slot, so geometry-only and unscored candidates could rank above distribution-scored ones.
- Candidates with fewer than three matched columns now keep their distribution or geometry-only score instead of receiving no fit.
- Co-projected atoms are merged by distance (0.1 Å, or 2 pixels in image coordinates, with periodic wrapping) instead of by exact rounded coordinates. In the library, 268 of 2,516 training prototypes had separate "columns" under 0.1 Å apart, including positions split across the 0/1 cell edge. The stored library column signatures (unused by inference) still use the old grouping until the library is rebuilt.
- The FFT reciprocal-peak finder is unchanged but documented as unreliable at this scale: with a few unit cells per image it misses fundamental spots for cells above about 3 Å, and parameter tuning did not fix it.

### 2026-12-17 — Element substitution into library frameworks, with a known/unknown decision

- At the user's direction, structures absent from the library are handled by substituting pool elements onto library frameworks and keeping the assignment that best agrees with the image. Code: `src/symmetrystem/substitution.py`; `reconstruct_image(..., allow_substitution=True)` is the default.
- Steps: (1) measure the 2D translation lattice of the detected input columns in Å, using the known 0.05 Å/pixel, with least-squares refinement; (2) take frameworks from the 10 top-ranked space groups with at most as many elements as the pool; (3) map each framework cell onto the measured lattice with the smallest strain (at most 20% principal strain; supercells of the visible lattice allowed); (4) enumerate one-to-one, metal/non-metal-role-compatible element assignments, skipping those that lose a charge balance the source compound had (source: common plus ICSD oxidation states; new compound: common states only); (5) score each without rendering: geometric F1 of predicted visible columns (Z^1.7 >= 15% of the brightest) against all detected columns, and mean |log ratio| of relative brightness on interior columns, adding chemistry and classifier priors; (6) render the best 10 distinct (formula, space group) candidates and score as before; (7) accept the top candidate only if render geometry F1 >= 0.7 and mean brightness error <= 0.10, else report unknown.
- Render scoring changes made along the way: registration uses every detected column away from the frame edge (interior cells only for brightness); exact rotation angles from the two measured lattices are added to the 10-degree grid (a 45-degree case was otherwise missed); brightness errors use the mean, not the median, because after median normalization the majority column type always agrees; accepted renders are ordered by (1 - screen F1) + brightness error + prior penalty.
- Optional `require_all_pool_elements=True` treats the pool as the exact composition. Use only when the composition is genuinely known and report such runs separately.
- Test rows 7–9 (used again; these rows have informed choices and are no longer a clean test): AuClO predicted from AuBrO (Br→Cl), matching the answer within ltol 0.05 / stol 0.1 (a, b = 4.195, 3.641 Å vs 4.19, 3.64 Å); CdS from CdTe (Te→S), matching; Y4N3O2 for Y4H2N3O2, the H atoms being invisible. Runtime 6–33 s per image on CPU.
- Leave-one-out on 30 internal training structures rendered with AtomVision plus blur and noise (`scripts/leave_one_out_substitution.py`; results in `reports/substitution_evaluation/leave_one_out/`). Counts are accepted-correct / accepted-wrong / unknown, then correct structure among the 10 rendered:
  - compound removed, permissive pool: 6 / 14 / 10; 16 of 30
  - compound removed, exact pool: 7 / 12 / 11; 18 of 30
  - same-space-group framework also removed, permissive pool: 3 / 17 / 10; 10 of 30
  - same-space-group framework also removed, exact pool: 4 / 15 / 11; 10 of 30
- Interpretation: substitution often reaches the right structure, but the acceptance test does not separate right from wrong. With framework analogs removed, about half of images are still accepted, almost all wrongly. Main cause: at this contrast only the heaviest columns are visible, so frameworks sharing that sublattice fit equally well, and light-atom stoichiometry (e.g. GaO2 vs Ga2O3, BiClO vs Bi2O) is not determined by the image. The chemistry priors are heuristic, untuned weights. The classifiers also rank the true space group lower on these renders than on dataset images (style shift), and renders flatter the brightness comparison (same renderer as scoring). Real validation images are needed: `scripts/export_test_examples.py --split validation` then `scripts/evaluate_substitution.py`.
- Acceptance thresholds and prior weights are provisional and must be tuned on validation images, not test rows.

### 2026-12-17 — Light columns, cell-averaged pattern comparison and top-3 guesses

- Light-atom columns are far fainter than Z^1.7 sums predict, in both the dataset images and AtomVision renders. Fitting cell-averaged images with separate heavy and light column maps gave S at about 5% of Cd in test row 8 (Z^1.7 predicts 15%) and Cl+O at about 0% of Au in row 7 (predicts 9%); AtomVision renders of the true structures gave the same (4–6% and below 0). Individual faint peaks are not detectable: maxima between heavy columns in rows 7–8 are not periodic with the lattice (13–25% translation support), so they are noise. The analytic Z^1.7 brightness model and its 15% visibility cutoff therefore overstate light columns; the render-based comparison does not.
- Added a cell-averaged pattern comparison (`fold_into_cell`, `folded_pattern_correlation` in `substitution.py`). The input and each render are averaged over their measured lattice cells (noise about 0.75 counts per bin versus 8 per pixel), compared over lattice-equivalent bases and cyclic shifts, and scored by correlation. It separates missing visible elements (row 7: AuClO 0.9985 vs AuCl 0.9946; row 8: CdS 0.9964 vs Cd 0.9871) but not candidates differing only in O or H (AuClO vs AuClO2, CdS vs CdS2, Y4N3O2 vs Y4H2O5).
- Final score adds 50 x (1 - pattern correlation). Acceptance adds pattern error <= 0.008. A decision is now accepted (one structure), ambiguous (a different structure also passes within 0.10 of the final score; up to three distinct passing structures are returned as `top_guesses`), or unknown (nothing returned).
- Weights chosen with `scripts/tune_substitution_decision.py` on stored leave-one-out scores (30 + 30 rendered training structures, so in-sample). At the chosen setting: compound removed, 6 accepted right, 3 accepted wrong, 2 ambiguous with truth in the top 3, 3 ambiguous without, 16 unknown; same-space-group framework also removed, 3 right (rebuilt from analogs elsewhere), 7 accepted wrong, 2 + 2 ambiguous, 16 unknown. Without the pattern terms the same records gave 6 / 14 / 10 and 3 / 17 / 10 (accepted right / accepted wrong / unknown). Test rows: 7 accepted AuClO; 8 ambiguous CdS, CdS2, Cd2S (truth first); 9 ambiguous Y4N3O2, Y4H2O5, YN (truth without H first).
- Lattice constants: substituted candidates have their in-plane cell strained to the measured image lattice (fractional coordinates kept); c, layer thickness and heights stay as in the source. The plain-retrieval fallback does not adjust cells.

### 2026-12-17 — Guess mode when no elements are supplied

- Challenge rules, per the user: a user may supply possible elements, not the composition. Supplying elements is the normal case; running without them is an exception that must still return a guess.
- `reconstruct_image(image, None)` (or an empty list) now runs without an element pool: library structures from the ranked space groups are fitted to the measured image lattice with their own elements, unchanged (no substitution), screened and rendered as usual. The decision always lists up to three distinct guesses; when none passes the acceptance rules the status stays `unknown` and `guesses_are_low_confidence` is true. With elements supplied, unknown still returns no guesses. A bare string is rejected as an element list.
- Test rows 7–9 without elements (truth AuClO, CdS, Y4H2N3O2): row 7 ambiguous IrClO, HgClO, AlSeBr (right structure type and cell, heavy element off by 2 in Z, which relative contrast cannot fix); row 8 unknown, low-confidence guesses SiI4, TiI4, TiBr4 (wrong); row 9 ambiguous Hf3(Al2C3)2, GeSe2, Te3N2 (wrong). Without elements, relative column brightness fixes only ratios of Z, not which elements are present, so element identity is weak; lattice and structure type can still be right. `scripts/evaluate_substitution.py --no-elements` measures this mode on validation images.
- Clarified by the user: a user may supply all elements present, just not their stoichiometry. `require_all_pool_elements=True` (candidates must contain every supplied element, any stoichiometry) is therefore allowed for challenge runs when the user knows the full element set; the permissive default (any subset) is for when they list only possible elements. `scripts/evaluate_substitution.py --all-elements-present` evaluates that setting.

## 2026-12-17: decision rules retuned on 40 validation images

Validation rows 7–46 with element pools; every rendered candidate's scores logged.

- Where it fails: the correct structure was rendered for 32/40 images, but 14 of those were rejected. Of 58 correct-candidate renders, 24 broke the brightness limit (0.10), 17 the pattern limit (0.008) and 3 the F1 limit. Correct candidates have a median brightness error of 0.05 but a long tail (p75 0.22) from imperfect light-column intensities. Pattern error barely separates right (median 0.0041) from wrong (0.0037).
- 8/40 never reach rendering: GeS (true space group outside the top 10), V3C2(SeF)2 (no framework), and six screened out. Rendering 25 candidates instead of 10 recovers only RuBr2 (rank 16) at 2–5× the time, so the budget stays at 10.
- Only 9/40 compounds are in the library as they are; 39/40 have a framework with the same space group, so substitution does most of the work.
- New settings: brightness ≤ 0.30, pattern error ≤ 0.03, F1 ≥ 0.7 (0.6 made no difference), ambiguity margin 0.05, pattern weight 50. On all 40 images: accepted-right 15, accepted-wrong 6, ambiguous with truth 7, ambiguous without 4, unknown 8 (previously 7 / 5 / 10 / 4 / 14). This is in-sample.
- Held-out estimate: leave-one-image-out (settings chosen on 39 images, scored on the remaining one) gives 12 / 6 / 10 / 4 / 8. Tuning on half the images is unstable: settings chosen on one half score 0–3 utility on the other. 40 images are too few, so retune on ≥200 with `scripts/tune_validation_decision.py`.
- `scripts/evaluate_substitution.py` now logs each candidate's scores and diagnostics for each stage (true space-group rank, whether the compound or a framework with the same space group is in the library), so retuning needs no rerun.

## 2026-12-17: 240-image validation (rows 7–246): the 40-image tuning did not hold

- Current settings, permissive pool: accepted-right 80, accepted-wrong 62, ambiguous with truth 25, ambiguous without 18, unknown 55. The correct structure was rendered for 177/240. About 43% of acceptances are wrong, against 6/21 on the first 40 images.
- No threshold setting fixes precision. Tuning on half the images still does not transfer to the other half, so the scores themselves do not separate right from wrong well enough. Settings unchanged for now.
- Analysis of the 60 wrong acceptances (replayed):
  - 30: right elements, wrong stoichiometry (e.g. NiS2→NiS, PdCl2→PdCl3, WO→WO2). These are mostly frameworks whose projections put atoms on the same columns, so only column brightness tells them apart.
  - 18: a subset or another set of elements (e.g. Y4C3F2→Y4C3), allowed because the permissive pool accepts any subset.
  - 12: right formula, wrong structure.
  - By where the truth was: 28 truth not rendered, 17 truth rendered but failing the rules, 15 truth passing but ranked lower.
- Supplying all elements (replayed by keeping only candidates with exactly the true element set) raises utility from 22 to 44.5 at the current settings (84 right / 44 wrong accepted).

## 2026-12-17: all-elements mode is the default; answers are top 3 when unsure

- Per the user: the supplied elements are normally all the elements present (stoichiometry unknown). `reconstruct_image(..., require_all_pool_elements=True)` is now the default, and the non-substitution fallback enforces it too. Pass False when the list holds only possible elements. `scripts/evaluate_substitution.py` runs all-elements by default; `--possible-elements` gives the permissive mode (output folder suffix `_possible_elements`), and `--no-elements` gives the guess mode. Earlier results were renamed: the 240-image permissive run is `validation_examples_possible_elements`, and the 40-image all-elements run is `validation_examples_all_elements_rows7-46`.
- Per the user: when the answer is unclear, give the top 3. Tuning now counts a top 3 that contains the truth as right (`--top3-weight 1`). New settings: F1 ≥ 0.6, brightness error ≤ 0.50, pattern error ≤ 0.06, ambiguity margin 0.20.
- Replay on the 240 images, keeping candidates with exactly the true element set: single answers 43 right / 20 wrong, top 3 with truth 88 / without 30, unknown 59. So 131/240 answers contain the truth, against 109 at the previous settings. Both halves of a half-split choose margin 0.2 and brightness 0.5. This is an approximation until the all-elements run is repeated, because the real mode fills the shortlist with other candidates.

## 2026-12-17: pattern comparison on the common cell of input and render

- Diagnosis (20 validation images, 200 renders): 75 pattern comparisons were refused because the lattice measured on the render was not the input's. In almost all of them the cell areas differed by an integer factor (×2, ×3, ×4, ×1/2, ×1/4), meaning a sub- or supercell: extra or missing visible columns, or a period the detector halves. Another 4 renders had no measurable lattice. All of these were rejected outright.
- Change: `common_cell_pattern_correlation` (substitution.py) compares the two on their common cell. When the render's cell is n times the input's (integer n ≤ 9, area within 6%), the input is folded on each of its index-n supercells (Hermite normal forms, Gauss-reduced); when it is 1/n, the render's supercells are used. The fit now records `pattern_status`: `compared`, `lattice_mismatch` (not related by an integer index), or `not_measured`. Acceptance fails only on `lattice_mismatch`; an unmeasured lattice is no evidence either way and the score uses MISSING_PATTERN_ERROR.
- Check on validation rows 7–46, all-elements mode: lattice mismatch now hits 1 of 58 correct candidates but 101 of 342 wrong ones, so it separates them. Pattern error for correct candidates has median 0.0042, and 4% exceed 0.06; for wrong candidates the median is 0.0074 and 38% exceed 0.06. Unknowns 4/40 (12 accepted right, 8 accepted wrong, 11 top-3 with truth, 5 without). Too few images to compare with the previous replay; needs the 240-image run.

## 2026-12-17: three element modes compared on 240 validation images (rows 7–246)

Current settings (F1 ≥ 0.6, brightness ≤ 0.5, pattern ≤ 0.06, margin 0.2, common-cell pattern):

| mode | single right | single wrong | top 3 with truth | top 3 without | unknown | answer contains truth | correct structure scored | median s |
|---|---|---|---|---|---|---|---|---|
| all elements (default) | 60 | 32 | 83 | 26 | 39 | 143 (60%) | 191 | 4.6 |
| possible elements | 53 | 36 | 77 | 39 | 35 | 130 (54%) | 177 | 5.4 |
| no elements | 0 | 35 | 4 | 166 | 35 | 4 (2%) | 8 | 7.3 |
| before (possible elements, old rules, 13:14 run) | 80 | 62 | 25 | 18 | 55 | 105 (44%) | 177 | 5.3 |

- All elements is best on every measure. Unknowns: 20 with the truth scored but failing a rule, 19 with the truth never scored.
- Retuning on the new all-elements run gains nothing (utility 86 current vs 87 best on all 240). Settings chosen on either half do no better on the other half than the current ones. Settings unchanged.
- No elements: element identity is almost never right (true element set in the top 3 for 5/240), but the structure type often is: the top candidate has the true space group for 150/240 and the top 3 contain it for 172/240. Its 35 confident answers were all wrong, so guess mode now never returns "accepted": it always gives three low-confidence guesses.

## 2026-12-17: brightness error = the smaller of the render and screen estimates

- On the 240-image all-elements run, the render-matched brightness error was unreliable for correct candidates: the quartiles for correct candidates were 0.013, 0.03 and 0.24, with 90th percentile 0.71. The screen estimate for the same candidates was 0.012, 0.03 and 0.08, with 90th percentile 0.20. Large render errors with small screen errors (e.g. TaSe2 0.98 vs 0.05, NiTe 1.29 vs 0.12, TlBr2 1.02 vs 0.08) come from pairing the render's peaks with the wrong input columns, not from wrong chemistry.
- `_brightness_error` now takes the smaller of the two estimates, for both acceptance and the final score, so a candidate is rejected only when both disagree.
- Replay on the same run (same settings): single right 41 / wrong 17, top 3 with truth 126 / without 31, unknown 25. Before: 41 / 27, 103 / 31, 38. Answers containing the truth rose from 144 to 167 and wrong answers fell from 58 to 48. Settings chosen on either half transfer to the other better than before. Possible-elements replay: 133 → 152 answers containing the truth.
- Remaining 48 wrong answers: 32 with the truth never scored (shortlist recall), 16 with it scored but beaten, 14 of those by a different stoichiometry.

## 2026-12-17: submission script for the JARVIS-Leaderboard AtomGen c2db STEM benchmark

- Organisers' brief: predicted structures for every test image as csv.zip files in the JARVIS-Leaderboard AtomGen format; reproducible script and environment (Docker or conda); train only on the train split. Targets: lattice a MAE < 0.3 Å and structure RMSD < 0.1 Å. The format was copied from the MicroscopyGPT contribution (`jarvis_leaderboard/contributions/microscopygpt_qwen3vl_8b`): seven files, `AI-AtomGen-stem-c2db-test-rmse.csv.zip` (POSCAR strings) and `AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip`, each `id,target,prediction`, 352 test ids.
- `scripts/make_submission.py` streams the test split, passes the image and the element set (all elements, no counts) to `reconstruct_image`, and submits one structure per image. Accepted or ambiguous: the top structure. Unknown: the best-ranked candidate anyway. The top 3 are kept in `predictions.jsonl`. The run is resumable, and the script also writes `summary.json` and `metadata.json` (team fields to fill in). `run.sh`, `Dockerfile`, `environment.yml` and `requirements.txt` reproduce it.
- Cell convention: training answers use primitive cells (97.5%), c = layer thickness + 15.0 Å (IQR 14.82–15.24 over 2,516 structures), the layer at z = 0.5, and gamma = 120 for hexagonal cells. Predictions are rewritten to this convention: primitive cell, hexagonal 60° written as 120°, c from the thickness. On validation rows 7–46 this gave c MAE 0.96 Å (2.93 on the first six before the change). Lattice a MAE was 0.38 Å, mostly from wrong structures and from a/b swaps on rectangular cells (the dataset has no consistent a/b order). The top structure matched the target for 26 of 40.
- Open question for the organisers: the default library includes JARVIS-DFT-2D and 2DMatPedia structures. These are not training data in the ML sense, but they may contain test compounds. `--library train-only` restricts the library to the training split.

## 2026-12-17: faint columns no longer count against a candidate in the screen

- Diagnosis: of 14 wrong answers where the true structure was scored but lost to another stoichiometry (240-image run), the screen geometry term was the main reason. Summed over them, the truth's (1 − F1) was 1.8 higher than the winner's; brightness added 0.3 and pattern 0.9. True structures with extra light columns (ZrF2 vs ZrF, ScO2 vs ScO, VTe vs V2Te) lost precision because those columns were predicted visible but not detected.
- Measured detection rate of true columns (40 validation images) by Z^1.7 weight relative to the brightest column: < 0.10: 0%; 0.10–0.15: 29%; 0.15–0.20: 0% (n = 12); 0.20–0.30: 90%; 0.30–0.40: 61%; 0.40–0.60: 83%; ≥ 0.60: 100%.
- Change (substitution.py): columns ≥ 0.60 are required; columns between 0.10 and 0.60 are optional, so a match counts but a miss does not lower precision; fainter columns are ignored (the cut-off was 0.15). Translations are anchored on required columns. The previous behaviour is VISIBLE_COLUMN_RELATIVE_WEIGHT = 0.15 with REQUIRED_COLUMN_RELATIVE_WEIGHT = 0.
- Check (46 validation images rerun in the cloud workspace, against the Mac run replayed with the current rules): 5 improved (NiS2, RhS, GeS, VBi2, TlBr2), 3 got worse (NiTe, RuBr2, NiI3), and MgBr2 went from a wrong single answer to a wrong top 3. Small sample; it needs the 240-image run. The first test submission (16:45 run) used the previous screen.

## 2026-12-17: first test submission (v1) and output formatting

- `submissions/symmetrystem_v1`: all 352 benchmark ids, the same set as `c2db_stem.json` in the leaderboard repository. Statuses: 133 accepted, 176 top 3, 42 unknown, 1 error (ReCu2F6: no library candidate; it got the fallback structure). Self-reported from the targets: lattice a MAE 0.258 Å (MicroscopyGPT's contribution: 0.336 Å), b 0.417, c 1.23, gamma 2.64°; the submitted structure matches the target (StructureMatcher ltol 0.2, stol 0.3, 5°) for 224/352. These numbers are reported only. Nothing was tuned on the test set.
- POSCAR numbers now use the benchmark's format (repr of the value rounded to 5 places for the lattice and 3 for coordinates). With it, our target strings are identical to the benchmark's for all 352 ids.
- Cell convention: angles within 2° of 90 are set to 90; within 2° of 120 with |a − b| < 2%, to 120 with a = b. Fractional coordinates are wrapped after rounding. `--rewrite-only` re-applies the convention and format to an existing `predictions.jsonl` without inference.
- Result of the 240-image all-elements validation with the new screen (18:10 run), against the earlier run replayed with the same rules: answers containing the truth 167 → 173, wrong answers 48 → 43, unknown 25 → 24; 13 images better and 7 worse. Half A unchanged (utility 76 → 76), half B better (43 → 54). The single structure that would be submitted is correct for 139 → 140 of 240, so the leaderboard gain is small; the gain is in the top 3. Kept. The test submission is rerun with this code so that the submitted files match the code (v2).

## 2026-12-17: single-image command for users and the demo

- `scripts/predict_image.py image.png --elements ... [--possible-elements ...] [--figure out.png] [--cif out.cif]` prints the decision, the top guesses with their source framework, the predicted cell and the time. It saves the top structure in the submission's cell convention, and a figure of the input with detected columns beside the simulated prediction. matplotlib added to requirements.txt.
- Checked in the cloud workspace: validation row 7 → WSe2 accepted from the WTe2 framework (8 s); test row 7 → top 3 led by AuClO from the AuBrO framework (10 s); validation row 27 → top 3 led by GaBrO.
- The walkthrough doc was rewritten for the current pipeline: overview, how it works, results, how to use it, demo video plan, limitations.

## 2026-12-17: hydrogen demo, and stacked atoms of one element count once in AtomVision

- `scripts/demo_invisible_atoms.py image answer --remove H --figure out.png` renders the true structure and the chosen element's atoms alone on the same scale. For test row 9 (Y4H2N3O2), H reaches 0.17% of the brightest pixel; each H shares a column with Y, O and N and carries 0.18% of that column's Z^1.7 weight; O reaches 6.0% and N 4.8%. The pipeline's answer is a top 3 that differs only in light atoms: Y4H2N3O2 (correct), Y4H2N2O3, Y4H3(NO)2, all from the Hf4H2N3O2 framework. Figures: `reports/demo/`.
- Finding: AtomVision `STEMConv.superpose_deltas` adds atoms with `array[rows, cols] += weight`. NumPy fancy-index addition does not accumulate repeated indices, so atoms of one element stacked on the same pixel count once. An S2 column renders like one S: the S/Mo peak ratio is 0.213 for MoS2 and 0.214 for MoS, where Z^1.7 sums predict 0.388 and 0.194. If the challenge images were made with this code (the settings match), stoichiometries that differ only in stacked same-element atoms (MX vs MX2 with X stacked) give identical images and cannot be told apart from the image. This explains part of the "light columns fainter than Z^1.7" observation and the stoichiometry ties. `STACKED_ATOMS_OF_ONE_ELEMENT_COUNT_ONCE` in substitution.py models it, but it is off: on 40 validation images it did not lower the true structures' screen brightness error (median 0.043 vs 0.047, mean 0.216 vs 0.207).
- Removing atoms and re-rendering is not a clean comparison: STEMConv centres the field on the atoms' centroid, so removing atoms shifts every column by a fraction of a pixel (a 13% apparent difference for H). The demo therefore renders the element alone.

## 2026-12-17: demo notebook

- `notebooks/symmetrystem_demo.ipynb`, saved with outputs, runs three demos: WSe2 (validation row 7), AuClO (test row 7) and Y4H2N3O2 (test row 9), the last with the hydrogen contribution figure, plus an optional no-elements run. `predict_image.py` and `demo_invisible_atoms.py` now expose `predict`/`make_figure` and `element_contribution`/`make_figure` for it. The notebook needs `pip install jupyter`.
- Correction: with the current code, WSe2 (validation row 7) is accepted from the MoSe2 framework (Mo → W). The WTe2 framework won in the earlier 14:24 run, and the 2026-12-17 single-image entry above mentions WTe2.

## 2026-12-18: registration shifts reduced into one cell (proposed by andrewklayk)

- Bug: the screen's registration kept the raw shift t = p_j − c_k for each group of equivalent shifts (first in list order). Shifts can be almost the field's width F. The framework is tiled over [−M, F + M] per axis (M = |a| + |b|), so a shift t > M leaves the strip [0, t − M) with no framework columns: image columns there go unmatched and recall (so F1) drops even for the right framework. Precision is unaffected.
- Fix (substitution.py `_registrations`): t′ = frac(t·A⁻¹)·A, the equivalent shift inside one cell. Its components are at most M, so the tiles always cover the field; the overlay is the same.
- Checks: a unit test with far-edge columns listed first went from F1 0.53 (recall 9/16) to 1.0. On 22 validation images where the true structure could be screened, its screen F1 rose for 8 and fell for none (mean 0.912 → 0.938, median 0.934 → 0.966).
