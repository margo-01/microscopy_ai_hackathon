# Instructions for coding agents

## Mission and boundaries
Build a reproducible CPU-first scientific baseline, not a large generative model. Read README.md, METHODS.md, DATASET.md and ROADMAP.md before implementation. Work one milestone at a time. Do not assume the paper and competition dataset have identical simulation settings.

## Scientific integrity
- Default to image-only inference. Never use held-out answers, IDs, questions, messages or formula-derived features as inference inputs. Formula-assisted experiments must be separately configured and reported only if permitted.
- Split before fitting preprocessors, classifiers, prototype libraries or tuning thresholds. Group related views/augmentations by material ID when possible. Keep official test untouched until final evaluation. Do not retrieve external structures that could contain test targets.
- Compute symmetry labels from training structures using spglib; record tolerance, cell setting and failures. Do not silently symmetrize labels or discard failures. Distinguish projected plane symmetry from 3D space group.
- Keep units explicit: angstrom, degree, fractional coordinates, pixel. Never assume fixed pixel size without verification. Keep coordinate conventions documented and tested.
- Treat space-group/species predictions as soft rankings, not hard truth. Include fallback retrieval when classifiers are uncertain. Report top-k recall and class imbalance.
- A projected image cannot uniquely determine z, vacuum c or all chemical identities under the stated model. Report ambiguity; use training priors rather than claiming image-based recovery.
- Never fabricate results, benchmark timings or dataset statistics. Record assumptions and unresolved questions.

## Engineering
- Keep everything as simple as possible. Choose the smallest implementation that meets the current milestone; avoid extra interfaces, abstractions, dependencies and configuration unless they solve a demonstrated need.
- Python 3.11; NumPy/SciPy/scikit-image/scikit-learn/spglib/pymatgen. XGBoost optional baseline; no GPU dependency by default.
- Use src/symmetrystem/ package, tests/, scripts/, configs/, reports/. Keep functions small, typed where useful, with docstrings describing shapes and units. Prefer vectorization and cached features; avoid nested parallelism.
- Use deterministic seeds, explicit configuration, structured logs and versioned split manifests. Cache by dataset revision and configuration hash. Never commit raw datasets or model binaries.
- Write synthetic tests before complex image processing: lattice roundtrip, periodic translations, rotations, overlapping column weights, simulator normalization, alignment and symmetry labels. Test parser on real inspected examples and malformed input.
- Run targeted tests then full pytest; run ruff check. Report commands, outcomes, changed files and blockers. Do not claim tests passed unless executed.
- Do not download large datasets, install heavy packages or launch long jobs without checking size/resources and informing the user. Prefer a small smoke test first.
- Do not change evaluation definitions or expand scope without documenting rationale. Stop at milestone acceptance criteria and summarize next steps.

## Updated research priorities
- Reuse before reimplementing: audit AtomVision and AutoMat first; see EXTERNAL_TOOLS.md. Pin commits, check code/weight licences and external-data rules. Do not import external candidate databases or pretrained weights without approval and overlap audit.
- Keep CPU-only baseline; train two independent classifiers (space group and species count), compare dummy/random forest/XGBoost. Audit layer groups alongside space groups where supported; do not silently switch labels. Use grouped composition/prototype holdouts as additional stress tests.
- Make PICS-inspired integrated column intensity a first-class feature and cheap candidate screen. Preserve raw image values; do not apply denoising or per-image normalization without measuring its effect on quantitative intensity. Use joint periodic Gaussian fits, background subtraction, uncertainty and overlap diagnostics. Never call arbitrary image units absolute scattering cross sections.
- Validate the forward simulator early on known development-training structures. Check true-versus-decoy ranking, not just visual similarity. Use PICS screening then aligned pixel matching; tune combined scores on validation, not test. Do not double-count image-derived evidence as independent likelihoods.
- Compare retrieval without ML, with ML, with PICS, and with full refinement at matched candidate budgets. Report candidate recall, runtime and final structural metrics. Do not claim novelty or superiority before evidence.
- If repository already has completed milestones, inspect git status and existing reports; preserve work and resume at first incomplete milestone. Do not overwrite user code or rerun expensive jobs automatically.
