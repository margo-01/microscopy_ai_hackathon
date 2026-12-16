# M0 completion: audit and scaffold

**Status:** complete for the M0 acceptance criteria. This completes the CPU-first scaffold and the training-only audit; it does not claim a validated reconstruction model.

## Acceptance evidence

- **Environment and package:** Python 3.11 environment, `src/symmetrystem` package and `pyproject.toml` with the CPU-first project dependencies.
- **Parser and structural audit:** at dataset revision `0db756fb10712364f3f870e17dea2ae18442ee37`, all 3155 official training answers parsed. The 3D and layer symmetry APIs returned labels at all six tolerances; no parse failures or missing labels were recorded. No image, question, message, or official test field was read for this audit.
- **Tolerance audit:** 1197/3155 structures kept one space-group label across all six tested `symprec` values; 1958 changed at least once. From 0.01 to 0.02 Å, 364 space-group labels and 364 layer-group labels changed. Stability is not a correctness check.
- **Layer-axis feasibility:** axis 2 is the longest supplied lattice axis for all 3155 structures; the minimum ratio of longest to second-longest axis is 1.448. This supports, but does not prove, that axis 2 is the physical vacuum direction.
- **Grouped split:** a deterministic seed-42 80/20 split contains 2524 training and 631 validation records. Material keys, exact fingerprints and 11 conservative structure matches were grouped; train/validation group intersection is empty. Official test access is recorded as false in the manifest.
- **Image encoding:** a reproducible, bounded sample audited 200 training images; all were grayscale 256 × 256 `uint8`, with no decode failures. Per-image means ranged 21.67–96.37. The bounded shuffle may favor early stream rows; this is not a full-population estimate.
- **Checks:** 13 tests passed; Ruff passed. The tests include a known cubic Si example returning space group 221.

## Reproduce

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
.venv/bin/python scripts/audit_training_symmetry.py
.venv/bin/python scripts/create_train_validation_split.py
.venv/bin/python scripts/audit_image_encoding.py --sample-size 200 --seed 42
```

The three dataset commands above stream training-only fields from Hugging Face. Symmetry and split audits read `id` and `answer`; the image audit reads `id` and `image` for its bounded sample. None accesses the official test set.

## Limitations carried forward

- No independent trusted symmetry labels or unrounded source structures are available in this audit, so label correctness is unresolved. Do not use one `symprec` label as hard truth.
- spglib printed `ssm_get_exact_positions` and `get_bravais_exact_positions_and_lattice` diagnostics while returning labels. The affected structures were not identified; investigate before relying on labels as strict constraints.
- Rare classes are missing from validation (space groups 143, 17, 3 and 53; element labels Cs, K, Na and Rb). Validation metrics cannot establish performance for them.
- Image brightness varies substantially. Its cause (gain, background, normalization, or other rendering variation) and representativeness of the bounded sample remain unresolved. Pixel levels are not calibrated cross sections.
- Pixel scale, exact simulator settings, physical slab-axis convention, external-data rules and official evaluation details still need confirmation.

M0.5 is next: complete the pinned AtomVision/AutoMat audit and a small AtomVision reproduction on development-training examples before building the image feature pipeline.
