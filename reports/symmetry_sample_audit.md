# Preliminary symmetry-label audit

**Status:** 50-record prefix sample from the training split; not the full M0 audit. The streaming sample contains image payloads, but only 50 records were decoded. No official test records were accessed. Dataset revision is not yet pinned.

## Method

- Parsed each `answer` and constructed a cell using the provided lengths (Å), angles (degrees), species and fractional coordinates, with `pymatgen.core.Lattice.from_parameters`.
- Calculated 3D space groups with spglib at `symprec = 0.001, 0.005, 0.01, 0.02, 0.05, 0.10 Å`, angle tolerance `-1°` (spglib default behavior).
- Calculated layer groups separately with spglib's `get_symmetry_layerdataset`, setting `aperiodic_dir=2` because the sampled cells place the long vacuum dimension in the third lattice direction. This API does not expose the angle-tolerance parameter supported by the 3D routine.
- For the first 30 parsed structures, perturbed every fractional coordinate independently with uniform noise in `[-0.0005, +0.0005]`, held the lattice fixed, and compared the resulting space group at `symprec=0.01 Å` with the unperturbed label. Seed varied deterministically by sample index.

## Results

- Parsing: 50/50 records succeeded.
- At the provisional `symprec=0.01 Å`, space groups were: SG 115 (7), 129 (7), 187 (6), 59 (6), 123 (4), 156 (4), 164 (3), 127 (3), 12 (2), 8 (2), and SG 1, 7, 11, 31, 38, 191 (one each).
- Comparing all six tolerances, 31/50 structures retained one space-group number at every tolerance; 19/50 changed at least once. These are labels from this ordered sample, not dataset-wide frequencies.
- For the first 30 structures, the mean exact-label retention under the added coordinate jitter was 0.280, with minimum 0.0. Per-structure recovery values ranged widely (examples: 0.97 for the first Mo-S-Se cell and 0.00 for one Fe-Se cell).
- spglib printed `ssm_get_exact_positions` / `get_bravais_exact_positions_and_lattice` diagnostics for some calls. Calls still returned labels in this run, but the diagnostics must be investigated and counted in the full audit rather than ignored.

## Interpretation and limitations

The tolerance sweep shows that a single fixed `symprec` can change labels for a substantial fraction of this 50-record sample. The stability fraction is only a descriptive measure: it does not identify the physically correct group. Prefer neither the largest nor smallest symmetry automatically.

The coordinate perturbation experiment is a sensitivity test, not verification against ground truth. Independent jitter deliberately breaks exact symmetry; it does not recover the unknown pre-rounded coordinates. Since answer coordinates appear rounded to 0.001 fractional units, the perturbation scale is a plausible uncertainty probe, but original unrounded structures or database symmetry metadata would be needed to measure label correctness.

Layer-group numbers are not 3D space-group numbers and are not projected plane-group labels. The layer calculation depends on the third cell axis being the nonperiodic direction; this assumption was checked against the sample's long third lattice dimension but is not yet verified for every record. The 50-record prefix is not randomized and may overrepresent adjacent structures or compositions.

## Reproducibility

Run `.venv/bin/python scripts/audit_symmetry_sample.py`. The script streams 50 rows from `split="train"`; it does not save images. Unit checks are in `tests/test_symmetry.py`. CPU runtime was not separately benchmarked.

## Next checks

1. Pin the dataset revision and determine whether the answer contains original unrounded structure values or only rounded strings.
2. Inspect several stable and unstable structures manually, including spglib diagnostic cases, and check lattice/coordinate parsing and cell setting.
3. Expand the audit across training structures without fetching image payloads unnecessarily; record all tolerance transitions, failed calls, and separate layer-group results.
4. Compare labels against trusted training-side reference metadata if available and permitted. Until then, label stability is not correctness.
