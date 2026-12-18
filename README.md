# SymmetrySTEM

**Welcome to SymmetrySTEM! This physics-informed tool will help you identify atomic structure from STEM images**

Microscopy Hackathon 3, challenge 2.8 (Kamal Choudhary, Johns Hopkins University).

SymmetrySTEM takes a simulated HAADF-STEM image of a 2D material (256 × 256 pixels, 0.05 Å per pixel) and the elements present, without the explicit compound stoichiometry. It returns the full crystal structure: lattice parameters, atom types and fractional coordinates as well as the symmetry. When the image cannot decide between candidates, it returns a top 3 instead of a guess.

It runs on a laptop CPU in about 5 s per image. It uses no neural network and no GPU. Every answer is checked against a forward STEM simulation made with the same simulator as the challenge images.

![Pipeline](reports/demo/pipeline.png)

## Results

The test results below come from the 352 official test images, scored against the structures bundled with them. They are reported only: nothing was tuned on the test set.

| Test set, 352 images (all elements supplied) | SymmetrySTEM | MicroscopyGPT (leaderboard) |
|---|---|---|
| Mean absolute error, lattice a | **0.284 Å** (target < 0.3 Å) | 0.336 Å |
| Mean absolute error, lattice b / c | 0.472 Å / 1.25 Å | |
| Submitted structure matches the true one* | 229 / 352 (65%) | |
| Time per image | about 5 s, laptop CPU | |

\* pymatgen `StructureMatcher` (ltol 0.2, stol 0.3, angle_tol 5°, species must match). The leaderboard's RMSD is computed by the leaderboard and is not reproduced here.

By element mode, on the same 352 test images:

| Mode | Correct | Correct in top 3 | Wrong | Unknown |
|---|---|---|---|---|
| All elements present (default) | 114 (32%) | 138 (39%) | 57 (16%) | 43 (12%) |
| Possible elements (any subset) | 89 (25%) | 130 (37%) | 92 (26%) | 41 (12%) |
| No elements | 0 | 5 (1%) | 307 (87%) | 40 (11%) |

With all elements, 252 of 352 answers (72%) contain the true structure. On 240 validation images held out from the training split, the figure is 168 (70%).

![Results by element mode](reports/substitution_evaluation/test_examples_mode_comparison.png)

**Element modes.** The normal mode is to supply all elements present. `--possible-elements` accepts a list of candidates that may not all be present. With no elements at all, the tool still gives three low-confidence guesses: the top candidate has the true space group for 193 of 352 test images, but the elements are rarely right. `scripts/plot_mode_comparison.py` draws the comparison.

## How it works

1. **Find the atom columns.** The tool detects peaks and integrates each column's brightness, giving relative projected integrated cross sections (PICS, proposed by Nellist Group). It measures the lattice from the peak spacings.
2. **Rank the symmetry.** 
We train two random-forest classifiers (250 trees each), both on the same 68 image features: one to rank space groups for a given STEM image, and another to predict the number of elements. The top-ranked space groups determine which structural-library frameworks are searched and add a rank penalty to each candidate's score.

The features are computed from the raw image:
- fractions of pixel values in 16 bins (a histogram)
- share of Fourier power in each of 24 spatial-frequency rings, which captures lattice spacings
- strength of 2-, 4-, 6- and 8-fold rotational symmetry in the Fourier power 
- a flag set when atom-column detection fails
- number of detected columns discarded because their integration region touches the image border
- number of columns kept
- 5th, 25th, 50th, 75th and 95th percentiles of the nearest-neighbour distance between kept columns, as a fraction of image size
- 5th, 25th, 75th and 95th percentiles of log(column brightness / median column brightness), where a column's brightness is its background-subtracted intensity summed over its Voronoi cell
- fractions of kept-column pairs in 12 distance bins, up to half of image size


The classifiers only order the search; nothing is excluded.

3. **Build candidates from the library.** The library holds 9,970 structures: 2,516 from the training split (NO TEST DATA), 1,103 from JARVIS-DFT-2D and 6,351 from 2DMatPedia. For each one, the tool:
   - strains it onto the measured lattice (at most 20%);
   - swaps the supplied elements onto chemically compatible, charge-balanced sites;
   - screens it without simulation, by column positions and brightness.

   The best 10 candidates go on to simulation.
4. **Simulate and compare.** Each candidate is rendered with AtomVision `STEMConv` at the settings (power factor 1.7, 0.05 Å per pixel) and must pass three checks:

   | Check | Rule |
   |---|---|
   | Column positions | F1 ≥ 0.6 |
   | Column brightness | mean absolute log ratio ≤ 0.5 |
   | Cell-averaged image pattern | correlation error ≤ 0.06 |

   The pattern check is the only one that sees light atoms too faint to detect one by one.
5. **Decide.** Passing candidates are ranked by (1 − F1) + brightness error + 50 × pattern error + a small prior. The outcome is:
   - **accepted** when no other structure scores within 0.2 of the best;
   - **top 3** when one does;
   - **unknown** when nothing passes (the best-ranked candidate is still submitted).
6. **Write the structure** in the dataset's convention: primitive cell, angles snapped to 90° or 120°, c = layer thickness + 15 Å with the layer centred at z = 0.5.

The design decisions, with the evidence for each, are in [DECISIONS.md](DECISIONS.md).

## Quick start

Python 3.11, from the repository root:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pip install --no-deps atomvision==2023.5.6 jarvis-tools==2026.6.12
```

AtomVision and jarvis-tools are installed without their dependencies: only the STEM renderer is used. Conda users can run `conda env create -f environment.yml`, then the same `--no-deps` line.

**Model files.** The two trained classifiers are in git. The structure library (`internal_training.sqlite`, 65 MB) is in `symmetrystem_artifacts.zip` (10 MB) in the repository root: run `unzip symmetrystem_artifacts.zip` there. Or rebuild everything with `bash scripts/build_artifacts.sh` (see [Reproducing the models](#reproducing-the-models)). The pipeline needs:

```
artifacts/model_baselines/space_group_pairwise_experiment.joblib
artifacts/model_baselines/element_count_pairwise_experiment.joblib
artifacts/structural_library/internal_training.sqlite
```

**One image:**

```bash
python scripts/export_test_examples.py --split test --start-index 6 --count 3   # test rows 7-9
python scripts/predict_image.py data_exports/test_examples/test_row_0007.png --elements Au Cl O \
    --figure result.png --cif result.cif
```

This prints the decision, the top guesses with the library structure each came from, the predicted cell and the time. It saves a figure and the top structure as a CIF.

**From Python:**

```python
from symmetrystem.reconstruction import reconstruct_image
result = reconstruct_image(image_array, ["Au", "Cl", "O"])
result["decision"]["status"]        # "accepted", "ambiguous" (top 3) or "unknown"
result["decision"]["top_guesses"]   # formula, space_group, predicted_structure (pymatgen dict)
```

**Demo notebook:** [`notebooks/symmetrystem_demo.ipynb`](notebooks/symmetrystem_demo.ipynb) runs three examples with figures:

| Example | Result |
|---|---|
| WSe2 | accepted, built from a MoSe2 library structure |
| AuClO | top 3, because oxygen is nearly invisible |
| Y4H2N3O2 | top 3; shows that hydrogen contributes 0.17% of the brightest pixel |

To run it, register the environment as a kernel with `python -m ipykernel install --user --name symmetrystem`.

## Reproducing the submission

```bash
bash run.sh        # = python scripts/make_submission.py, about 30 min on a laptop
```

This streams the official test split from Hugging Face and writes the following to `submissions/symmetrystem/`:
- the seven JARVIS-Leaderboard AtomGen files (`AI-AtomGen-stem-c2db-test-rmse.csv.zip` and `AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip`);
- `predictions.jsonl` with every decision and top 3;
- `metadata.json`.

Interrupted runs resume. Options:
- `--library train-only` restricts the library to the training split.
- `--rewrite-only` reformats an existing run without inference.

**With Docker:**

```bash
docker build -t symmetrystem .
docker run --rm -v "$PWD/submissions:/app/submissions" symmetrystem
```

**Evaluation on held-out images:**

```bash
python scripts/export_test_examples.py --split validation --start-index 6 --count 240
python scripts/evaluate_substitution.py data_exports/validation_examples            # all elements
python scripts/evaluate_substitution.py data_exports/validation_examples --possible-elements
python scripts/evaluate_substitution.py data_exports/validation_examples --no-elements
python scripts/plot_mode_comparison.py reports/substitution_evaluation/validation_examples
```

`scripts/tune_validation_decision.py` replays the decision rules on saved results without rerunning the images.

## Reproducing the models

All learning uses the training split only. A grouped 80/20 train/validation split (seed 42, grouped by material) is pinned in `reports/splits/train_validation_seed42.json`. `bash scripts/build_artifacts.sh` downloads the external snapshots (checksums verified) and runs the steps below; to run them by hand, in order:

```bash
python scripts/create_train_validation_split.py      # the pinned grouped split
python scripts/evaluate_pairwise_features.py         # space-group and element-count classifiers
python scripts/build_internal_structural_library.py  # library from the training split
python scripts/integrate_external_structures.py      # adds JARVIS-DFT-2D and 2DMatPedia
```

The last command reads pinned snapshots in `cache/external_structures/`:
- JARVIS-DFT-2D, figshare 10.6084/m9.figshare.6815705.v8;
- 2DMatPedia, figshare 10.6084/m9.figshare.7699910.v3.

**Data use.** No model is trained on test data, and the test split is read only to predict and to report. The external structures are public DFT databases used as a structure library, not as training data; they may contain compounds that also appear in the test set. `--library train-only` gives a run without them.

## Repository layout

| Path | Contents |
|---|---|
| `src/symmetrystem/reconstruction.py` | the pipeline, decision rules and settings |
| `src/symmetrystem/substitution.py` | lattice measurement, element substitution, screening, pattern comparison |
| `src/symmetrystem/pics.py` | column detection, integration and registration |
| `src/symmetrystem/features.py` | image features for the classifiers |
| `src/symmetrystem/structural_library.py` | the structure library |
| `scripts/` | prediction, evaluation, submission, demo and rebuild scripts |
| `notebooks/` | the demo notebook |
| `tests/` | unit tests (`pytest`) |
| `DECISIONS.md` | every design decision with its evidence |
| `reports/` | evaluation results, the train/validation split, figures and the presentation |
| `submissions/symmetrystem/` | the leaderboard files, every prediction with its top 3, and metadata |

## Limitations

- **Coverage.** When no library structure has the right arrangement, or it ranks outside the 10 simulated, the answer is wrong. This is about two thirds of wrong validation answers.
- **Light atoms.** H, O, F and N columns are faint or invisible. For example, H reaches 0.17% of the brightest pixel in Y4H2N3O2. Stoichiometries with the same heavy-atom columns can tie; the tool then gives a top 3.
- **Stacked atoms.** The simulator (`STEMConv.superpose_deltas`) adds atoms with NumPy fancy-index `+=`, which does not accumulate repeated indices. Atoms of one element stacked on the same pixel therefore count once: an S2 column renders like one S. MX and MX2 with stacked X then give the same image.
- **Cell choice.** The dataset has no fixed rule for which side of a rectangular cell is a, so some correct structures are submitted with a and b swapped. This raises the lattice errors.

## References

- K. Choudhary, MicroscopyGPT, J. Phys. Chem. Lett. 16, 7028–7035 (2025), https://doi.org/10.1021/acs.jpclett.5c01257
- Dataset: https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem
- AtomVision: https://github.com/usnistgov/atomvision
- JARVIS-Leaderboard AtomGen: https://atomgptlab.github.io/jarvis_leaderboard/AI/AtomGen/
- Yamazaki et al., Ultramicroscopy 98, 305–316 (2004), https://doi.org/10.1016/j.ultramic.2003.08.023

