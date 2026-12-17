# SymmetrySTEM
CPU-first, symmetry-informed reconstruction of 2D crystal structures from simulated STEM images for the hackathon.

## Scientific objective
Predict lattice lengths and angles, atomic species and fractional coordinates from an unseen STEM image. Use supervised ML to shortlist space groups, species counts and optionally atom counts; use image analysis to recover projected geometry; retrieve training-derived structural prototypes; rank and refine candidates by quantitative forward image matching. Compare against simple baselines before adding complexity.

## Scope
Assume (001) projection provisionally; confirm challenge rules, formula availability, pixel scale, evaluation implementation and permitted external data. Default to image-only inference and training-only prototype library. No large VLM, GPU, DFT or unrestricted Wyckoff enumeration in the MVP.

## Setup
Python 3.11 recommended. Create a virtual environment, then run `pip install -e '.[dev]'`. Run `pytest` to check the current code. The repository includes dataset and symmetry audits, image-only CPU classifiers, a training-only structural library, and a diagnostic end-to-end prototype with AtomVision rendering and relative PICS-inspired column ranking. It is not yet a validated reconstruction pipeline: the focused walkthrough shows a missed space group, an incorrect leading prototype and imperfect column registration. Start with [the one-example walkthrough](reports/reconstruction_walkthrough/README.md); use [the reports index](reports/README.md) to find supporting audits. See ROADMAP.md for milestone status and AGENTS.md for development instructions.


## References
- Choudhary, MicroscopyGPT, J. Phys. Chem. Lett. 16, 7028–7035 (2025), https://doi.org/10.1021/acs.jpclett.5c01257.
- Yamazaki et al., Ultramicroscopy 98, 305–316 (2004), https://doi.org/10.1016/j.ultramic.2003.08.023 (quantitative chi-square matching).
- Dataset: https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem

See METHODS.md, DATASET.md and ROADMAP.md for details.

## Updated research direction
Use lightweight classifiers to rank space/layer-group and species-count hypotheses; retrieve internal training and approved external prototypes; optionally narrow by a user-supplied element pool; screen candidate chemistry using probe-position integrated cross section (PICS)-inspired column weights; then refine the best candidates against aligned forward STEM images. Reuse AtomVision if its renderer matches the data; investigate standalone AutoMat tools. Optional pretrained force fields are deferred until the baseline works and rules/licences/overlap are checked.

After space-group retrieval, a user may enter a pool of possible elements to narrow candidates: each candidate must use only elements from that pool, but need not contain every listed element or match the list's length. This is an optional user-supplied prior, not an image-derived model prediction. See `reports/structural_library/README.md`.

Research question: do learned crystallographic constraints and integrated-intensity screening improve candidate recall, reconstruction accuracy or CPU cost relative to retrieval and pixel matching alone? This is a hypothesis, not an established novelty claim. See LITERATURE.md and EXTERNAL_TOOLS.md.
