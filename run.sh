#!/bin/bash
# SymmetrySTEM contribution: c2db STEM image + element set -> crystal structure.
# Image-only classifiers rank space groups; library frameworks (training split,
# JARVIS-DFT-2D, 2DMatPedia) are strained to the measured image lattice, the
# supplied elements are substituted onto their sites, candidates are screened by
# column positions and PICS brightness, forward-simulated with AtomVision STEMConv
# and accepted, listed as a top 3, or marked unknown (the top-ranked candidate is
# still submitted). CPU only, about 5 s per image.
set -euo pipefail
cd "$(dirname "$0")"
python scripts/make_submission.py --split test --output submissions/symmetrystem "$@"
