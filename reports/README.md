# Reports index

## Current overview

- [One-example reconstruction and relative-PICS walkthrough](reconstruction_walkthrough/README.md) — canonical visual report showing the image, model predictions, retrieved candidate, fixed-scale AtomVision render, detected columns, geometry matching and relative PICS-inspired values.
- [Peak-threshold sweep](reconstruction_walkthrough/peak_threshold_check.png) — updated peak counts for the same image; the full walkthrough figure still reflects the older threshold.
- [AtomVision scale/crop diagnostic](atomvision_reproduction/scale_geometry_diagnostic.md) — training-only check explaining the supplied 0.05 Å/pixel image scale and the role of the 50 Å structure crop.

## Core audit and model reports

- [M0 completion summary](M0_completion.md)
- [Training structure and symmetry audit](dataset_symmetry_audit.md)
- [Training/validation split audit](train_validation_split.md)
- [Image encoding audit](image_encoding_audit/README.md)
- [Symmetry and tolerance robustness](graphene_symmetry_robustness/README.md)
- [Image-only model baselines](model_baselines/README.md)
- [Current angular and pairwise feature experiments](model_improvements/angular_features/README.md) and [pairwise feature results](model_improvements/pairwise_features/README.md)
- [Space-group suggestion coverage](space_group_suggestions/README.md)
- [Structural library, labels and retrieval](structural_library/README.md)
- [AtomVision training-image reproduction](atomvision_reproduction/README.md)

See the repository-level `METHODS.md`, `ROADMAP.md` and `DECISIONS.md` for current methods, status, limitations and decisions. Preliminary sample audits and superseded exploratory summaries were removed; the relevant findings are retained in those core documents or in the full audits above.
