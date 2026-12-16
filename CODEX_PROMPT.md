# Next Codex task
Read AGENTS.md, README.md, METHODS.md, DATASET.md, ROADMAP.md, LITERATURE.md, EXTERNAL_TOOLS.md and configs/baseline.yaml. Inspect git status, existing code and reports first. Preserve completed work. Summarize the current milestone and propose the smallest next step.

If M0 is incomplete, implement/finish M0 only: verify training schema, parse structures, derive space-group labels and tolerance sensitivity, species/atom counts, layer-group feasibility, image intensity encoding and deterministic grouped splits. Report actual distributions and failures. Do not access official test.

If M0 is complete, implement M0.5 only: audit AtomVision and AutoMat, pin versions and licences, inspect simulator settings, reproduce a small set of development-training images and compare aligned pixel residuals and true-versus-decoy ranking. Do not download large checkpoints or external structure libraries. Document blockers before expanding scope.

For either task, run relevant tests, report exact commands/results, CPU runtime and assumptions. Do not implement later milestones yet. PICS-inspired integrated intensity is a central planned feature, not an already validated measurement. Keep the baseline CPU-only and image-only.
