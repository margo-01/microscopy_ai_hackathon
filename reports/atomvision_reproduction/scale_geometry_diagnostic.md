# AtomVision scale and alignment diagnosis

## Scope

This is a bounded **training-only** diagnostic on the first record in pinned dataset revision `0db756fb10712364f3f870e17dea2ae18442ee37`: MoSSe, supplied cell lengths `(3.25, 3.25, 18.23) Å`, angles `(90°, 90°, 120°)`. Its known structure was rendered with AtomVision over a scale grid. Scale/pose were chosen from detected peak positions only; no pixel intensities were used to select the alignment. This is calibration work on a known development example, not an image-only test.

## Findings

For a 256-pixel image, AtomVision's `view_size = px_scale * (output_size - 1)` means a 25 Å field requires about `0.0980 Å/pixel` or larger.

| Scale | Implied FOV | Target peaks | Simulated peaks | Matched | Geometry F1 |
|---:|---:|---:|---:|---:|---:|
| 0.050 Å/pixel | 12.75 Å | 15 | 14 | 13 | 0.897 |
| 0.085 Å/pixel | 21.68 Å | 15 | 60 | 15 | 0.400 |
| 0.100 Å/pixel | 25.50 Å | 15 | 90 | 15 | 0.286 |

The best scale in the tested grid is 0.050 Å/pixel. At scales approaching the paper's stated minimum FOV, the simulation places many more detected columns in the same 256 × 256 frame than the target contains. Although all target points can find a nearby simulated point at some larger scales, there are many unmatched simulated points, so precision and F1 decrease. The figure shows these extra positions explicitly.

This gives direct evidence of a **real scale/FOV inconsistency** between this dataset example and the paper's stated `≥25 Å` image area. It does not identify whether the paper description, image-generation path, or structure/cell convention is responsible. We should not force 25 Å as a calibration constraint: it makes the known training example's column geometry much worse.

## What looks like an artifact

- The clean, repeated AtomVision peaks are expected from its projected convolution renderer. The target images additionally contain noise, blur and intensity variation; the audited `STEMConv` call does not add these dataset-specific augmentations.
- The polygon-shaped support in the earlier `comparisons.png` is the valid-overlap mask after rotating a render without wrapping the exposed edges. It is a visualization of the comparison support, not a polygon in the raw AtomVision output.
- Poor patterns in the end-to-end test examples are confounded with candidate coverage: the internal library had no species-compatible framework candidate in the prior six-image check. A wrong cell or motif cannot be repaired by better image registration.

## Reproduce

```bash
PYTHONPATH=.:src MPLCONFIGDIR=cache/matplotlib \
  .venv/bin/python scripts/diagnose_atomvision_scale.py
```

The script streams one training image and its paired structure, and saves:

- `scale_geometry_diagnostic.png` — target peaks, aligned simulated peak positions at three scales, F1 versus scale, and detected-column count versus scale.
- `scale_geometry_diagnostic.json` — full per-scale geometry/field-of-view records.

## Interpretation and next step

The scale chosen by geometric agreement is not the same as the field of view stated in the paper. For this known training example, the lattice positions align well at 12.75 Å FOV; a 25.5 Å FOV overfills the target with simulated columns. The old pixel-fit scale should therefore be described as an empirical image-to-lattice fit, not as an independently measured physical calibration.

Next, repeat this **same geometry-only scale check over a small, predefined set of training structures with distinct lattice types**, and compare its fitted scale and residuals with any recoverable dataset-generation code/settings. Separately, show raw renders without the overlap polygon and keep matched-overlap masks in residual-only panels. Do not narrow the allowed scale range to 25 Å until the dataset-specific scale is verified.

## Generator parameters supplied by the project user

The actual test-image generation parameters have now been supplied: `power_factor = 1.7`, `output_size = [256, 256]`, `px_scale = 0.05 Å/pixel`, and `cell_size = 50 Å`. This resolves the scale choice for reconstruction: use 0.05 Å/pixel, which gives `0.05 × (256 − 1) = 12.75 Å` in AtomVision's coordinate convention. The paper's stated minimum of 25 Å is therefore not the setting used for these images; it should not be imposed on the renderer.

In the JARVIS AtomVision example workflow, `cell_size` controls an upstream square crop of the atomic structure, while `px_scale` controls the rendered image window. It is not an additional image-FOV setting. On the MoSSe training example, rendering the primitive structure directly versus after a JARVIS-style 50 Å crop produced correlation 0.999 and NRMSE 0.036 after pose registration (overlap fraction 0.779). The crop mainly changes origin/orientation and does not explain the earlier apparent over-density. The reconstruction renderer therefore uses the compact direct-cell input with the fixed scale.

The code now also passes `power_factor=1.7` explicitly. The remaining simulator-fidelity questions are the exact crop/orientation and augmentation sequence, including noise, blur, intensity scaling and clipping; these can explain residual appearance differences even with the correct field of view. The scale sweep above remains useful as a historical diagnostic, but its interpretation that physical calibration is unresolved is superseded by the supplied generator settings.
