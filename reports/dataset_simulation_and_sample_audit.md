# Dataset simulation and sample audit

**Status:** preliminary, training split only; 10 streamed records inspected. This is not a full M0 audit.

## Evidence and scope

- The MicroscopyGPT paper describes AtomVision convolution-based simulated STEM images built from JARVIS-DFT-2D and C2DB structures. It reports 256 × 256 pixels, a physical field of view of at least 2.5 × 2.5 nm (25 Å), a common (001) projection, projected atomic weights proportional to `Z^1.7`, and a normalized Gaussian PSF with characteristic width 0.5 Å. It also reports applying Gaussian noise, additional Gaussian blur, and intensity variations.
- The paper excerpt does not specify the exact Gaussian width convention, augmentation distributions/ranges, per-image intensity normalization, or exact pixel scale per record. Treat these as unresolved implementation details.
- The dataset was accessed through Hugging Face streaming with `split="train"`; only the first 10 examples were decoded. No official test data or local image cache was used. Dataset repository commit/revision was not pinned during this sample check.

## Observed sample

All 10 inspected images were 256 × 256 grayscale PNG (`PIL` mode `L`). The encoded intensity range varies in this sample:

| Index | Observed ID prefix | Min | Max | Distinct encoded values |
|---:|---|---:|---:|---:|
| 0 | MoSSe-de7ac5fc6945 | 1 | 246 | 245 |
| 1 | CuBr2Ca2S2-a47d85d61400 | 0 | 247 | 247 |
| 2 | NbCl2-89b4b6ddbab0 | 0 | 250 | 249 |
| 3 | Hf4I4S4-8bfbfea3fb65 | 0 | 46 | 46 |
| 4 | F2Ir2-cd09243378d6 | 1 | 245 | 245 |
| 5 | Cl2Hf2-048380adb48d | 0 | 249 | 250 |
| 6 | FeTe2-cbe6e1cec124 | 0 | 248 | 247 |
| 7 | S2Sb2-cb47aae74f4a | 0 | 245 | 245 |
| 8 | Te2Zr2-34bcb1b30929 | 0 | 248 | 247 |
| 9 | STeTi-be00293bffd6 | 0 | 246 | 246 |

These are 8-bit encoded values, not calibrated detector counts. The much lower maximum in record 3 may reflect a different intensity mapping, a genuinely dimmer rendered image, or another image-generation factor; this sample cannot distinguish these explanations. Do not use image values as absolute scattering cross sections without further evidence.

## Answer format observed

The ten sampled answers showed a consistent pattern: lattice lengths in Å on one line; three lattice angles in degrees on the next; then element symbols and fractional coordinates; finally a prose Miller-index statement. For example, the first record gives lengths `3.25 3.25 18.23`, angles `90 90 120`, and three element-coordinate rows, followed by `(0 0 1)`. The answer field needs parsing that separates structure rows from the Miller-index sentence. The question field includes a chemical formula, so it is excluded from image-only inference.

The sample did not verify the answer grammar for all records. It also did not establish that ID suffixes always encode orientation; treat that as a hypothesis to test against allowed metadata, not as an inference feature.

## Parser check on bounded sample

A parser was implemented from the observed format and checked on 50 streamed training records. All 50 parsed successfully. Their image modes and dimensions were all `L` and 256 × 256. Across those 50 images, minima ranged from 0 to 2 and maxima from 46 to 250. The parsed sample included atomic numbers 5 through 83 (not every integer in that interval). These results describe only the first 50 streamed rows, not the full dataset or a randomized representative sample.

The parser stores both element symbols and atomic numbers as structure labels. `species_count` is the number of distinct elements in a supplied cell; `atom_count` is its number of site rows. Neither count nor element identity is an image input. Element presence is planned as a separate multi-label output (one score per candidate element/atomic number). Per-column atomic-number prediction is deferred until periodic column detection and assignment have been validated. Neither output should be treated as certain when intensities are scaled, overlapping, or normalized.

## Interpretation and next audit work

**Established from paper:** the stated forward-model ingredients and nominal parameters above.

**Observed in sample:** grayscale 256 × 256 PNG encoding, range variation, and the answer pattern in these ten rows.

**Still unknown:** dataset revision, complete schema consistency, parse failure rate, pixel scale per sample, exact simulator code/version and Gaussian convention, details/ranges of image perturbations, saturation/nonlinear normalization across the full training split, and layer/space-group label reliability.

Next: pin the dataset revision; examine the AtomVision source and layer-group conventions; then extend M0 from this parser/sample check to training-wide structures, deterministic grouped splits, symmetry tolerance sensitivity, and documented failures. Avoid fetching all image payloads when the structural metadata can be audited independently.

## Sources

- Choudhary, *MicroscopyGPT: Generating Atomic-Structure Captions from Microscopy Images of 2D Materials with Vision-Language Transformers* (2025), [NIST-hosted paper PDF](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=960025), [ACS record](https://doi.org/10.1021/acs.jpclett.5c01257).
- [Hugging Face dataset repository](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem).
- [AtomVision repository](https://github.com/usnistgov/atomvision). The README documents a convolution renderer example; exact source revision and implementation parameters remain to be pinned and checked.
