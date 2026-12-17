"""Show how much one element contributes to a STEM image.

Usage, from the repository root:
    python scripts/demo_invisible_atoms.py data_exports/test_examples/test_row_0009.png \\
        data_exports/test_examples/test_row_0009_answer.txt --remove H --figure demo_hydrogen.png

Renders the answer's structure with the challenge simulator (AtomVision STEMConv,
0.05 Å/pixel, Z^1.7), and the atoms of ``--remove`` alone on the same intensity
scale, and prints, per projected column, the share of its Z^1.7 weight that the
element carries. The figure shows the input, the full simulation, the element
alone at the same scale, and the element alone brightened until visible.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict_image import load_image
from pymatgen.core import Element

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.reconstruction import PIXEL_SCALES_ANGSTROM_PER_PIXEL, _render_candidate
from symmetrystem.structural_library import parsed_to_pymatgen

POWER = 1.7


def column_table(structure, element: str) -> list[tuple[str, float]]:
    """Projected columns (atoms sharing x, y) with the element's share of the Z^1.7 weight."""
    columns: dict[tuple[float, float], list[str]] = defaultdict(list)
    for site in structure:
        x, y = (round(float(v) % 1.0, 2) % 1.0 for v in site.frac_coords[:2])
        columns[(x, y)].append(site.specie.symbol)
    rows = []
    for (x, y), symbols in sorted(columns.items()):
        weight = sum(Element(s).Z ** POWER for s in symbols)
        share = sum(Element(s).Z ** POWER for s in symbols if s == element) / weight
        label = "+".join(sorted(symbols, key=lambda s: -Element(s).Z))
        rows.append((f"({x:.2f}, {y:.2f}) {label}", share))
    return rows


def element_contribution(image: np.ndarray, structure, element: str):
    """Full render, the element's atoms alone (same scale), and summary lines."""
    only = structure.copy()
    only.remove_species([e for e in {site.specie.symbol for site in structure} if e != element])
    scale = PIXEL_SCALES_ANGSTROM_PER_PIXEL[0]
    full, _, _ = _render_candidate({"full_structure": structure.as_dict()}, scale, image.shape)
    # The simulator is a sum over elements, so the element's own render is its
    # whole contribution. (Rendering the structure without it is not a clean
    # comparison: the renderer centres the field on the atoms, so removing atoms
    # shifts every column by a fraction of a pixel.)
    part, _, _ = _render_candidate({"full_structure": only.as_dict()}, scale, image.shape)
    share = float(np.max(part)) / float(np.max(full))
    lines = [
        f"{structure.composition.reduced_formula}: what {element} adds to the simulated image",
        f"Brightest {element} signal: {100 * share:.2f}% of the brightest pixel",
        f"Share of each projected column's Z^{POWER} weight carried by {element}:",
    ]
    lines += [f"  {label:<28} {100 * value:5.2f}%" for label, value in column_table(structure, element)]
    return full, part, share, lines


def make_figure(image: np.ndarray, structure, element: str, full, part, share: float, lines: list[str]):
    import matplotlib.pyplot as plt

    peak = float(np.max(full))
    figure, axes = plt.subplots(1, 4, figsize=(20, 5.6), constrained_layout=True)
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input image")
    axes[1].imshow(full, cmap="gray", vmin=0, vmax=peak)
    axes[1].set_title(f"Simulated {structure.composition.reduced_formula}")
    axes[2].imshow(part, cmap="gray", vmin=0, vmax=peak)
    axes[2].set_title(f"{element} atoms alone, same scale ({100 * share:.2f}%)")
    axes[3].axis("off")
    axes[3].text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10)
    for axis in axes[:3]:
        axis.set_xticks([])
        axis.set_yticks([])
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("answer", type=Path, help="answer text with the true structure")
    parser.add_argument("--remove", default="H", help="element to leave out (default H)")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()

    image = load_image(args.image)
    structure = parsed_to_pymatgen(parse_structure_answer(args.answer.read_text(encoding="utf-8")))
    full, part, share, lines = element_contribution(image, structure, args.remove)
    print("\n".join(lines))
    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure = make_figure(image, structure, args.remove, full, part, share, lines)
        figure.savefig(args.figure, dpi=130)
        plt.close(figure)
        print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
