"""Predict the crystal structure of one STEM image, for a quick run or a demo.

Usage, from the repository root:
    python scripts/predict_image.py data_exports/test_examples/test_row_0007.png --elements Au Cl O
    python scripts/predict_image.py image.png --elements Mo S --figure result.png --cif result.cif
    python scripts/predict_image.py image.png --possible-elements Mo W S Se Te
    python scripts/predict_image.py image.png            # no elements: three low-confidence guesses

The image must be a 256 x 256 HAADF-STEM image at 0.05 Å/pixel (the challenge's
settings). ``--elements`` lists every element present, without counts (the
normal mode); ``--possible-elements`` lists candidates that may not all be
present. Prints the decision and the top guesses, and optionally writes the top
structure as a CIF and a figure: the input with its detected columns, the
simulated image of the prediction, and the ranking.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_submission import choose_structure, submission_cell
from pymatgen.core import Structure

from symmetrystem.reconstruction import (
    PIXEL_SCALES_ANGSTROM_PER_PIXEL,
    _detect_columns_with_threshold_fallback,
    _render_candidate,
    reconstruct_image,
)


def load_image(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path))
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    return image


def describe(result: dict) -> list[str]:
    decision = result["decision"]
    lines = [f"Decision: {decision['status']}"]
    lattice = (result.get("substitution") or {}).get("image_lattice")
    if lattice:
        lines.append(
            f"Visible column repeat: {lattice['a_angstrom']:.2f} Å x {lattice['b_angstrom']:.2f} Å, "
            f"{lattice['gamma_degree']:.1f}°"
        )
    guesses = decision.get("top_guesses") or []
    if decision["status"] == "accepted":
        source = guesses[0].get("framework_formula")
        note = f", from the {source} framework" if source and source != guesses[0]["formula"] else ""
        lines.append(f"Structure: {guesses[0]['formula']} (space group {guesses[0]['space_group']}{note})")
    elif guesses:
        label = "Top guesses (low confidence)" if decision.get("guesses_are_low_confidence") else "Top guesses"
        lines.append(f"{label}:")
        for rank, guess in enumerate(guesses, 1):
            source = guess.get("framework_formula")
            note = f", from the {source} framework" if source and source != guess["formula"] else ""
            lines.append(f"  {rank}. {guess['formula']} (space group {guess['space_group']}{note})")
    for reason in decision.get("reasons_for_unknown") or []:
        lines.append(f"  reason: {reason}")
    return lines


def make_figure(image: np.ndarray, structure: Structure, lines: list[str]):
    """Input with detected columns, the simulated prediction, and the printed summary."""
    import matplotlib.pyplot as plt

    columns, _ = _detect_columns_with_threshold_fallback(image.astype(np.float64))
    render, _, _ = _render_candidate(
        {"full_structure": structure.as_dict()}, PIXEL_SCALES_ANGSTROM_PER_PIXEL[0], image.shape
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.8), constrained_layout=True)
    axes[0].imshow(image, cmap="gray")
    centres = np.asarray(columns.detected_centers_pixel)
    if len(centres):
        axes[0].scatter(centres[:, 1], centres[:, 0], s=14, facecolors="none", edgecolors="#ff6b35", linewidths=1)
    axes[0].set_title("Input image and detected columns")
    axes[1].imshow(render, cmap="gray")
    axes[1].set_title(f"Simulated image of {structure.composition.reduced_formula}")
    for axis in axes[:2]:
        axis.set_xticks([])
        axis.set_yticks([])
    axes[2].axis("off")
    axes[2].text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10, wrap=True)
    return figure


def save_figure(path: Path, image: np.ndarray, structure: Structure, lines: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = make_figure(image, structure, lines)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def predict(image: np.ndarray, elements: list[str] | None, *, possible: bool = False):
    """Run the pipeline; return the result, the submitted structure (or None) and summary lines."""
    started = time.perf_counter()
    result = reconstruct_image(image, elements, require_all_pool_elements=not possible)
    seconds = time.perf_counter() - started
    lines = describe(result)
    structure, _ = choose_structure(result)
    if structure is not None:
        structure = submission_cell(structure)
        cell = structure.lattice
        lines.append(
            f"Predicted cell ({structure.composition.reduced_formula}): a = {cell.a:.2f} Å, "
            f"b = {cell.b:.2f} Å, c = {cell.c:.2f} Å, gamma = {cell.gamma:.0f}°, {len(structure)} atoms"
        )
    lines.append(f"Time: {seconds:.1f} s")
    return result, structure, lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--elements", nargs="+", help="every element present (no counts)")
    group.add_argument("--possible-elements", nargs="+", help="elements that may be present")
    parser.add_argument("--cif", type=Path, help="write the top structure as a CIF")
    parser.add_argument("--figure", type=Path, help="write a summary figure (PNG)")
    args = parser.parse_args()

    image = load_image(args.image)
    pool = args.elements or args.possible_elements
    _, structure, lines = predict(image, pool, possible=args.possible_elements is not None)
    print("\n".join(lines))
    if structure is None:
        print("No candidate structure could be built for this image.")
        return
    if args.cif:
        structure.to(filename=str(args.cif))
        print(f"Wrote {args.cif}")
    if args.figure:
        save_figure(args.figure, image, structure, lines)
        print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
