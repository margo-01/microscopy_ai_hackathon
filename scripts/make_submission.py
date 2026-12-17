"""Predict a structure for every test image and write JARVIS-Leaderboard AtomGen files.

Usage, from the repository root:
    python scripts/make_submission.py                       # official test split
    python scripts/make_submission.py --limit 5             # quick check
    python scripts/make_submission.py --split validation    # score on our validation rows

Inputs per image: the STEM image and its element set (all elements present, no
stoichiometry), read from the answer's site rows before inference; nothing else
from the answer reaches the model. The answer is used afterwards only to write
the ``target`` column. Runs are resumable: finished ids in
``<output>/predictions.jsonl`` are skipped.

Writes to ``--output`` (default submissions/symmetrystem):
  * predictions.jsonl: one record per image with status, chosen structure and
    the top-3 guesses (the leaderboard takes one structure; the rest are kept
    for the report);
  * AI-AtomGen-stem-c2db-test-rmse.csv.zip and the six lattice-parameter
    AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip files, each a
    zipped CSV ``id,target,prediction`` in the format of the MicroscopyGPT
    contribution (POSCAR strings with literal \\n separators);
  * summary.json: counts and, where targets exist, lattice MAE and a
    StructureMatcher check.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from symmetrystem.parsing import parse_structure_answer
from symmetrystem.reconstruction import INTERNAL_TRAIN_SOURCE, reconstruct_image

DATASET = "knc6/microscopygpt-c2db-stem"
REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
SPLIT_MANIFEST = Path("reports/splits/train_validation_seed42.json")
PREFIX = "AI-AtomGen-stem"
SUFFIX = "c2db-test"
PARAMETERS = ("a", "b", "c", "alpha", "beta", "gamma")
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)


def lattice_matrix(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """a along x, b in the xy plane, c completing the cell (the target files' convention)."""
    al, be, ga = np.radians([alpha, beta, gamma])
    bx, by = b * np.cos(ga), b * np.sin(ga)
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([[a, 0.0, 0.0], [bx, by, 0.0], [cx, cy, cz]])


def _number(value: float, digits: int) -> str:
    """Python's repr of the rounded float, as in the benchmark file (3.73, 0.0, -0.0, 2.98779)."""
    return str(round(float(value), digits))


def canonical_poscar(poscar: str) -> str:
    """Rewrite a POSCAR string in the benchmark's number format (lattice to 5, coordinates to 3 places)."""
    lines = poscar.split("\\n")
    for index in (2, 3, 4):
        lines[index] = " ".join(_number(v, 5) for v in lines[index].split())
    for index in range(8, len(lines)):
        parts = lines[index].split()
        if len(parts) == 4:
            lines[index] = " ".join(_number(v, 3) for v in parts[:3]) + f" {parts[3]}"
    return "\\n".join(lines)


def poscar_string(lattice_parameters: tuple[float, ...], species: list[str], fractional: np.ndarray) -> str:
    """POSCAR text in the leaderboard's style: species grouped in order of first appearance."""
    matrix = lattice_matrix(*lattice_parameters)
    order = list(dict.fromkeys(species))
    lines = ["System", "1.0"]
    lines += [" ".join(_number(v, 5) for v in row) for row in matrix]
    lines.append(" ".join(order) + " ")
    lines.append(" ".join(str(species.count(element)) for element in order) + " ")
    lines.append("direct")
    for element in order:
        for symbol, coords in zip(species, fractional):
            if symbol == element:
                lines.append(" ".join(_number(v, 3) for v in coords) + f" {element}")
    return "\\n".join(lines) + "\\n"


def structure_parameters(structure: Structure) -> tuple[float, ...]:
    lattice = structure.lattice
    return (lattice.a, lattice.b, lattice.c, lattice.alpha, lattice.beta, lattice.gamma)


def structure_poscar(structure: Structure) -> str:
    """Re-express the structure in the a-along-x frame, then write it."""
    parameters = structure_parameters(structure)
    species = [site.specie.symbol for site in structure]
    return poscar_string(parameters, species, np.asarray(structure.frac_coords))


def answer_structure(answer: str) -> tuple[tuple[float, ...], list[str], np.ndarray]:
    parsed = parse_structure_answer(answer)
    parameters = (*parsed.lattice_lengths_angstrom, *parsed.lattice_angles_deg)
    return parameters, list(parsed.species), np.asarray(parsed.fractional_coordinates, dtype=float)


# Training answers use primitive cells (97.5% of a 400-structure sample), put the
# layer at z = 0.5 with c = layer thickness + 15.0 Å (median 15.00, IQR
# 14.82-15.24 over 2,516 training structures) and write hexagonal cells with
# gamma = 120, not 60. External library structures and strained supercells
# follow other conventions, so predictions are rewritten to this one.
VACUUM_ANGSTROM = 15.0
SNAP_DEGREES = 2.0


def submission_cell(structure: Structure) -> Structure:
    """The predicted structure in the dataset's cell convention.

    In plane: the primitive cell, Gauss-reduced and written with gamma >= 90
    (right-handed). Out of plane: c = thickness + 15 Å along z, layer centred at
    z = 0.5 (unwrapped at the largest gap in z first).
    """
    primitive = structure.get_primitive_structure(tolerance=0.05)
    if len(primitive) < len(structure):
        structure = primitive
    matrix = np.asarray(structure.lattice.matrix, dtype=float)
    normal_row = int(np.argmax(np.abs(matrix[:, 2])))
    in_plane = [matrix[i] for i in range(3) if i != normal_row]
    u, v = (np.asarray(vector[:2], dtype=float) for vector in in_plane)
    # Lagrange-Gauss reduction of the in-plane pair, only when it is not reduced
    # already: a reduced cell keeps the predicted a/b order, which for library
    # frameworks from the training split is the dataset's own.
    if abs(float(u @ v)) > 0.5 * min(float(u @ u), float(v @ v)) + 1e-6:
        if u @ u > v @ v:
            u, v = v, u
        for _ in range(100):
            m = round(float(u @ v) / float(u @ u))
            v = v - m * u
            if v @ v >= u @ u:
                break
            u, v = v, u
    if u[0] * v[1] - u[1] * v[0] < 0:
        v = -v if abs(float(u @ v)) < 0.02 * float(np.sqrt((u @ u) * (v @ v))) else v
        if u[0] * v[1] - u[1] * v[0] < 0:
            u, v = v, u
    cosine = float(u @ v) / float(np.sqrt((u @ u) * (v @ v)))
    if cosine > 0.02 and abs(float(np.linalg.norm(v - u)) - float(np.linalg.norm(v))) < 0.02 * float(
        np.linalg.norm(v)
    ):
        v = v - u  # a 60-degree hexagonal cell written as the 120-degree one
    basis = np.vstack((u, v))

    cart = np.asarray(structure.cart_coords, dtype=float)
    frac_xy = np.mod(np.linalg.solve(basis.T, cart[:, :2].T).T, 1.0)
    # Height along the layer normal, unwrapped at the largest gap.
    normal = np.cross(*in_plane)
    normal = normal / np.linalg.norm(normal)
    period = abs(float(matrix[normal_row] @ normal))
    height = np.mod(cart @ normal, period)
    order = np.sort(height)
    gaps = np.diff(np.concatenate([order, [order[0] + period]]))
    start = order[(int(np.argmax(gaps)) + 1) % len(order)]
    height = np.mod(height - start, period)
    thickness = float(height.max() - height.min())
    c = thickness + VACUUM_ANGSTROM
    frac_z = 0.5 + (height - (height.max() + height.min()) / 2.0) / c

    a, b = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    gamma = float(np.degrees(np.arccos(np.clip(u @ v / (a * b), -1.0, 1.0))))
    # The measured lattice carries ~0.1-1 degree of noise; dataset cells are
    # exactly rectangular or hexagonal (90 or 120 degrees, a = b when hexagonal).
    if abs(gamma - 90.0) < SNAP_DEGREES:
        gamma = 90.0
    elif abs(gamma - 120.0) < SNAP_DEGREES and abs(a - b) < 0.02 * max(a, b):
        gamma, a, b = 120.0, (a + b) / 2.0, (a + b) / 2.0
    lattice = Lattice.from_parameters(a, b, c, 90.0, 90.0, gamma)
    frac = np.column_stack((np.mod(np.round(frac_xy, 3), 1.0), frac_z))
    return Structure(lattice, [site.specie for site in structure], frac)


def choose_structure(result: dict) -> tuple[Structure | None, list[dict]]:
    """The structure to submit and the top-3 guesses.

    Accepted or ambiguous: the decision's top structure. Unknown: the best
    ranked render anyway, because every test image needs a prediction.
    """
    decision = result["decision"]
    guesses = [
        {"formula": g["formula"], "space_group": g["space_group"], "passes": g["passes_acceptance_rules"]}
        for g in decision.get("top_guesses") or []
    ]
    payload = decision.get("predicted_structure")
    if payload is None and decision.get("top_guesses"):
        payload = decision["top_guesses"][0]["predicted_structure"]
    if payload is None:
        for item in result.get("ranked_candidates") or []:
            if item.get("predicted_structure"):
                payload = item["predicted_structure"]
                break
    return (None if payload is None else Structure.from_dict(payload)), guesses


def fallback_structure(elements: list[str]) -> Structure:
    """Last resort when nothing was ranked: one atom of each element on a 3.5 Å square cell."""
    count = len(elements)
    coords = [[(i + 0.5) / count, (i + 0.5) / count, 0.5] for i in range(count)]
    return Structure(Lattice.from_parameters(3.5, 3.5, 18.0, 90, 90, 90), elements, coords)


def folder_rows(folder: Path, limit: int | None):
    """Exported <split>_row_NNNN.png files with their answers (offline checks)."""
    from PIL import Image

    for path in sorted(folder.glob("*_row_*.png"))[:limit]:
        answer = path.with_name(path.stem + "_answer.txt").read_text(encoding="utf-8")
        yield path.stem, np.asarray(Image.open(path)), answer


def rows(split: str, limit: int | None):
    from datasets import load_dataset

    if split == "test":
        stream = load_dataset(DATASET, split="test", streaming=True, revision=REVISION)
        wanted = None
    else:
        manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
        stream = load_dataset(DATASET, split="train", streaming=True, revision=manifest["revision"])
        wanted = set(manifest["validation_ids"])
    produced = 0
    for row in stream.select_columns(["id", "image", "answer"]):
        if wanted is not None and str(row["id"]) not in wanted:
            continue
        yield str(row["id"]), np.asarray(row["image"]), str(row["answer"])
        produced += 1
        if limit is not None and produced >= limit:
            return


def write_leaderboard_files(records: list[dict], output: Path) -> None:
    files = {f"{PREFIX}-{SUFFIX}-rmse.csv": ("target_poscar", "prediction_poscar")}
    for name in PARAMETERS:
        files[f"{PREFIX}_{name}-{SUFFIX}-mae.csv"] = (f"target_{name}", f"prediction_{name}")
    for filename, (target_key, prediction_key) in files.items():
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["id", "target", "prediction"])
        for record in records:
            target = record[target_key]
            prediction = record[prediction_key]
            if isinstance(target, str):
                target, prediction = canonical_poscar(target), canonical_poscar(prediction)
            if isinstance(target, float):
                target, prediction = round(target, 2), round(prediction, 2)
            writer.writerow([record["id"], target, prediction])
        with zipfile.ZipFile(output / f"{filename}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(filename, buffer.getvalue())


def _sites(poscar: str) -> tuple[list[str], list[list[float]]]:
    species, coords = [], []
    for line in poscar.split("\\n")[8:]:
        parts = line.split()
        if len(parts) == 4:
            coords.append([float(v) for v in parts[:3]])
            species.append(parts[3])
    return species, coords


def write_metadata(output: Path, seconds: float) -> None:
    """metadata.json for the leaderboard contribution folder; fields marked FILL IN are the team's."""
    files = [f"{PREFIX}-{SUFFIX}-rmse.csv.zip"] + [f"{PREFIX}_{n}-{SUFFIX}-mae.csv.zip" for n in PARAMETERS]
    path = output / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "model_name": "SymmetrySTEM",
        "project_url": "FILL IN",
        "date_submitted": time.strftime("%m-%d-%Y"),
        "author_email": "FILL IN",
        "database_version": "10-26-2026",
        "team_name": "FILL IN",
        "language": "python",
        "os": "linux/macos",
        "software_used": "numpy,scipy,scikit-image,scikit-learn,spglib,pymatgen,atomvision,jarvis-tools",
        "hardware_used": "CPU",
        "git_url": ["FILL IN"],
    }
    metadata["time_taken_seconds"] = {name: str(round(seconds)) for name in files}
    path.write_text(json.dumps(metadata, indent=4) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--folder", type=Path, default=None, help="exported PNGs instead of the dataset")
    parser.add_argument(
        "--library",
        choices=("all", "train-only"),
        default="all",
        help="all: training structures plus JARVIS-DFT-2D and 2DMatPedia; train-only: training split only",
    )
    parser.add_argument(
        "--rewrite-only",
        action="store_true",
        help="no inference: re-apply the cell convention to predictions.jsonl and rewrite the files",
    )
    args = parser.parse_args()
    output = args.output or Path("submissions") / ("symmetrystem" if args.split == "test" else "symmetrystem_validation")
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "predictions.jsonl"
    done = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = record

    if args.rewrite_only:
        for record in done.values():
            old = Structure(
                lattice_matrix(*(record[f"prediction_{n}"] for n in PARAMETERS)),
                *_sites(record["prediction_poscar"]),
            )
            structure = submission_cell(old)
            record["prediction_poscar"] = structure_poscar(structure)
            for name, value in zip(PARAMETERS, structure_parameters(structure)):
                record[f"prediction_{name}"] = float(value)
        log_path.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")

    with log_path.open("a", encoding="utf-8") as log:
        if args.rewrite_only:
            source = iter(())
        elif args.folder:
            source = folder_rows(args.folder, args.limit)
        else:
            source = rows(args.split, args.limit)
        for identifier, image, answer in source:
            if identifier in done:
                continue
            target_parameters, target_species, target_fractional = answer_structure(answer)
            elements = sorted(set(target_species))  # the element set only, never the counts
            started = time.perf_counter()
            status, guesses, error = "error", [], None
            try:
                result = reconstruct_image(
                    image,
                    elements,
                    library_sources=None if args.library == "all" else (INTERNAL_TRAIN_SOURCE,),
                )
                structure, guesses = choose_structure(result)
                status = result["decision"]["status"]
            except Exception as exc:  # noqa: BLE001 - a failed image must still get a prediction
                structure, error = None, f"{type(exc).__name__}: {exc}"
            if structure is None:
                structure = fallback_structure(elements)
                status = status if error else "no_candidate"
            structure = submission_cell(structure)
            predicted_parameters = structure_parameters(structure)
            record = {
                "id": identifier,
                "status": status,
                "error": error,
                "seconds": round(time.perf_counter() - started, 2),
                "predicted_formula": structure.composition.reduced_formula,
                "top_guesses": guesses,
                "target_poscar": poscar_string(target_parameters, target_species, target_fractional),
                "prediction_poscar": structure_poscar(structure),
                **{f"target_{n}": float(v) for n, v in zip(PARAMETERS, target_parameters)},
                **{f"prediction_{n}": float(v) for n, v in zip(PARAMETERS, predicted_parameters)},
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            done[identifier] = record
            print(f"{len(done):4d} {identifier} {status} {record['predicted_formula']} {record['seconds']}s", flush=True)

    records = list(done.values())
    write_leaderboard_files(records, output)
    summary = {"images": len(records), "status_counts": {}}
    for record in records:
        summary["status_counts"][record["status"]] = summary["status_counts"].get(record["status"], 0) + 1
    matched = []
    for record in records:
        target = Structure(
            lattice_matrix(*(record[f"target_{n}"] for n in PARAMETERS)), *_sites(record["target_poscar"])
        )
        predicted = Structure(
            lattice_matrix(*(record[f"prediction_{n}"] for n in PARAMETERS)), *_sites(record["prediction_poscar"])
        )
        matched.append(bool(MATCHER.fit(target, predicted)))
    summary["structure_matches_target"] = int(sum(matched))
    for name in PARAMETERS:
        summary[f"mae_{name}"] = float(np.mean([abs(r[f"target_{name}"] - r[f"prediction_{name}"]) for r in records]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_metadata(output, sum(record["seconds"] for record in records))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
