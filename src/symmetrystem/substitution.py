"""Element substitution into library frameworks, fitted to the image's lattice.

Coordinates: image points are (x, y) in Å with x = column × scale and
y = row × scale. A framework's in-plane frame has e1 along lattice vector a and
e2 perpendicular to it inside the layer plane (lattice rows 0 and 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from numpy.typing import NDArray
from pymatgen.core import Composition, Element, Lattice, Structure
from scipy.spatial import cKDTree

from symmetrystem.pics import merge_periodic_points

LATTICE_MATCH_TOLERANCE_ANGSTROM = 0.25
LATTICE_MIN_SUPPORT = 0.85
LATTICE_MAX_VECTOR_ANGSTROM = 10.0
MAX_PRINCIPAL_STRAIN = 0.20
# Detection rate of true columns on 40 validation images, by Z^1.7 weight relative
# to the brightest column: <0.10: 0%; 0.10-0.20: about 25%; 0.20-0.60: 60-90%;
# >=0.60: 100%. Columns at or above the required weight must be detected; those
# between the two weights may be (a match counts, a miss is not held against the
# candidate); fainter ones are ignored.
VISIBLE_COLUMN_RELATIVE_WEIGHT = 0.10
REQUIRED_COLUMN_RELATIVE_WEIGHT = 0.60
COLUMN_MATCH_TOLERANCE_ANGSTROM = 0.30


# --------------------------------------------------------------------- lattice


def gauss_reduce(basis: NDArray[np.floating]) -> NDArray[np.float64]:
    """Lagrange–Gauss reduction of a 2D basis (rows are vectors). Returns shortest pair."""
    u, v = (np.asarray(vector, dtype=np.float64) for vector in basis)
    if u @ u > v @ v:
        u, v = v, u
    for _ in range(100):
        m = round(float(u @ v) / float(u @ u))
        v = v - m * u
        if v @ v >= u @ u:
            break
        u, v = v, u
    if u @ v < 0:
        v = -v
    return np.vstack((u, v))


def measure_translation_lattice(
    points_angstrom: NDArray[np.floating],
    field_angstrom: float,
    *,
    tolerance: float = LATTICE_MATCH_TOLERANCE_ANGSTROM,
    min_support: float = LATTICE_MIN_SUPPORT,
) -> NDArray[np.float64] | None:
    """Translation lattice of the columns; retries once with looser settings.

    See ``_measure_translation_lattice``. If the strict pass finds no lattice
    (large or complex cells give few supporting columns), a second pass uses a
    0.35 Å tolerance and 70% support.
    """
    basis = _measure_translation_lattice(
        points_angstrom, field_angstrom, tolerance=tolerance, min_support=min_support
    )
    if basis is None:
        basis = _measure_translation_lattice(
            points_angstrom, field_angstrom, tolerance=max(tolerance, 0.35), min_support=0.7
        )
    return basis


def _measure_translation_lattice(
    points_angstrom: NDArray[np.floating],
    field_angstrom: float,
    *,
    tolerance: float,
    min_support: float,
) -> NDArray[np.float64] | None:
    """Find the 2D lattice that maps the detected columns onto themselves.

    ``points_angstrom`` has shape (N, 2). A difference vector t is a lattice
    translation when at least ``min_support`` of the columns whose image x + t
    stays inside the field have a column within ``tolerance`` of x + t. The two
    shortest non-collinear translations are refined by least squares over all
    column pairs they explain. Returns a reduced basis (rows, Å) or None.
    """
    points = np.asarray(points_angstrom, dtype=np.float64)
    # Maxima on the frame edge are clipped peaks with unreliable positions.
    away_from_edge = np.all(
        (points > 2 * tolerance) & (points < field_angstrom - 2 * tolerance), axis=1
    )
    points = points[away_from_edge]
    if len(points) < 4:
        return None
    tree = cKDTree(points)
    differences = (points[None, :, :] - points[:, None, :]).reshape(-1, 2)
    lengths = np.linalg.norm(differences, axis=1)
    keep = (lengths > 2 * tolerance) & (lengths < LATTICE_MAX_VECTOR_ANGSTROM)
    keep &= (differences[:, 1] > tolerance / 2) | (
        (np.abs(differences[:, 1]) <= tolerance / 2) & (differences[:, 0] > 0)
    )
    candidates = differences[keep]
    if not len(candidates):
        return None
    # Cluster near-identical difference vectors and use each cluster's mean,
    # shortest first; the mean is more precise than any single pair.
    order = np.argsort(np.linalg.norm(candidates, axis=1))
    clusters: list[list[NDArray[np.float64]]] = []
    for vector in candidates[order]:
        for members in clusters:
            if np.linalg.norm(vector - members[0]) <= tolerance:
                members.append(vector)
                break
        else:
            clusters.append([vector])
    representatives = sorted(
        (np.mean(members, axis=0) for members in clusters), key=lambda v: float(np.linalg.norm(v))
    )

    def support(vector: NDArray[np.float64]) -> float:
        shifted = points + vector
        inside = np.all((shifted > tolerance) & (shifted < field_angstrom - tolerance), axis=1)
        if inside.sum() < 3:
            return 0.0
        distance, _ = tree.query(shifted[inside])
        return float(np.mean(distance < tolerance))

    accepted = [vector for vector in representatives if support(vector) >= min_support]
    if not accepted:
        return None
    first = accepted[0]
    second = None
    for vector in accepted[1:]:
        sine = abs(first[0] * vector[1] - first[1] * vector[0]) / (
            np.linalg.norm(first) * np.linalg.norm(vector)
        )
        if sine > np.sin(np.radians(20)):
            second = vector
            break
    if second is None:
        return None
    basis = gauss_reduce(np.vstack((first, second)))
    return _refine_basis(points, basis, tolerance)


def _refine_basis(
    points: NDArray[np.float64], basis: NDArray[np.float64], tolerance: float
) -> NDArray[np.float64]:
    """Least-squares refinement of a lattice basis from all explained column pairs."""
    differences = (points[None, :, :] - points[:, None, :]).reshape(-1, 2)
    coefficients = differences @ np.linalg.inv(basis)
    integers = np.round(coefficients)
    residual = np.linalg.norm((coefficients - integers) @ basis, axis=1)
    use = (residual < tolerance) & (np.abs(integers).max(axis=1) <= 4) & (
        np.abs(integers).sum(axis=1) > 0
    )
    if use.sum() < 4:
        return basis
    refined, *_ = np.linalg.lstsq(integers[use], differences[use], rcond=None)
    return gauss_reduce(refined)


def lattice_parameters(basis: NDArray[np.floating]) -> tuple[float, float, float]:
    """Lengths a, b (Å) and angle γ (degrees) of a 2D basis given as rows."""
    a, b = np.linalg.norm(basis, axis=1)
    gamma = np.degrees(np.arccos(np.clip(basis[0] @ basis[1] / (a * b), -1, 1)))
    return float(a), float(b), float(gamma)


# ------------------------------------------------------------- framework cell


@dataclass(frozen=True)
class InPlaneFrame:
    """Orthonormal layer frame (e1, e2, normal) and the 2D cell basis in it (rows, Å)."""

    e1: NDArray[np.float64]
    e2: NDArray[np.float64]
    normal: NDArray[np.float64]
    basis: NDArray[np.float64]


def in_plane_frame(lattice_matrix: NDArray[np.floating]) -> InPlaneFrame:
    """Frame of the plane spanned by lattice rows 0 and 1; the beam is along its normal."""
    lattice = np.asarray(lattice_matrix, dtype=np.float64)
    normal = np.cross(lattice[0], lattice[1])
    normal /= np.linalg.norm(normal)
    e1 = lattice[0] / np.linalg.norm(lattice[0])
    e2 = np.cross(normal, e1)
    basis = np.asarray([[lattice[0] @ e1, lattice[0] @ e2], [lattice[1] @ e1, lattice[1] @ e2]])
    return InPlaneFrame(e1, e2, normal, basis)


def projected_cell_columns(
    structure: Structure,
    *,
    merge_tolerance_angstrom: float = 0.1,
) -> tuple[NDArray[np.float64], list[dict[str, int]], NDArray[np.float64]]:
    """Projected columns of one cell: fractional xy (M, 2), element counts per column, basis (2, 2).

    Sites closer than the merge tolerance in projection form one column.
    """
    frame = in_plane_frame(structure.lattice.matrix)
    cartesian = structure.cart_coords
    in_plane = np.column_stack((cartesian @ frame.e1, cartesian @ frame.e2))
    fractional = np.mod(in_plane @ np.linalg.inv(frame.basis), 1.0)
    labels = merge_periodic_points(fractional, frame.basis, merge_tolerance_angstrom)
    symbols = [site.specie.symbol for site in structure]
    unique = np.unique(labels)
    compositions = []
    for label in unique:
        counts: dict[str, int] = {}
        for index in np.flatnonzero(labels == label):
            counts[symbols[index]] = counts.get(symbols[index], 0) + 1
        compositions.append(counts)
    first = np.asarray([np.flatnonzero(labels == label)[0] for label in unique])
    return fractional[first], compositions, frame.basis


# AtomVision's STEMConv (the challenge's image generator) adds each element's
# atoms to the image with ``array[rows, cols] += weight``. NumPy fancy-index
# addition does not accumulate repeated indices, so atoms of one element stacked
# on the same pixel count once: an S2 column renders exactly like one S (MoS2
# and MoS give S/Mo peak ratios 0.213 and 0.214; Z^1.7 sums predict 0.388 and
# 0.194). Counting each element once per column matches the generator, but on
# 40 validation images it did not lower the true structures' brightness error
# (median 0.043 against 0.047 with sums, mean 0.216 against 0.207), so it is off
# until validated on more images.
STACKED_ATOMS_OF_ONE_ELEMENT_COUNT_ONCE = False


def column_weights(compositions: list[dict[str, int]], mapping: dict[str, str] | None = None) -> NDArray[np.float64]:
    """Expected brightness per column after replacing elements according to ``mapping``.

    Z^1.7 per distinct element in the column (see
    ``STACKED_ATOMS_OF_ONE_ELEMENT_COUNT_ONCE``), or the plain Z^1.7 sum when
    that flag is off.
    """
    mapping = mapping or {}
    weights = []
    for column in compositions:
        counts: dict[str, int] = {}
        for symbol, count in column.items():
            new = mapping.get(symbol, symbol)
            counts[new] = counts.get(new, 0) + count
        if STACKED_ATOMS_OF_ONE_ELEMENT_COUNT_ONCE:
            weights.append(sum(Element(symbol).Z ** 1.7 for symbol in counts))
        else:
            weights.append(sum(Element(symbol).Z ** 1.7 * count for symbol, count in counts.items()))
    return np.asarray(weights, dtype=np.float64)


def tile_columns(
    fractional_xy: NDArray[np.floating],
    basis: NDArray[np.floating],
    window_min: NDArray[np.floating],
    window_max: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Tile one cell's columns over an axis-aligned window.

    Returns positions (K, 2) and, for each, the index of its column in the cell.
    """
    fractional_xy = np.asarray(fractional_xy, dtype=np.float64)
    corners = np.asarray(
        [
            [window_min[0], window_min[1]],
            [window_max[0], window_min[1]],
            [window_min[0], window_max[1]],
            [window_max[0], window_max[1]],
        ]
    )
    corner_fractional = corners @ np.linalg.inv(basis)
    low = np.floor(corner_fractional.min(axis=0)).astype(int) - 1
    high = np.ceil(corner_fractional.max(axis=0)).astype(int) + 1
    shifts = np.stack(
        np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 2)
    positions = ((fractional_xy[:, None, :] + shifts[None, :, :]).reshape(-1, 2)) @ basis
    column_index = np.repeat(np.arange(len(fractional_xy)), len(shifts))
    inside = np.all((positions >= window_min) & (positions < window_max), axis=1)
    return positions[inside], column_index[inside]


def visible_mask(weights: NDArray[np.floating]) -> NDArray[np.bool_]:
    """Columns the detector may see: at least 10% of the brightest weight."""
    weights = np.asarray(weights, dtype=np.float64)
    return weights >= VISIBLE_COLUMN_RELATIVE_WEIGHT * weights.max()


# ------------------------------------------------------------------- strain


@dataclass(frozen=True)
class LatticeFit:
    """Map from a framework cell to the measured image lattice.

    ``deformation`` = rotation @ stretch maps framework in-plane vectors (Å)
    to image (x, y) vectors; ``stretch`` is the symmetric in-plane strain in the
    framework frame; ``rotation`` may include a mirror.
    """

    deformation: NDArray[np.float64]
    rotation: NDArray[np.float64]
    stretch: NDArray[np.float64]
    max_principal_strain: float


def fit_cell_to_image_lattice(
    cell_basis: NDArray[np.floating],
    image_basis: NDArray[np.floating],
    *,
    max_strain: float = MAX_PRINCIPAL_STRAIN,
) -> LatticeFit | None:
    """Smallest-strain map of the framework cell onto a cell of the image lattice.

    Any image lattice vectors (integer combinations up to 4) may play the role of
    the framework's a and b, so a framework cell that is a supercell of the
    visible lattice is allowed. Returns None if every map strains more than
    ``max_strain`` along a principal direction.
    """
    cell = np.asarray(cell_basis, dtype=np.float64)
    image = np.asarray(image_basis, dtype=np.float64)
    length_a, length_b = np.linalg.norm(cell, axis=1)
    reach = int(np.ceil((1 + max_strain) * max(length_a, length_b) / np.linalg.norm(image, axis=1).min())) + 1
    span = np.arange(-reach, reach + 1)
    combos = np.stack(np.meshgrid(span, span, indexing="ij"), axis=-1).reshape(-1, 2)
    combos = combos[np.any(combos != 0, axis=1)]
    vectors = combos @ image
    lengths = np.linalg.norm(vectors, axis=1)
    near_a = vectors[np.abs(lengths / length_a - 1) <= max_strain]
    near_b = vectors[np.abs(lengths / length_b - 1) <= max_strain]
    if not len(near_a) or not len(near_b):
        return None
    # All (u, w) pairs at once; target rows = (u, w); deformation = (C^-1 T)^T.
    targets = np.stack(
        (np.repeat(near_a, len(near_b), axis=0), np.tile(near_b, (len(near_a), 1))), axis=1
    )
    determinant = np.linalg.det(targets)
    targets = targets[np.abs(determinant) > 1e-6]
    if not len(targets):
        return None
    deformations = np.transpose(np.linalg.inv(cell) @ targets, (0, 2, 1))
    eigenvalues, eigenvectors = np.linalg.eigh(np.transpose(deformations, (0, 2, 1)) @ deformations)
    valid = np.all(eigenvalues > 0, axis=1)
    principal = np.sqrt(np.clip(eigenvalues, 1e-12, None))
    strain = np.where(valid, np.max(np.abs(principal - 1), axis=1), np.inf)
    best_index = int(np.argmin(strain))
    if strain[best_index] > max_strain:
        return None
    vectors_best = eigenvectors[best_index]
    stretch = vectors_best @ np.diag(principal[best_index]) @ vectors_best.T
    deformation = deformations[best_index]
    rotation = deformation @ np.linalg.inv(stretch)
    return LatticeFit(deformation, rotation, stretch, float(strain[best_index]))


def strained_structure(structure: Structure, stretch: NDArray[np.floating]) -> Structure:
    """Apply an in-plane symmetric stretch (framework frame) keeping fractional coordinates."""
    frame = in_plane_frame(structure.lattice.matrix)
    to_frame = np.vstack((frame.e1, frame.e2, frame.normal))  # rows: frame axes
    deformation = np.eye(3)
    deformation[:2, :2] = np.asarray(stretch, dtype=np.float64)
    cartesian_deformation = to_frame.T @ deformation @ to_frame
    new_matrix = structure.lattice.matrix @ cartesian_deformation.T
    return Structure(
        Lattice(new_matrix),
        [site.species for site in structure],
        structure.frac_coords,
    )


# --------------------------------------------------------------- assignments


def substitution_cost(original: str, replacement: str) -> float:
    """Chemical dissimilarity of replacing one element by another (0 = same element).

    Same periodic-table group is cheapest; electronegativity difference and a
    metal/non-metal role change add cost. This only orders assignments that the
    image cannot tell apart; it does not veto any.
    """
    if original == replacement:
        return 0.0
    old, new = Element(original), Element(replacement)
    cost = 0.5 if old.group == new.group else 1.0
    old_x, new_x = old.X, new.X
    if np.isfinite(old_x) and np.isfinite(new_x):
        cost += abs(old_x - new_x) / 2
    else:
        cost += 0.5
    if bool(old.is_metal) != bool(new.is_metal):
        cost += 1.0
    return float(cost)


def _chemical_role(symbol: str) -> str:
    element = Element(symbol)
    if element.is_metalloid:
        return "metalloid"
    return "metal" if element.is_metal else "nonmetal"


def role_compatible(original: str, replacement: str) -> bool:
    """False when a metal would replace a non-metal or the reverse (metalloids fit either)."""
    roles = {_chemical_role(original), _chemical_role(replacement)}
    return roles != {"metal", "nonmetal"}


def element_assignments(
    framework_elements: list[str] | tuple[str, ...],
    pool: list[str] | tuple[str, ...],
) -> list[tuple[dict[str, str], float]]:
    """Every one-to-one, role-compatible map of framework onto pool elements, cheapest first.

    Distinct framework elements stay distinct. A pool larger than the framework's
    element count leaves some pool elements unused. Maps that put a metal on a
    non-metal site or the reverse are left out (``role_compatible``).
    """
    framework = sorted(set(framework_elements))
    choices = sorted(set(pool))
    if len(framework) > len(choices):
        return []
    result = []
    for chosen in permutations(choices, len(framework)):
        mapping = dict(zip(framework, chosen, strict=True))
        if not all(role_compatible(old, new) for old, new in mapping.items()):
            continue
        cost = sum(substitution_cost(old, new) for old, new in mapping.items())
        result.append((mapping, cost))
    return sorted(result, key=lambda item: (item[1], sorted(item[0].items())))


@lru_cache(maxsize=20000)
def charge_balanced(reduced_formula: str, *, lenient: bool = False) -> bool:
    """True if one oxidation state per element sums to zero over the reduced formula.

    Strict (default): each element's common oxidation states, used for a
    hypothetical substituted compound. Lenient: common plus ICSD-observed states,
    used for a source compound that is known to exist. Mixed valence is not
    considered, so compounds such as MXenes count as unbalanced either way.
    """
    composition = Composition(reduced_formula).reduced_composition
    elements = list(composition)
    choices = [
        tuple(
            set(element.common_oxidation_states)
            | (set(element.icsd_oxidation_states) if lenient else set())
        )
        or (0,)
        for element in elements
    ]
    counts = [composition[element] for element in elements]
    return any(
        abs(sum(state * count for state, count in zip(states, counts, strict=True))) < 1e-6
        for states in product(*choices)
    )


def substituted(structure: Structure, mapping: dict[str, str]) -> Structure:
    """Copy of a structure with each element replaced according to ``mapping``."""
    result = structure.copy()
    result.replace_species({old: new for old, new in mapping.items() if old != new})
    return result


# ----------------------------------------------------- render-free screening


@dataclass(frozen=True)
class ImageColumns:
    """Columns measured in the input image, in Å (x = column, y = row, times scale)."""

    all_points: NDArray[np.float64]
    interior_points: NDArray[np.float64]
    interior_signal: NDArray[np.float64]
    field_angstrom: float
    lattice_basis: NDArray[np.float64] | None
    all_tree: cKDTree = field(init=False, repr=False)
    interior_tree: cKDTree = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "all_tree", cKDTree(self.all_points))
        object.__setattr__(self, "interior_tree", cKDTree(self.interior_points))


@dataclass(frozen=True)
class ScreenResult:
    """Render-free fit of a strained, substituted framework to the input columns."""

    geometry_f1: float
    matched_columns: int
    intensity_error: float | None
    translation_angstrom: tuple[float, float]

    @property
    def score(self) -> float:
        """Heuristic ordering score, lower is better: (1 − F1) + brightness error."""
        error = self.intensity_error if self.intensity_error is not None else 1.0
        return (1.0 - self.geometry_f1) + error


def _registrations(
    fractional_visible: NDArray[np.float64],
    image_cell: NDArray[np.float64],
    image: ImageColumns,
    required: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[tuple[float, int, NDArray[np.float64], NDArray[np.bool_]]]]:
    """Tile visible columns in the image frame and keep translations near the best F1.

    ``required`` marks columns bright enough that the detector always finds
    them; an unmatched optional (fainter) column does not lower precision.
    """
    if required is None:
        required = np.ones(len(fractional_visible), dtype=bool)
    margin = float(np.linalg.norm(image_cell, axis=1).sum())
    field = image.field_angstrom
    positions, index = tile_columns(
        fractional_visible, image_cell, np.asarray([-margin, -margin]), np.asarray([field + margin] * 2)
    )
    tile_required = np.asarray(required, dtype=bool)[index] if len(index) else np.zeros(0, dtype=bool)
    points = image.all_points
    if len(positions) < 2 or len(points) < 2:
        return positions, index, []
    tree = image.all_tree
    # Anchor translations on required columns, which are always detected.
    anchors = fractional_visible[np.asarray(required, dtype=bool)]
    if len(anchors) == 0:
        anchors = fractional_visible
    cell_columns = anchors @ image_cell
    translations = (points[None, :, :] - cell_columns[:, None, :]).reshape(-1, 2)
    # Translations differing by a whole cell are the same registration: keep one
    # per cell position (on a 1/20 grid), which cuts the search by about N.
    inverse = np.linalg.inv(image_cell)
    keys = np.round(np.mod(translations @ inverse, 1.0) * 20).astype(int) % 20
    _, first = np.unique(keys, axis=0, return_index=True)
    # Keep each shift's equivalent inside one cell: a raw shift p_j - c_k can be
    # nearly the field's width, which slides the tiled area ([-M, F + M] per axis,
    # M = |a| + |b|) off one edge and leaves image columns with no framework
    # column, lowering recall. Both components of the reduced shift are at most M,
    # so the tiles always cover the field; the overlay is the same.
    translations = np.mod(translations[np.sort(first)] @ inverse, 1.0) @ image_cell
    scored = []
    for translation in translations:
        shifted = positions + translation
        inside = np.all((shifted >= 0) & (shifted < field), axis=1)
        if inside.sum() < 2:
            continue
        distance, nearest = tree.query(shifted[inside])
        close = distance < COLUMN_MATCH_TOLERANCE_ANGSTROM
        matched = int(close.sum())
        if not matched:
            continue
        counted = int((tile_required[inside] | close).sum())
        precision = matched / counted
        recall = len(np.unique(nearest[close])) / len(points)
        f1 = 2 * precision * recall / (precision + recall)
        scored.append((f1, matched, translation, inside))
    if not scored:
        return positions, index, []
    best = max(item[0] for item in scored)
    return positions, index, [item for item in scored if item[0] >= best - 0.05]


def _brightness_error(
    positions: NDArray[np.float64],
    column_weight: NDArray[np.float64],
    image: ImageColumns,
) -> float | None:
    """Mean |log ratio| of matched relative brightness: measured integrals vs Z^1.7 sums.

    The mean, not the median: after dividing by each side's median, the most
    common column type always agrees, so a median would hide a wrong minority.
    """
    if len(image.interior_points) < 3:
        return None
    distance, index = image.interior_tree.query(positions)
    pairs = distance < COLUMN_MATCH_TOLERANCE_ANGSTROM
    if pairs.sum() < 3:
        return None
    measured = image.interior_signal[index[pairs]]
    predicted = column_weight[pairs]
    difference = np.log(measured / np.median(measured)) - np.log(predicted / np.median(predicted))
    return float(np.mean(np.abs(difference)))


def screen_framework(
    structure: Structure,
    pool: list[str] | tuple[str, ...] | None,
    image: ImageColumns,
    *,
    max_assignments: int = 24,
) -> list[dict]:
    """Screen every element assignment of one framework against the image, without rendering.

    With ``pool=None`` (no elements supplied) only the framework's own elements
    are tried: the structure is fitted to the image lattice but not substituted.

    Steps: fit the framework cell to the measured image lattice (smallest strain,
    at most 20%); project its columns; for each assignment of pool elements to the
    framework's elements, keep columns bright enough to detect, register them on
    the image columns by translation (best geometric F1; among near-ties the best
    brightness agreement), and score. Returns one dict per assignment.
    """
    if image.lattice_basis is None:
        return []
    elements = sorted({site.specie.symbol for site in structure})
    if pool is None:
        assignments = [({element: element for element in elements}, 0.0)]
    else:
        assignments = element_assignments(elements, pool)[:max_assignments]
    if not assignments:
        return []
    fractional, compositions, cell = projected_cell_columns(structure)
    fit = fit_cell_to_image_lattice(cell, image.lattice_basis)
    if fit is None:
        return []
    image_cell = cell @ fit.deformation.T
    source_formula = structure.composition.reduced_formula
    source_balanced = charge_balanced(source_formula, lenient=True)
    results = []
    registration_cache: dict[bytes, tuple] = {}
    for mapping, cost in assignments:
        new_formula = _mapped_formula(source_formula, mapping)
        balanced = charge_balanced(new_formula)
        if source_balanced and not balanced:
            # The source could be charge balanced but this substitution cannot:
            # skip it rather than spend image time on it.
            continue
        weights = column_weights(compositions, mapping)
        visible = visible_mask(weights)
        required = weights >= REQUIRED_COLUMN_RELATIVE_WEIGHT * weights.max()
        key = visible.tobytes() + required.tobytes()
        if key not in registration_cache:
            registration_cache[key] = _registrations(
                fractional[visible], image_cell, image, required[visible]
            )
        positions, index, near_best = registration_cache[key]
        visible_weights = weights[visible]
        best: ScreenResult | None = None
        for f1, matched, translation, inside in near_best:
            error = _brightness_error(
                positions[inside] + translation, visible_weights[index[inside]], image
            )
            result = ScreenResult(
                float(f1), int(matched), error, (float(translation[0]), float(translation[1]))
            )
            if best is None or (
                (result.intensity_error if result.intensity_error is not None else 9.0),
                -result.geometry_f1,
            ) < (
                (best.intensity_error if best.intensity_error is not None else 9.0),
                -best.geometry_f1,
            ):
                best = result
        if best is None:
            best = ScreenResult(0.0, 0, None, (0.0, 0.0))
        results.append(
            {
                "mapping": mapping,
                "formula": new_formula,
                "substitution_cost": cost,
                "source_charge_balanced": source_balanced,
                "charge_balanced": balanced,
                "lattice_fit": fit,
                "screen": best,
            }
        )
    return results


def _mapped_formula(reduced_formula: str, mapping: dict[str, str]) -> str:
    composition = Composition(reduced_formula)
    counts: dict[str, float] = {}
    for element, amount in composition.items():
        new = mapping.get(element.symbol, element.symbol)
        counts[new] = counts.get(new, 0.0) + amount
    return Composition(counts).reduced_formula


# Prior weights for ordering screened candidates. Heuristic starting values,
# to be tuned on validation images; the image terms come from ScreenResult.score.
CHARGE_BALANCE_PENALTY = 0.5
SUBSTITUTION_COST_WEIGHT = 0.05
SPACE_GROUP_RANK_WEIGHT = 0.05
# Alternative space-group prior, off by default: weight x -ln(probability), with the
# probability floored because random forests often give a class exactly 0.
SPACE_GROUP_LOG_PROBABILITY_WEIGHT = 0.0
SPACE_GROUP_PROBABILITY_FLOOR = 1e-3
ELEMENT_COUNT_WEIGHT = 0.2


def prior_adjusted_score(
    candidate: dict,
    *,
    space_group_rank: int,
    element_count_probability: float,
    space_group_probability: float = 1.0,
) -> float:
    """Screen score plus chemistry and classifier priors; lower is better.

    The image often shows only the heaviest columns, so many frameworks fit it
    equally. Ties are broken by: losing charge balance that the source compound
    had (penalty), chemical substitution cost, the classifier's space-group rank
    and its element-count probability.
    """
    score = candidate["screen"].score
    if candidate["source_charge_balanced"] and not candidate["charge_balanced"]:
        score += CHARGE_BALANCE_PENALTY
    score += SUBSTITUTION_COST_WEIGHT * candidate["substitution_cost"]
    score += SPACE_GROUP_RANK_WEIGHT * (space_group_rank - 1)
    score -= SPACE_GROUP_LOG_PROBABILITY_WEIGHT * np.log(
        max(space_group_probability, SPACE_GROUP_PROBABILITY_FLOOR)
    )
    score += ELEMENT_COUNT_WEIGHT * (1.0 - element_count_probability)
    return float(score)


# ------------------------------------------------- cell-averaged patterns

PATTERN_GRID = 32

# Integer basis changes with determinant +-1 and entries in {-1, 0, 1}: enough to
# relate two Gauss-reduced bases of the same 2D lattice.
_BASIS_CHANGES = [
    np.asarray([[a, b], [c, d]])
    for a in (-1, 0, 1)
    for b in (-1, 0, 1)
    for c in (-1, 0, 1)
    for d in (-1, 0, 1)
    if abs(a * d - b * c) == 1
]


def fold_into_cell(
    image: NDArray[np.floating],
    basis_pixel: NDArray[np.floating],
    *,
    grid: int = PATTERN_GRID,
    border: int = 3,
) -> NDArray[np.float64]:
    """Average an image over its lattice: mean pixel value per cell position.

    ``basis_pixel`` rows are the two lattice vectors in (x, y) = (column, row)
    pixels. Every pixel at least ``border`` from the frame is assigned to a
    ``grid`` x ``grid`` bin of fractional cell coordinates. With 10-50 cells in
    the field, the noise per bin drops by about the square root of the pixels
    averaged (about 0.75 counts here against 8 per pixel).
    """
    values = np.asarray(image, dtype=np.float64)
    rows, columns = np.indices(values.shape)
    keep = (
        (rows >= border)
        & (rows < values.shape[0] - border)
        & (columns >= border)
        & (columns < values.shape[1] - border)
    )
    xy = np.column_stack((columns[keep], rows[keep])).astype(np.float64)
    index = np.floor(np.mod(xy @ np.linalg.inv(basis_pixel), 1.0) * grid).astype(int) % grid
    total = np.zeros((grid, grid))
    count = np.zeros((grid, grid))
    np.add.at(total, (index[:, 0], index[:, 1]), values[keep])
    np.add.at(count, (index[:, 0], index[:, 1]), 1)
    return total / np.maximum(count, 1)


def folded_pattern_correlation(
    observed_folded: NDArray[np.floating],
    image_basis_pixel: NDArray[np.floating],
    render: NDArray[np.floating],
    render_basis_pixel: NDArray[np.floating],
) -> float | None:
    """Best correlation between the input's and a render's cell-averaged patterns.

    The render is folded on every basis equivalent to its measured one whose
    metric matches the input's within 6% (this covers swapped, flipped and
    symmetry-related axis choices), and every cyclic shift is tried. Returns the
    highest normalized correlation, or None if no basis matches: the render's
    lattice is then not the input's. Light columns, invisible peak by peak,
    contribute here because averaging lowers the noise.
    """
    image_basis = np.asarray(image_basis_pixel, dtype=np.float64)
    gram_image = image_basis @ image_basis.T
    observed = np.asarray(observed_folded, dtype=np.float64)
    centred = observed - observed.mean()
    observed_fft = np.fft.fft2(centred)
    observed_norm = float(np.sum(centred * centred))
    best: float | None = None
    for change in _BASIS_CHANGES:
        basis = change @ np.asarray(render_basis_pixel, dtype=np.float64)
        if np.max(np.abs(basis @ basis.T - gram_image)) > 0.06 * np.max(np.abs(gram_image)):
            continue
        folded = fold_into_cell(render, basis, grid=observed.shape[0])
        predicted = folded - folded.mean()
        norm = np.sqrt(observed_norm * float(np.sum(predicted * predicted)))
        if norm <= 0:
            continue
        correlation = np.real(np.fft.ifft2(observed_fft * np.conj(np.fft.fft2(predicted))))
        value = float(correlation.max() / norm)
        best = value if best is None else max(best, value)
    return best


# A render's visible lattice may be a sub- or supercell of the input's (extra or
# missing visible columns, or a cell the detector halves). Up to this index the
# two are compared on their common cell.
MAX_SUPERCELL_INDEX = 9
CELL_AREA_TOLERANCE = 0.06


def sublattices(basis: NDArray[np.floating], index: int) -> list[NDArray[np.float64]]:
    """Reduced bases of every sublattice of the given index (Hermite normal forms)."""
    basis = np.asarray(basis, dtype=np.float64)
    cells = []
    for a in range(1, index + 1):
        if index % a:
            continue
        d = index // a
        for b in range(d):
            cells.append(gauss_reduce(np.asarray([[a, 0], [b, d]], dtype=np.float64) @ basis))
    return cells


def common_cell_pattern_correlation(
    image: NDArray[np.floating],
    image_basis_pixel: NDArray[np.floating],
    render: NDArray[np.floating],
    render_basis_pixel: NDArray[np.floating],
) -> tuple[float | None, str]:
    """Cell-averaged pattern correlation on the cell common to input and render.

    When the render's measured cell is n times the input's (n an integer up to
    ``MAX_SUPERCELL_INDEX``), the input is folded on each of its index-n
    supercells; when it is 1/n times, the render is compared on each of its own
    index-n supercells. Folding on a supercell of the true period is still a
    valid average, so both sides are then compared on the same cell. Returns the
    best correlation and "compared", or None and "lattice_mismatch" when the
    cells are not related by an integer index (the render's lattice is not the
    input's).
    """
    image_basis = np.asarray(image_basis_pixel, dtype=np.float64)
    render_basis = np.asarray(render_basis_pixel, dtype=np.float64)
    ratio = abs(np.linalg.det(render_basis)) / abs(np.linalg.det(image_basis))
    larger = max(ratio, 1.0 / ratio)
    index = round(larger)
    if index > MAX_SUPERCELL_INDEX or abs(larger - index) > CELL_AREA_TOLERANCE * index:
        return None, "lattice_mismatch"
    if ratio >= 1.0:
        pairs = [(cell, render_basis) for cell in sublattices(image_basis, index)]
    else:
        reduced_image = gauss_reduce(image_basis)
        pairs = [(reduced_image, cell) for cell in sublattices(render_basis, index)]
    best: float | None = None
    folds: dict[bytes, NDArray[np.float64]] = {}
    for image_cell, render_cell in pairs:
        key = np.round(image_cell, 3).tobytes()
        if key not in folds:
            folds[key] = fold_into_cell(image, image_cell)
        value = folded_pattern_correlation(folds[key], image_cell, render, render_cell)
        if value is not None:
            best = value if best is None else max(best, value)
    return best, ("compared" if best is not None else "lattice_mismatch")
