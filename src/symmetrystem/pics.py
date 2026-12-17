"""Peak-based relative column intensities for PICS-inspired image analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from skimage.feature import peak_local_max
from skimage.registration import phase_cross_correlation

from symmetrystem.parsing import ParsedStructure

# Atoms this close in projection appear as one column at 0.05 Å/pixel.
COLUMN_MERGE_TOLERANCE_ANGSTROM = 0.1
COLUMN_MERGE_TOLERANCE_PIXEL = 2.0


@dataclass(frozen=True)
class ColumnMeasurements:
    """All detected peak centers plus the interior subset used for integration."""

    detected_centers_pixel: NDArray[np.float64]
    centers_pixel: NDArray[np.float64]
    integrated_signal: NDArray[np.float64]
    cell_area_pixel: NDArray[np.float64]
    detected_peak_count: int
    discarded_edge_count: int
    background_level: float
    threshold_level: float
    # Index into detected_centers_pixel of each interior (integrated) column.
    interior_index: NDArray[np.int64] | None = None


@dataclass(frozen=True)
class ProjectedColumns:
    """Projected unit-cell columns with species composition and model weights."""

    fractional_xy: NDArray[np.float64]
    model_weight: NDArray[np.float64]
    composition: tuple[tuple[tuple[str, int], ...], ...]


@dataclass(frozen=True)
class ProjectedPeakMatch:
    """Geometry-only fit from projected candidate columns to detected image peaks."""

    aligned_centers_pixel: NDArray[np.float64]
    candidate_indices: NDArray[np.int64]
    peak_indices: NDArray[np.int64]
    match_distances_pixel: NDArray[np.float64]
    rotation_degree: float
    reflected: bool
    translation_pixel: tuple[float, float]
    f1_score: float
    peak_recall: float


def group_projected_atoms(
    atom_pixels: NDArray[np.float64],
    atomic_numbers: NDArray[np.int64],
    image_shape: tuple[int, int],
    *,
    interior_only: bool = True,
    merge_tolerance_pixel: float = COLUMN_MERGE_TOLERANCE_PIXEL,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[tuple[tuple[int, int], ...], ...]]:
    """Group projected atoms into columns, optionally dropping edge sites.

    Atoms closer than ``merge_tolerance_pixel`` in projection (periodic in the
    image frame) form one column, because the image cannot separate them.
    """
    positions = np.asarray(atom_pixels, dtype=np.float64).copy()
    positions[:, 0] %= image_shape[0]
    positions[:, 1] %= image_shape[1]
    labels = _cluster_labels(
        cKDTree(positions, boxsize=np.asarray(image_shape, dtype=np.float64)).query_pairs(
            merge_tolerance_pixel
        ),
        len(positions),
    )
    grouped: dict[int, dict[int, int]] = {}
    first_member: dict[int, int] = {}
    for index, (label, atomic_number) in enumerate(zip(labels, atomic_numbers, strict=True)):
        first_member.setdefault(int(label), index)
        composition = grouped.setdefault(int(label), {})
        number = int(atomic_number)
        composition[number] = composition.get(number, 0) + 1

    all_centers = np.asarray(
        [positions[first_member[label]] for label in grouped], dtype=np.float64
    ).reshape(-1, 2)
    all_compositions = [tuple(sorted(value.items())) for value in grouped.values()]
    keep = (
        _interior_site_mask(all_centers, image_shape)
        if interior_only
        else np.ones(len(all_centers), dtype=bool)
    )
    centers = all_centers[keep]
    compositions = tuple(
        comp for comp, is_kept in zip(all_compositions, keep, strict=True) if is_kept
    )
    weights = np.asarray(
        [sum(number**1.7 * count for number, count in composition) for composition in compositions],
        dtype=np.float64,
    )
    return centers, weights, compositions


def align_projected_sites_to_peaks(
    candidate_centers: NDArray[np.float64],
    peak_centers: NDArray[np.float64],
    image_shape: tuple[int, int],
    *,
    max_match_distance_pixel: float = 5.0,
    angle_step_degree: int = 10,
    extra_poses: list[tuple[float, bool]] | None = None,
) -> ProjectedPeakMatch:
    """Fit scale-specific point geometry to detected peaks, without pixel intensities.

    Candidate points are searched over in-plane rotation and reflection: a grid in
    ``angle_step_degree`` steps plus any ``extra_poses`` (angle in degrees,
    reflected). Translation
    comes from phase correlation of binary point maps. A one-to-one nearest assignment
    then reports geometric agreement; no raw image values enter this fitting step.
    """
    candidates = np.asarray(candidate_centers, dtype=np.float64)
    peaks = np.asarray(peak_centers, dtype=np.float64)
    if candidates.ndim != 2 or candidates.shape[1] != 2 or len(candidates) < 2:
        raise ValueError("candidate centers must have shape (N, 2) with at least two sites")
    if peaks.ndim != 2 or peaks.shape[1] != 2 or len(peaks) < 2:
        raise ValueError("peak centers must have shape (M, 2) with at least two peaks")
    if angle_step_degree <= 0 or 360 % angle_step_degree:
        raise ValueError("angle_step_degree must be a positive divisor of 360")

    target_map = _point_map(peaks, image_shape)
    best: tuple[tuple[float, float, float], ProjectedPeakMatch] | None = None
    poses = [
        (float(angle), reflected)
        for reflected in (False, True)
        for angle in range(0, 360, angle_step_degree)
    ] + list(extra_poses or [])
    for angle, reflected in poses:
        if True:
            posed_points = _transform_points(candidates, angle, reflected, (0.0, 0.0), image_shape)
            candidate_map = _point_map(posed_points, image_shape)
            translation, _, _ = phase_cross_correlation(
                target_map,
                candidate_map,
                upsample_factor=1,
                normalization=None,
                disambiguate=True,
            )
            translation = (translation + np.asarray(image_shape) / 2) % np.asarray(
                image_shape
            ) - np.asarray(image_shape) / 2
            aligned = _transform_points(candidates, angle, reflected, translation, image_shape)
            distances = cdist(aligned, peaks)
            candidate_indices, peak_indices = linear_sum_assignment(distances)
            matched = distances[candidate_indices, peak_indices] <= max_match_distance_pixel
            candidate_indices = candidate_indices[matched]
            peak_indices = peak_indices[matched]
            match_distances = distances[candidate_indices, peak_indices]
            match_count = len(match_distances)
            precision = match_count / len(candidates)
            recall = match_count / len(peaks)
            f1 = 2 * precision * recall / (precision + recall) if match_count else 0.0
            mean_distance = float(match_distances.mean()) if match_count else float("inf")
            score = (-f1, mean_distance, -recall)
            result = ProjectedPeakMatch(
                aligned_centers_pixel=aligned,
                candidate_indices=candidate_indices.astype(np.int64),
                peak_indices=peak_indices.astype(np.int64),
                match_distances_pixel=match_distances,
                rotation_degree=angle,
                reflected=reflected,
                translation_pixel=(float(translation[0]), float(translation[1])),
                f1_score=f1,
                peak_recall=recall,
            )
            if best is None or score < best[0]:
                best = (score, result)
    if best is None:
        raise RuntimeError("no point-pattern alignment was evaluated")
    return best[1]


def detect_and_integrate_columns(
    image: NDArray[np.generic],
    *,
    threshold_fraction: float = 0.35,
    min_distance_pixel: int = 8,
    exclude_border: bool | int | None = None,
    smoothing_sigma_pixel: float = 1.5,
    background_percentile: float = 5.0,
) -> ColumnMeasurements:
    """Detect bright columns, refine their centers, and integrate Voronoi regions.

    Peak detection uses only the image. Integrals are sums of encoded pixel values
    above one estimated background level; they are relative units, not physical
    scattering cross sections. Cells touching the image boundary are dropped
    because their integrated signal is truncated by the crop.
    """
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("image must be a finite two-dimensional array")
    if not 0 < threshold_fraction < 1 or min_distance_pixel < 2:
        raise ValueError("threshold_fraction must be in (0, 1) and minimum spacing at least 2")
    border_exclusion = min_distance_pixel if exclude_border is None else exclude_border

    smooth = gaussian_filter(values, sigma=smoothing_sigma_pixel, mode="reflect")
    median = float(np.median(smooth))
    upper = float(np.percentile(smooth, 99))
    threshold = median + threshold_fraction * (upper - median)
    integer_peaks = peak_local_max(
        smooth,
        min_distance=min_distance_pixel,
        threshold_abs=threshold,
        exclude_border=border_exclusion,
    )
    if len(integer_peaks) < 2:
        raise ValueError("fewer than two candidate atomic columns were detected")
    centers = _refine_peak_centers(smooth, integer_peaks)

    rows, columns = np.indices(values.shape)
    pixels = np.column_stack((rows.ravel(), columns.ravel()))
    labels = cKDTree(centers).query(pixels, workers=1)[1]
    labels = np.asarray(labels, dtype=np.int32)
    areas = np.bincount(labels, minlength=len(centers)).astype(np.float64)
    integrated = np.bincount(
        labels,
        weights=values.ravel(),
        minlength=len(centers),
    ).astype(np.float64)

    edge_labels = np.unique(
        np.concatenate(
            (
                labels[: values.shape[1]],
                labels[-values.shape[1] :],
                labels[:: values.shape[1]],
                labels[values.shape[1] - 1 :: values.shape[1]],
            )
        )
    )
    keep = np.ones(len(centers), dtype=bool)
    keep[edge_labels] = False
    background = float(np.percentile(values, background_percentile))
    integrated -= background * areas
    positive = keep & (areas > 0) & (integrated > 0)
    if int(positive.sum()) < 2:
        raise ValueError("fewer than two complete positive-intensity columns remain")

    return ColumnMeasurements(
        detected_centers_pixel=centers,
        centers_pixel=centers[positive],
        integrated_signal=integrated[positive],
        cell_area_pixel=areas[positive],
        detected_peak_count=len(centers),
        discarded_edge_count=int((~keep).sum()),
        background_level=background,
        threshold_level=threshold,
        interior_index=np.flatnonzero(positive).astype(np.int64),
    )


def projected_columns(
    structure: ParsedStructure,
    z_exponent: float = 1.7,
    merge_tolerance_angstrom: float = COLUMN_MERGE_TOLERANCE_ANGSTROM,
) -> ProjectedColumns:
    """Project a cell onto x-y and sum model weights for co-projected atoms.

    Sites closer than ``merge_tolerance_angstrom`` in projection (with periodic
    wrapping) are one column.
    """
    from pymatgen.core import Lattice

    lattice = Lattice.from_parameters(
        *structure.lattice_lengths_angstrom,
        *structure.lattice_angles_deg,
    )
    matrix = np.asarray(lattice.matrix, dtype=np.float64)
    in_plane_basis = matrix[:2, :2]
    if abs(float(np.linalg.det(in_plane_basis))) < 1e-8:
        raise ValueError("the first two lattice vectors do not span a projected x-y cell")
    fractional = np.asarray(structure.fractional_coordinates, dtype=np.float64)
    cartesian_xy = (fractional @ matrix)[:, :2]
    projected_fractional_xy = np.mod(cartesian_xy @ np.linalg.inv(in_plane_basis), 1.0)

    labels = merge_periodic_points(
        projected_fractional_xy, in_plane_basis, merge_tolerance_angstrom
    )
    grouped: dict[int, dict[str, int]] = {}
    first_member: dict[int, int] = {}
    for index, (label, species) in enumerate(zip(labels, structure.species, strict=True)):
        first_member.setdefault(int(label), index)
        column = grouped.setdefault(int(label), {})
        column[species] = column.get(species, 0) + 1

    coordinates = np.asarray(
        [projected_fractional_xy[first_member[label]] for label in grouped], dtype=np.float64
    )
    compositions = tuple(tuple(sorted(items.items())) for items in grouped.values())
    weights = np.asarray(
        [
            sum(_atomic_number(symbol) ** z_exponent * count for symbol, count in column)
            for column in compositions
        ],
        dtype=np.float64,
    )
    return ProjectedColumns(coordinates, weights, compositions)


def compare_relative_weight_distributions(
    observed_signal: NDArray[np.float64],
    predicted_weight: NDArray[np.float64],
) -> dict[str, float]:
    """Compare relative column-intensity distributions without spatial alignment.

    A Wasserstein distance is computed after taking log relative weights. A common
    multiplicative image gain therefore cancels. Smaller distance means the two
    column-weight distributions are more alike; this is a composition screen,
    not a column-by-column chemical assignment.
    """
    observed = np.asarray(observed_signal, dtype=np.float64)
    predicted = np.asarray(predicted_weight, dtype=np.float64)
    if observed.ndim != 1 or predicted.ndim != 1 or len(observed) < 2 or len(predicted) < 2:
        raise ValueError("both inputs must contain at least two one-dimensional column weights")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("column weights must be finite")
    if np.any(observed <= 0) or np.any(predicted <= 0):
        raise ValueError("column weights must be positive")

    observed_relative = observed / float(np.median(observed))
    predicted_relative = predicted / float(np.median(predicted))
    log_observed = np.log(observed_relative)
    log_predicted = np.log(predicted_relative)
    quantiles = np.linspace(0.05, 0.95, 19)
    observed_quantiles = np.quantile(log_observed, quantiles)
    predicted_quantiles = np.quantile(log_predicted, quantiles)
    correlation = (
        float(np.corrcoef(observed_quantiles, predicted_quantiles)[0, 1])
        if observed_quantiles.std() > 0 and predicted_quantiles.std() > 0
        else 0.0
    )
    distance = float(wasserstein_distance(log_observed, log_predicted))
    return {
        "log_relative_wasserstein": distance,
        "quantile_correlation": correlation,
        "observed_column_count": len(observed),
        "predicted_column_count": len(predicted),
    }


def _refine_peak_centers(
    image: NDArray[np.float64], peaks: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Subpixel-refine each local maximum with independent 1D parabolas."""
    refined = peaks.astype(np.float64)
    for index, (row, column) in enumerate(peaks):
        for axis in (0, 1):
            before = [row, column]
            center = [row, column]
            after = [row, column]
            before[axis] -= 1
            after[axis] += 1
            if before[axis] < 0 or after[axis] >= image.shape[axis]:
                # A symmetric three-pixel fit is unavailable at the frame edge.
                continue
            f_before = float(image[tuple(before)])
            f_center = float(image[tuple(center)])
            f_after = float(image[tuple(after)])
            denominator = f_before - 2 * f_center + f_after
            if denominator < -1e-12:
                offset = 0.5 * (f_before - f_after) / denominator
                refined[index, axis] += float(np.clip(offset, -0.5, 0.5))
    return refined


def merge_periodic_points(
    fractional_xy: NDArray[np.float64],
    basis_angstrom: NDArray[np.float64],
    tolerance_angstrom: float,
) -> NDArray[np.int64]:
    """Label points closer than a tolerance under periodic minimum-image distance.

    ``fractional_xy`` has shape (N, 2); ``basis_angstrom`` rows are the two
    in-plane cell vectors (shape (2, 2), Å). Returns one cluster label per point.
    """
    points = np.asarray(fractional_xy, dtype=np.float64)
    basis = np.asarray(basis_angstrom, dtype=np.float64)
    if len(points) < 2:
        return np.zeros(len(points), dtype=np.int64)
    delta = points[:, None, :] - points[None, :, :]
    delta -= np.round(delta)
    distance = np.linalg.norm(delta @ basis, axis=-1)
    left, right = np.nonzero(np.triu(distance < tolerance_angstrom, k=1))
    return _cluster_labels(zip(left.tolist(), right.tolist(), strict=True), len(points))


def _cluster_labels(pairs, count: int) -> NDArray[np.int64]:
    """Union-find over index pairs; returns a root label for each index."""
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in pairs:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)
    return np.asarray([find(index) for index in range(count)], dtype=np.int64)


def _atomic_number(symbol: str) -> int:
    from pymatgen.core import Element

    return int(Element(symbol).Z)


def _interior_site_mask(
    centers: NDArray[np.float64], image_shape: tuple[int, int]
) -> NDArray[np.bool_]:
    if len(centers) < 2:
        return np.zeros(len(centers), dtype=bool)
    rows, columns = np.indices(image_shape)
    pixels = np.column_stack((rows.ravel(), columns.ravel()))
    labels = cKDTree(centers).query(pixels, workers=1)[1]
    edge_labels = np.unique(
        np.concatenate(
            (
                labels[: image_shape[1]],
                labels[-image_shape[1] :],
                labels[:: image_shape[1]],
                labels[image_shape[1] - 1 :: image_shape[1]],
            )
        )
    )
    keep = np.ones(len(centers), dtype=bool)
    keep[edge_labels] = False
    return keep


def _point_map(points: NDArray[np.float64], image_shape: tuple[int, int]) -> NDArray[np.float64]:
    point_map = np.zeros(image_shape, dtype=np.float64)
    integer_points = np.rint(points).astype(np.int64)
    integer_points[:, 0] %= image_shape[0]
    integer_points[:, 1] %= image_shape[1]
    np.add.at(point_map, (integer_points[:, 0], integer_points[:, 1]), 1.0)
    return gaussian_filter(point_map, sigma=1.0, mode="wrap")


def _transform_points(
    points: NDArray[np.float64],
    angle_degree: float,
    reflected: bool,
    translation: tuple[float, float] | NDArray[np.float64],
    image_shape: tuple[int, int],
) -> NDArray[np.float64]:
    transformed = np.asarray(points, dtype=np.float64).copy()
    rows, columns = image_shape
    if reflected:
        transformed[:, 1] = columns - 1 - transformed[:, 1]
    center = np.asarray([(rows - 1) / 2, (columns - 1) / 2])
    angle = np.radians(angle_degree)
    matrix = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transformed = (transformed - center) @ matrix.T + center
    transformed += np.asarray(translation, dtype=np.float64)
    transformed[:, 0] %= rows
    transformed[:, 1] %= columns
    return transformed
