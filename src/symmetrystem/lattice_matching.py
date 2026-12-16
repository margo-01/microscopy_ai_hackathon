"""Scale-free comparison of image periodicity with projected candidate cells.

Image frequencies are in cycles/pixel. Candidate reciprocal metrics are in
cycles/angstrom. Their shape can be compared without knowing pixel calibration;
the implied pixels/angstrom scale is reported as a diagnostic only.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter


def estimate_reciprocal_peaks(
    image: NDArray[np.generic], *, maximum_peaks: int = 12
) -> list[dict[str, float]]:
    """Find prominent 2D reciprocal-space peaks from a grayscale image.

    Returns peak vectors ``(qx, qy)`` in cycles/pixel, retaining one member
    from each conjugate pair. Radial-median whitening suppresses smooth spectral
    background; local-max and distance suppression reduce duplicate detections.
    This is exploratory, not a calibrated pixel-to-angstrom measurement.
    """
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 32 or not np.isfinite(values).all():
        raise ValueError("image must be a finite 2D array at least 32 by 32 pixels")
    if maximum_peaks < 2:
        raise ValueError("maximum_peaks must be at least 2")

    height, width = values.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    power = np.abs(np.fft.fftshift(np.fft.fft2((values - values.mean()) * window))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius_bins = np.sqrt((yy * height) ** 2 + (xx * width) ** 2)
    radius_frequency = np.sqrt(yy**2 + xx**2)
    # Remove the smooth radial spectrum before locating peaks. In STEM images,
    # low-frequency background often dominates raw power and otherwise pushes
    # local noise maxima ahead of the reciprocal lattice spots.
    shell = np.floor(radius_bins).astype(np.int32)
    radial_median = np.ones(int(shell.max()) + 1, dtype=np.float64)
    for radius in range(len(radial_median)):
        values_in_shell = power[shell == radius]
        if values_in_shell.size:
            radial_median[radius] = np.median(values_in_shell)
    positive_background = radial_median[radial_median > 0]
    background_floor = (
        float(np.median(positive_background)) * 1e-6
        if positive_background.size
        else np.finfo(np.float64).tiny
    )
    whitened_power = power / np.maximum(radial_median[shell], background_floor)
    local_maxima = whitened_power == maximum_filter(whitened_power, size=7, mode="nearest")
    half_plane = (yy > 0) | ((yy == 0) & (xx > 0))
    usable = (
        local_maxima
        & half_plane
        & (radius_bins >= 4.0)
        & (radius_frequency < 0.45)
        & (power > 0)
    )
    indices = np.flatnonzero(usable)
    if not len(indices):
        return []
    raw_peak_power = power.ravel()[indices]
    strongest_power = float(raw_peak_power.max())
    eligible = indices[raw_peak_power >= strongest_power * 1e-3]
    ordered = eligible[np.argsort(whitened_power.ravel()[eligible])[::-1]]
    strongest_prominence = float(whitened_power.ravel()[ordered[0]])
    selected: list[dict[str, float]] = []
    selected_bins: list[tuple[float, float]] = []
    for flat_index in ordered:
        row, column = np.unravel_index(flat_index, power.shape)
        relative_power = float(power[row, column] / strongest_power)
        # FFT noise still contains many statistically local maxima. Keep peaks
        # with at least 0.1% of the strongest raw-power peak; weaker peaks are
        # rarely useful for a small, noisy real-space crop.
        if relative_power < 1e-3:
            continue
        qx, qy = float(xx[row, column]), float(yy[row, column])
        bin_x, bin_y = qx * width, qy * height
        # One broadened spot can create several adjacent local maxima. Keep one
        # representative within a 5-pixel radius in Fourier space.
        if any(np.hypot(bin_x - old_x, bin_y - old_y) < 5.0 for old_x, old_y in selected_bins):
            continue
        selected_bins.append((bin_x, bin_y))
        selected.append(
            {
                "qx_cycles_per_pixel": qx,
                "qy_cycles_per_pixel": qy,
                "relative_power": relative_power,
                "relative_radial_prominence": float(
                    whitened_power[row, column] / strongest_prominence
                ),
                "radial_prominence": float(whitened_power[row, column]),
            }
        )
        if len(selected) >= maximum_peaks:
            break
    return selected


def _projected_reciprocal_metric(
    lattice_matrix_angstrom: list[list[float]] | NDArray[np.generic],
) -> tuple[float, float, float, float, float, float] | None:
    """Return reciprocal lengths/angle and projected direct-cell geometry."""
    lattice = np.asarray(lattice_matrix_angstrom, dtype=np.float64)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        return None
    beam = lattice[2].copy()
    beam_norm = float(np.linalg.norm(beam))
    if beam_norm <= 1e-10:
        return None
    beam /= beam_norm
    direct_a = lattice[0] - np.dot(lattice[0], beam) * beam
    direct_b = lattice[1] - np.dot(lattice[1], beam) * beam
    length_a = float(np.linalg.norm(direct_a))
    length_b = float(np.linalg.norm(direct_b))
    if min(length_a, length_b) <= 1e-10:
        return None
    cosine = float(np.clip(np.dot(direct_a, direct_b) / (length_a * length_b), -1, 1))
    gamma = float(np.arccos(cosine))
    sine = float(np.sin(gamma))
    if abs(sine) <= 1e-8:
        return None
    reciprocal_a = 1.0 / (length_a * sine)
    reciprocal_b = 1.0 / (length_b * sine)
    acute_angle = min(gamma, np.pi - gamma)
    return (
        reciprocal_a,
        reciprocal_b,
        acute_angle,
        length_a,
        length_b,
        float(np.degrees(gamma)),
    )


def score_candidate_lattice(
    reciprocal_peaks: list[dict[str, float]],
    lattice_matrix_angstrom: list[list[float]] | NDArray[np.generic],
) -> dict[str, Any]:
    """Compare observed and candidate reciprocal-lattice shapes.

    The score is the smallest Euclidean error in log peak-length ratio and
    reciprocal-vector angle (radians). Lower is a closer shape match. Unknown
    rotation, reflection and uniform image scale are nuisance variables. The
    implied scale is returned for inspection but does not affect the score.
    """
    metric = _projected_reciprocal_metric(lattice_matrix_angstrom)
    if metric is None:
        return {
            "lattice_shape_error": None,
            "estimated_pixels_per_angstrom": None,
            "matched_reciprocal_angle_degree": None,
            "matched_frequency_pair_cycles_per_pixel": None,
            "projected_a_angstrom": None,
            "projected_b_angstrom": None,
            "projected_gamma_degree": None,
        }
    reciprocal_a, reciprocal_b, candidate_angle, projected_a, projected_b, projected_gamma = metric
    if len(reciprocal_peaks) < 2:
        return {
            "lattice_shape_error": None,
            "estimated_pixels_per_angstrom": None,
            "matched_reciprocal_angle_degree": None,
            "matched_frequency_pair_cycles_per_pixel": None,
            "projected_a_angstrom": projected_a,
            "projected_b_angstrom": projected_b,
            "projected_gamma_degree": projected_gamma,
        }
    candidate_ratio = max(reciprocal_a, reciprocal_b) / min(reciprocal_a, reciprocal_b)
    candidate_geomean = float(np.sqrt(reciprocal_a * reciprocal_b))
    best: tuple[float, float, float, float, float, float] | None = None
    for first, second in combinations(reciprocal_peaks, 2):
        q1 = float(np.hypot(first["qx_cycles_per_pixel"], first["qy_cycles_per_pixel"]))
        q2 = float(np.hypot(second["qx_cycles_per_pixel"], second["qy_cycles_per_pixel"]))
        if min(q1, q2) <= 1e-10:
            continue
        vector1 = np.asarray(
            [first["qx_cycles_per_pixel"], first["qy_cycles_per_pixel"]]
        )
        vector2 = np.asarray(
            [second["qx_cycles_per_pixel"], second["qy_cycles_per_pixel"]]
        )
        cosine = float(
            np.clip(abs(np.dot(vector1, vector2) / (q1 * q2)), 0.0, 1.0)
        )
        observed_angle = float(np.arccos(cosine))
        observed_ratio = max(q1, q2) / min(q1, q2)
        log_ratio_error = float(np.log(observed_ratio / candidate_ratio))
        angle_error = float(observed_angle - candidate_angle)
        error = float(np.hypot(log_ratio_error, angle_error))
        observed_geomean = float(np.sqrt(q1 * q2))
        pixels_per_angstrom = candidate_geomean / observed_geomean
        pair_strength = float(
            np.sqrt(first["relative_power"] * second["relative_power"])
        )
        candidate_result = (
            error,
            pixels_per_angstrom,
            observed_angle,
            pair_strength,
            q1,
            q2,
        )
        if best is None or candidate_result[0] < best[0]:
            best = candidate_result
    if best is None:
        return {
            "lattice_shape_error": None,
            "estimated_pixels_per_angstrom": None,
            "matched_reciprocal_angle_degree": None,
            "matched_frequency_pair_cycles_per_pixel": None,
            "projected_a_angstrom": projected_a,
            "projected_b_angstrom": projected_b,
            "projected_gamma_degree": projected_gamma,
        }
    return {
        "lattice_shape_error": best[0],
        "estimated_pixels_per_angstrom": best[1],
        "matched_reciprocal_angle_degree": float(np.degrees(best[2])),
        "matched_frequency_pair_cycles_per_pixel": [best[4], best[5]],
        "matched_peak_pair_relative_strength": best[3],
        "projected_a_angstrom": projected_a,
        "projected_b_angstrom": projected_b,
        "projected_gamma_degree": projected_gamma,
    }
