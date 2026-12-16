"""Small image-only feature groups for CPU baseline classifiers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from symmetrystem.pics import detect_and_integrate_columns

INTENSITY_STATISTIC_NAMES = (
    "mean",
    "standard_deviation",
    "minimum",
    "percentile_05",
    "percentile_25",
    "median",
    "percentile_75",
    "percentile_95",
    "maximum",
)
INTENSITY_HISTOGRAM_BINS = 16
RADIAL_SPECTRUM_BINS = 24
ANGULAR_HARMONICS = (2, 4, 6, 8)
PAIR_DISTANCE_BINS = 12
PAIR_DISTANCE_MAX_FRACTION = 0.5
PROFILE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def image_feature_groups(image: NDArray[np.generic]) -> dict[str, NDArray[np.float64]]:
    """Compute deterministic image-only intensity, spectrum, geometry and PICS features.

    Input is one finite 2D grayscale image in its original encoded intensity units.
    Intensity statistics and histogram retain those units. The radial FFT power
    profile and PICS relative-intensity quantiles are separately normalized shape
    descriptors; raw intensity information remains available in the other group.
    """
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 16 or not np.isfinite(values).all():
        raise ValueError("image must be a finite 2D array at least 16 by 16 pixels")

    intensity = _intensity_features(values)
    spectral = _radial_spectrum_features(values)
    angular = _angular_spectrum_features(values)
    geometry, pics, pair_distance = _column_features(values)
    return {
        "intensity": intensity,
        "spectral": spectral,
        "angular": angular,
        "geometry": geometry,
        "pics": pics,
        "pair_distance": pair_distance,
        "combined": np.concatenate(
            (intensity, spectral, angular, geometry, pics, pair_distance)
        ),
    }


def feature_names() -> dict[str, list[str]]:
    """Return stable feature names in the same order as image_feature_groups."""
    intensity = [f"intensity_{name}" for name in INTENSITY_STATISTIC_NAMES]
    intensity.extend(f"histogram_bin_{index:02d}" for index in range(INTENSITY_HISTOGRAM_BINS))
    spectral = ["log_total_spectral_power"] + [
        f"radial_spectral_energy_{index:02d}" for index in range(RADIAL_SPECTRUM_BINS)
    ]
    angular = [f"global_angular_harmonic_m{harmonic}" for harmonic in ANGULAR_HARMONICS]
    geometry = ["detected_peak_count", "integrated_column_count", "discarded_edge_count"]
    geometry.extend(f"nearest_neighbor_fraction_q{int(q * 100):02d}" for q in PROFILE_QUANTILES)
    pics = ["pics_detection_failed"] + [
        f"log_relative_pics_q{int(q * 100):02d}" for q in PROFILE_QUANTILES
    ]
    pair_distance = [
        f"pair_distance_bin_{index:02d}" for index in range(PAIR_DISTANCE_BINS)
    ]
    return {
        "intensity": intensity,
        "spectral": spectral,
        "angular": angular,
        "geometry": geometry,
        "pics": pics,
        "pair_distance": pair_distance,
        "combined": intensity + spectral + angular + geometry + pics + pair_distance,
    }


def _intensity_features(image: NDArray[np.float64]) -> NDArray[np.float64]:
    percentiles = np.percentile(image, [5, 25, 50, 75, 95])
    statistics = np.asarray(
        [
            image.mean(),
            image.std(),
            image.min(),
            *percentiles,
            image.max(),
        ],
        dtype=np.float64,
    )
    histogram, _ = np.histogram(image, bins=INTENSITY_HISTOGRAM_BINS, range=(0, 256))
    histogram = histogram.astype(np.float64) / image.size
    return np.concatenate((statistics, histogram))


def _radial_spectrum_features(image: NDArray[np.float64]) -> NDArray[np.float64]:
    centered = image - float(image.mean())
    transform = np.fft.fftshift(np.fft.fft2(centered))
    power = np.abs(transform) ** 2
    row_frequency = np.fft.fftshift(np.fft.fftfreq(image.shape[0]))
    column_frequency = np.fft.fftshift(np.fft.fftfreq(image.shape[1]))
    rows, columns = np.meshgrid(row_frequency, column_frequency, indexing="ij")
    radius = np.sqrt(rows**2 + columns**2)
    power[radius == 0] = 0.0
    maximum_radius = float(np.sqrt(0.5**2 + 0.5**2))
    bin_index = np.minimum(
        (radius / maximum_radius * RADIAL_SPECTRUM_BINS).astype(np.int64),
        RADIAL_SPECTRUM_BINS - 1,
    )
    spectral_energy = np.bincount(
        bin_index.ravel(),
        weights=power.ravel(),
        minlength=RADIAL_SPECTRUM_BINS,
    ).astype(np.float64)
    total = float(spectral_energy.sum())
    relative = spectral_energy / total if total > 0 else np.zeros_like(spectral_energy)
    return np.concatenate(([np.log1p(total)], relative))


def _angular_spectrum_features(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """Measure rotationally invariant angular harmonics of Fourier power.

    Each value is the magnitude of a Fourier angular moment divided by the
    power in its radial frequency annulus. Magnitudes remove image orientation;
    even harmonic orders also make the descriptor invariant to reflection.
    """
    centered = image - float(image.mean())
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    row_frequency = np.fft.fftshift(np.fft.fftfreq(image.shape[0]))
    column_frequency = np.fft.fftshift(np.fft.fftfreq(image.shape[1]))
    rows, columns = np.meshgrid(row_frequency, column_frequency, indexing="ij")
    radius = np.sqrt(rows**2 + columns**2)
    angle = np.arctan2(rows, columns)
    # The even-sized DFT has a -0.5 Nyquist row/column without a +0.5 partner.
    # Excluding that boundary avoids a preferred axis under right-angle rotations.
    nyquist_boundary = np.isclose(np.abs(rows), 0.5) | np.isclose(np.abs(columns), 0.5)
    power[(radius == 0) | nyquist_boundary] = 0.0
    total = float(power.sum())
    if total == 0:
        return np.zeros(len(ANGULAR_HARMONICS), dtype=np.float64)
    moments = [
        abs(np.sum(power * np.exp(1j * harmonic * angle))) / total
        for harmonic in ANGULAR_HARMONICS
    ]
    return np.asarray(moments, dtype=np.float64)


def _column_features(
    image: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    try:
        measurements = detect_and_integrate_columns(image, threshold_fraction=0.35)
    except ValueError:
        geometry = np.zeros(3 + len(PROFILE_QUANTILES), dtype=np.float64)
        pics = np.zeros(1 + len(PROFILE_QUANTILES), dtype=np.float64)
        pair_distance = np.zeros(PAIR_DISTANCE_BINS, dtype=np.float64)
        pics[0] = 1.0
        return geometry, pics, pair_distance

    if len(measurements.centers_pixel) > 1:
        distances = cdist(measurements.centers_pixel, measurements.centers_pixel)
        pairwise = distances[np.triu_indices(len(measurements.centers_pixel), k=1)]
        pair_histogram = _pair_distance_histogram(pairwise, image.shape)
        distances = distances.copy()
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1) / float(max(image.shape))
    else:
        nearest = np.zeros(1, dtype=np.float64)
        pair_histogram = np.zeros(PAIR_DISTANCE_BINS, dtype=np.float64)
    geometry = np.asarray(
        [
            measurements.detected_peak_count,
            len(measurements.integrated_signal),
            measurements.discarded_edge_count,
            *np.quantile(nearest, PROFILE_QUANTILES),
        ],
        dtype=np.float64,
    )
    relative_signal = measurements.integrated_signal / np.median(
        measurements.integrated_signal
    )
    log_relative = np.log(relative_signal)
    pics = np.concatenate(([0.0], np.quantile(log_relative, PROFILE_QUANTILES)))
    return geometry, pics, pair_histogram


def _pair_distance_histogram(
    distances_pixel: NDArray[np.float64],
    image_shape: tuple[int, ...],
) -> NDArray[np.float64]:
    """Summarize detected-column pair distances as fractions of image size."""
    normalized = np.asarray(distances_pixel, dtype=np.float64) / float(max(image_shape))
    selected = normalized[normalized <= PAIR_DISTANCE_MAX_FRACTION]
    if not len(selected):
        return np.zeros(PAIR_DISTANCE_BINS, dtype=np.float64)
    histogram, _ = np.histogram(
        selected,
        bins=PAIR_DISTANCE_BINS,
        range=(0.0, PAIR_DISTANCE_MAX_FRACTION),
    )
    return histogram.astype(np.float64) / len(selected)


def combine_feature_groups(
    feature_groups: Mapping[str, NDArray[np.float64]],
    group_names: tuple[str, ...],
) -> NDArray[np.float64]:
    """Concatenate named feature groups in the requested deterministic order."""
    if not group_names:
        raise ValueError("at least one image feature group is required")
    missing = [name for name in group_names if name not in feature_groups]
    if missing:
        raise ValueError(f"unknown image feature groups: {missing}")
    return np.concatenate([np.asarray(feature_groups[name], dtype=np.float64) for name in group_names])
