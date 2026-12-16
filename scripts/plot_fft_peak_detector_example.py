"""Save a reproducible noisy synthetic example for FFT peak detection."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from symmetrystem.lattice_matching import estimate_reciprocal_peaks

OUTPUT = Path("reports/structural_library/fft_peak_detector_synthetic.png")


def main() -> None:
    """Render a known triangular lattice and detected reciprocal peaks."""
    size = 256
    y, x = np.indices((size, size), dtype=np.float64)
    q_a = np.asarray([1 / 32, -1 / (32 * np.sqrt(3))])
    q_b = np.asarray([0.0, 1 / (16 * np.sqrt(3))])
    image = (
        np.cos(2 * np.pi * (q_a[0] * x + q_a[1] * y))
        + np.cos(2 * np.pi * (q_b[0] * x + q_b[1] * y))
    )
    rng = np.random.default_rng(17)
    image += 0.25 * rng.normal(size=image.shape) + 0.2 * x / size
    peaks = estimate_reciprocal_peaks(image)

    window = np.outer(np.hanning(size), np.hanning(size))
    power = np.abs(np.fft.fftshift(np.fft.fft2((image - image.mean()) * window))) ** 2
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Synthetic triangular lattice + noise")
    axes[0].set_axis_off()
    axes[1].imshow(np.log1p(power), cmap="magma", origin="upper")
    for rank, peak in enumerate(peaks, start=1):
        px = peak["qx_cycles_per_pixel"] * size + size / 2
        py = peak["qy_cycles_per_pixel"] * size + size / 2
        axes[1].scatter(px, py, s=95, facecolors="none", edgecolors="cyan", linewidths=1.5)
        axes[1].annotate(str(rank), (px, py), color="white", xytext=(5, 4), textcoords="offset points")
    axes[1].set_xlim(size * 0.25, size * 0.75)
    axes[1].set_ylim(size * 0.75, size * 0.25)
    axes[1].set_title(f"Raw FFT, updated peak picks ({len(peaks)} directions)")
    axes[1].set_xlabel("Horizontal frequency bin")
    axes[1].set_ylabel("Vertical frequency bin")
    figure.tight_layout()
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(f"Saved {OUTPUT} with {len(peaks)} detected reciprocal directions.")


if __name__ == "__main__":
    main()
