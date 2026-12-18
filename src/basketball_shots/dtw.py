"""Dynamic time warping (DTW) shape matching for shot candidates.

DTW measures how similar two curves are while allowing one to be stretched or
squeezed in time, so a slightly faster or slower shot still matches the shape
of a typical shot. Windows are divided by their own peak value first, so the
comparison is about shape, not about how hard a particular player shoots.
"""

import numpy as np

WINDOW_HALF_SAMPLES = 75   # +-0.75 s around the peak at 100 Hz
DOWNSAMPLE = 2             # compare at 50 Hz to keep DTW fast


def shot_window(values: np.ndarray, index: int, half: int = WINDOW_HALF_SAMPLES,
                downsample: int = DOWNSAMPLE) -> np.ndarray:
    """Peak-normalized window around index; edge-padded so every window has equal length."""
    padded = np.pad(np.asarray(values, dtype=float), half, mode="edge")
    # Step outward from the peak so the peak sample itself is always included.
    steps = half // downsample
    offsets = np.arange(-steps, steps + 1) * downsample
    window = padded[index + half + offsets]
    peak = window.max()
    if peak <= 0:
        raise ValueError("Window has no positive peak to normalize by")
    return window / peak


def build_template(windows) -> np.ndarray:
    """Average shot shape from a list of equal-length normalized windows."""
    windows = np.asarray(list(windows), dtype=float)
    if windows.ndim != 2 or len(windows) == 0:
        raise ValueError("Need at least one equal-length window to build a template")
    return windows.mean(axis=0)


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 10) -> float:
    """DTW distance with a Sakoe-Chiba band, divided by the warping path length.

    band limits how far (in samples) the alignment may shift; 10 samples at
    50 Hz = 0.2 s. Returns the mean absolute difference along the best path.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    band = max(band, abs(n - m))
    cost = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            options = (cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
            k = int(np.argmin(options))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            cost[i, j] = abs(a[i - 1] - b[j - 1]) + options[k]
            steps[i, j] = steps[prev] + 1
    return float(cost[n, m] / steps[n, m])
