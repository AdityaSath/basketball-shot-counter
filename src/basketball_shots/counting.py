"""Independent shot-count estimates from smoothed accel/gyro magnitudes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .preprocessing import MAGNITUDE_COLUMNS, OUTPUT_COLUMNS


def find_shot_peaks(values: np.ndarray, column: str):
    """One find_peaks routine for every shot type (layup, free throw, three).

    Detection only decides "is this a shot?"; a later classifier decides the type.
    Distance 200 samples = 2 s, because layups can be about 2.2 s apart.
    Accel width=10 samples (0.1 s) rejects narrow blips; every observed accel
    shot peak is about 14-26 samples wide at half height. Gyro has no width
    rule: some players' gyro shot peaks are only about 10 samples wide, and
    width >= 12 removed real shots. Values chosen by sweeping height,
    prominence, distance, width, and wlen over the development recordings;
    see docs/counting.md.
    """
    if column == "accel_magnitude":
        return find_peaks(values, height=12, distance=200, prominence=10, width=10)
    return find_peaks(values, height=5, distance=200, prominence=5)


# Gyro-duration check: a shot rotates the arm for a sustained time; dribbles,
# gathers and flicks are brief. Literal values, chosen on development data.
GYRO_ACTIVE_LEVEL = 3          # gyro magnitude counted as "arm rotating"
GYRO_WINDOW_SAMPLES = 100      # look +-1 s around each accel peak
GYRO_MIN_ACTIVE_SAMPLES = 30   # need >= 0.3 s of rotation (real shots: 0.36-1.30 s)


@dataclass
class PeakReading:
    indices: np.ndarray
    times_s: np.ndarray
    heights: np.ndarray
    prominences: np.ndarray

    @property
    def count(self) -> int:
        return len(self.indices)


def validate_frame(frame: pd.DataFrame) -> None:
    """Validate input against the pipeline's fixed 100 Hz sampling grid."""
    numeric = frame[["seconds_elapsed", *MAGNITUDE_COLUMNS]].to_numpy(dtype=float)
    if len(numeric) < 3 or not np.isfinite(numeric).all():
        raise ValueError("Need at least three finite samples of time and both magnitudes")
    dt = np.diff(numeric[:, 0])
    if np.any(dt <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    if not np.allclose(dt, 0.01, rtol=1e-3, atol=1e-7):
        raise ValueError("Counting requires 100 Hz smoothed data; run process_data.py first")
    if not pd.api.types.is_bool_dtype(frame["edge_affected"].dtype) or frame["edge_affected"].isna().any():
        raise ValueError("edge_affected must contain boolean values")


def detect_peaks(frame: pd.DataFrame, column: str, include_edges: bool = False) -> PeakReading:
    """Count each accepted local maximum once, independently for one magnitude.

    Uses the single find_shot_peaks routine; edit its find_peaks arguments
    directly. No parameters are calculated from the input signal.
    Flagged leading/trailing edge samples are cropped before peak detection.
    """
    if column not in MAGNITUDE_COLUMNS:
        raise ValueError(f"Counting accepts only magnitude channels: {MAGNITUDE_COLUMNS}")
    validate_frame(frame)
    start, stop = 0, len(frame)
    if not include_edges:
        interior = np.flatnonzero(~frame.edge_affected.to_numpy(dtype=bool))
        if len(interior) == 0:
            return PeakReading(np.array([], dtype=int), np.array([]), np.array([]), np.array([]))
        start, stop = int(interior[0]), int(interior[-1]) + 1
        if frame.edge_affected.iloc[start:stop].any():
            raise ValueError("Edge flags must mark only leading/trailing samples")
    values = frame[column].to_numpy(dtype=float)[start:stop]
    indices, properties = find_shot_peaks(values, column)
    indices = indices + start
    return PeakReading(indices=indices,
                       times_s=frame.seconds_elapsed.to_numpy()[indices],
                       heights=properties["peak_heights"],
                       prominences=properties["prominences"])


def gyro_active_samples(frame: pd.DataFrame, index: int) -> int:
    """Samples within +-1 s of index where gyro magnitude exceeds the active level."""
    gyro = frame.gyro_magnitude.to_numpy(dtype=float)
    window = gyro[max(index - GYRO_WINDOW_SAMPLES, 0):index + GYRO_WINDOW_SAMPLES]
    return int((window > GYRO_ACTIVE_LEVEL).sum())


def confirm_shots(frame: pd.DataFrame, accel: PeakReading) -> PeakReading:
    """Keep accel peaks that come with sustained arm rotation in the gyro.

    The accelerometer finds the spike; the gyro decides whether the arm motion
    lasted long enough to be a shot rather than a dribble or brief flick.
    """
    keep = np.array([gyro_active_samples(frame, i) >= GYRO_MIN_ACTIVE_SAMPLES
                     for i in accel.indices], dtype=bool)
    return PeakReading(indices=accel.indices[keep], times_s=accel.times_s[keep],
                       heights=accel.heights[keep], prominences=accel.prominences[keep])


def count_recording(path: Path, include_edges: bool = False) -> dict:
    """Return session identity, duration, accel/gyro peak readings, and confirmed shots.

    "shots" are accel peaks confirmed by sustained gyro rotation (confirm_shots).

    Detection is the same for every shot type; it never reads filenames or
    imposes a target count.
    """
    frame = pd.read_csv(path, usecols=list(OUTPUT_COLUMNS))
    validate_frame(frame)
    accel = detect_peaks(frame, "accel_magnitude", include_edges)
    return {
        "session": Path(path).stem,
        "duration_s": float(frame.seconds_elapsed.iloc[-1] - frame.seconds_elapsed.iloc[0]),
        "accel": accel,
        "gyro": detect_peaks(frame, "gyro_magnitude", include_edges),
        "shots": confirm_shots(frame, accel),
    }
