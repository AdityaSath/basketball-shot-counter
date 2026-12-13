"""Independent shot-count estimates from smoothed accel/gyro magnitudes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .preprocessing import MAGNITUDE_COLUMNS, OUTPUT_COLUMNS


SHOT_TYPES = ("layup", "free_throw", "three_pointer")


def find_layup_peaks(values: np.ndarray, column: str):
    """Initial layup parameters; allow more closely spaced attempts."""
    if column == "accel_magnitude":
        return find_peaks(values, height=5, distance=200, prominence=5)
    return find_peaks(values, height=3, distance=200, prominence=1.5)


def find_free_throw_peaks(values: np.ndarray, column: str):
    """Initial free-throw parameters; stronger peaks and longer separation."""
    if column == "accel_magnitude":
        return find_peaks(values, height=8, distance=300, prominence=6)
    return find_peaks(values, height=3, distance=300, prominence=2)


def find_three_pointer_peaks(values: np.ndarray, column: str):
    """Initial three-pointer parameters; emphasize strong, separated attempts."""
    if column == "accel_magnitude":
        return find_peaks(values, height=10, distance=350, prominence=8)
    return find_peaks(values, height=4, distance=350, prominence=2.5)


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


def detect_peaks(frame: pd.DataFrame, column: str, shot_type: str,
                 include_edges: bool = False) -> PeakReading:
    """Count each accepted local maximum once, independently for one magnitude.

    Shot type selects one of the three routines above. Edit their find_peaks
    arguments directly; no parameters are calculated from the input signal.
    Flagged leading/trailing edge samples are cropped before peak detection.
    """
    if column not in MAGNITUDE_COLUMNS:
        raise ValueError(f"Counting accepts only magnitude channels: {MAGNITUDE_COLUMNS}")
    if shot_type not in SHOT_TYPES:
        raise ValueError(f"Provide a shot_type from {SHOT_TYPES}; received {shot_type!r}")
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
    if shot_type == "layup":
        indices, properties = find_layup_peaks(values, column)
    elif shot_type == "free_throw":
        indices, properties = find_free_throw_peaks(values, column)
    else:
        indices, properties = find_three_pointer_peaks(values, column)
    indices = indices + start
    return PeakReading(indices=indices,
                       times_s=frame.seconds_elapsed.to_numpy()[indices],
                       heights=properties["peak_heights"],
                       prominences=properties["prominences"])


def count_recording(path: Path, shot_type: str, include_edges: bool = False) -> dict:
    """Return session identity, duration, and separate accel/gyro peak readings.

    The caller supplies the shot type, eventually from classifier predictions.
    This function never infers it from a filename or imposes a target count.
    """
    frame = pd.read_csv(path, usecols=list(OUTPUT_COLUMNS))
    validate_frame(frame)
    return {
        "session": Path(path).stem,
        "shot_type": shot_type,
        "duration_s": float(frame.seconds_elapsed.iloc[-1] - frame.seconds_elapsed.iloc[0]),
        "accel": detect_peaks(frame, "accel_magnitude", shot_type, include_edges),
        "gyro": detect_peaks(frame, "gyro_magnitude", shot_type, include_edges),
    }
