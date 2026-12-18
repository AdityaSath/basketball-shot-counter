"""Load sensor axes explicitly by name and fail clearly on unsafe input."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SensorStream:
    time: np.ndarray
    axes: np.ndarray
    quality: dict


def load_sensor(path: Path, max_gap_s: float = 0.05) -> SensorStream:
    """Return elapsed seconds and x/y/z without changing exported units.

    Epoch timestamps are deliberately not loaded as floating-point values.
    Missing values, unordered/duplicate times, and large gaps are rejected rather
    than silently filled, sorted, or interpolated across.
    """
    path = Path(path)
    columns = ["seconds_elapsed", "x", "y", "z"]
    frame = pd.read_csv(path, usecols=columns, encoding="utf-8-sig")
    values = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if len(values) < 32:
        raise ValueError(f"{path}: need at least 32 samples for preprocessing")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: missing or nonfinite time/axis values")
    times, axes = values[:, 0], values[:, 1:]
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError(f"{path}: timestamps must be strictly increasing (no duplicates)")
    if np.max(dt) > max_gap_s:
        raise ValueError(f"{path}: gap {np.max(dt):.4f}s exceeds {max_gap_s}s; "
                         "split the recording or review it before processing")
    median_dt = float(np.median(dt))
    magnitude = np.linalg.norm(axes, axis=1)
    quality = {
        "samples": len(values), "start_s": float(times[0]), "end_s": float(times[-1]),
        "median_hz": 1 / median_dt, "median_interval_s": median_dt,
        "max_gap_s": float(np.max(dt)), "interval_std_s": float(np.std(dt)),
        "magnitude_min": float(magnitude.min()), "magnitude_max": float(magnitude.max()),
        "magnitude_mean": float(magnitude.mean()), "magnitude_std": float(magnitude.std()),
    }
    return SensorStream(times, axes, quality)


def load_recording(directory: Path, max_gap_s: float = 0.05) -> dict:
    return {name: load_sensor(Path(directory) / filename, max_gap_s)
            for name, filename in (("accel", "Accelerometer.csv"),
                                   ("gyro", "Gyroscope.csv"))}


def load_labels(path: Path) -> pd.DataFrame:
    """Recording labels (recording_id, participant, shot_type, label_source).

    Blank participant means unknown. Labels are for organizing plots and
    evaluation only; detection never reads them.
    """
    labels = pd.read_csv(path, dtype=str).fillna("")
    required = {"recording_id", "participant", "shot_type"}
    if not required <= set(labels.columns):
        raise ValueError(f"{path}: needs columns {sorted(required)}")
    if labels.recording_id.duplicated().any():
        raise ValueError(f"{path}: duplicate recording_id")
    return labels
