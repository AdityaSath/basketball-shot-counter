"""Shared synchronization, resampling, filtering, and diagnostic functions.

All smoothers here use future samples and are intended for offline recordings.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from .io import SensorStream


AXES = [f"{sensor}_{axis}" for sensor in ("accel", "gyro") for axis in "xyz"]
METHODS = ("none", "moving_average", "median", "savgol", "butterworth")


@dataclass(frozen=True)
class ProcessingConfig:
    sample_rate_hz: float = 100.0
    max_gap_s: float = 0.05
    average_window_s: float = 0.11
    median_window_s: float = 0.05
    savgol_window_s: float = 0.11
    savgol_polyorder: int = 3
    cutoff_hz: float = 10.0
    accel_cutoff_hz: float = 5.0
    butter_order: int = 4
    edge_margin_s: float = 0.5

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if max(self.cutoff_hz, self.accel_cutoff_hz) >= self.sample_rate_hz / 2:
            raise ValueError("Both cutoff frequencies must be below the output Nyquist frequency")
        if not isinstance(self.butter_order, int) or not isinstance(self.savgol_polyorder, int):
            raise ValueError("Filter orders must be integers")
        if self.savgol_polyorder >= odd_window(self.savgol_window_s, self.sample_rate_hz):
            raise ValueError("Savitzky–Golay polynomial order must be less than window length")


def odd_window(seconds: float, fs: float) -> int:
    """Use the closest rounded sample count, increased to an odd number."""
    count = max(3, int(round(seconds * fs)))
    return count if count % 2 else count + 1


def _interpolate_axes(time, axes, grid):
    return np.column_stack([np.interp(grid, time, axes[:, i]) for i in range(3)])


def _resample(stream: SensorStream, grid: np.ndarray, target_fs: float):
    native_fs = stream.quality["median_hz"]
    anti_alias = native_fs > target_fs * (1 + 1e-6)
    axes, time = stream.axes, stream.time
    if anti_alias:
        # First regularize timing; digital filters assume uniform sampling.
        native_grid = time[0] + np.arange(
            int(np.floor((time[-1] - time[0]) * native_fs)) + 1) / native_fs
        uniform = _interpolate_axes(time, axes, native_grid)
        sos = signal.butter(6, 0.45 * target_fs, fs=native_fs, output="sos")
        uniform = signal.sosfiltfilt(sos, uniform, axis=0)
        # Append the final original time with the last filtered value only when
        # needed for endpoint interpolation, over less than one native interval.
        time = np.append(native_grid, stream.time[-1]) if native_grid[-1] < stream.time[-1] else native_grid
        axes = np.vstack([uniform, uniform[-1]]) if len(time) > len(uniform) else uniform
    return _interpolate_axes(time, axes, grid), anti_alias


def synchronize(streams: dict, config: ProcessingConfig):
    """Common elapsed-time grid on the sensors' shared span; no zero time reset."""
    start = max(s.time[0] for s in streams.values())
    end = min(s.time[-1] for s in streams.values())
    count = int(np.floor((end - start) * config.sample_rate_hz)) + 1
    if count < 32:
        raise ValueError("Sensor overlap is too short for preprocessing")
    grid = start + np.arange(count) / config.sample_rate_hz
    frame = pd.DataFrame({"seconds_elapsed": grid})
    quality = {}
    for name in ("accel", "gyro"):
        stream = streams[name]
        axes, anti_alias = _resample(stream, grid, config.sample_rate_hz)
        for i, axis in enumerate("xyz"):
            frame[f"{name}_{axis}"] = axes[:, i]
        quality[name] = dict(stream.quality, anti_alias_applied=anti_alias,
                             trimmed_start_s=float(start - stream.time[0]),
                             trimmed_end_s=float(stream.time[-1] - grid[-1]))
    return frame, quality


def smooth(values: np.ndarray, method: str, config: ProcessingConfig) -> np.ndarray:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if method == "none":
        return values.copy()
    if method == "butterworth":
        sos = signal.butter(config.butter_order, config.cutoff_hz,
                            fs=config.sample_rate_hz, output="sos")
        return signal.sosfiltfilt(sos, values, axis=0)
    window_s = {"moving_average": config.average_window_s,
                "median": config.median_window_s, "savgol": config.savgol_window_s}[method]
    window = odd_window(window_s, config.sample_rate_hz)
    if window > len(values):
        raise ValueError(f"{method}: {window}-sample window exceeds recording length")
    if method == "moving_average":
        return ndimage.uniform_filter1d(values, size=window, axis=0, mode="reflect")
    if method == "median":
        return ndimage.median_filter(values, size=(window, 1), mode="reflect")
    return signal.savgol_filter(values, window, config.savgol_polyorder, axis=0, mode="interp")


def process_frame(frame: pd.DataFrame, method: str, config: ProcessingConfig):
    result = frame.copy()
    for sensor in ("accel", "gyro"):
        columns = [f"{sensor}_{a}" for a in "xyz"]
        sensor_config = (replace(config, cutoff_hz=config.accel_cutoff_hz)
                         if sensor == "accel" and method == "butterworth" else config)
        result[columns] = smooth(frame[columns].to_numpy(), method, sensor_config)
    for sensor in ("accel", "gyro"):
        result[f"{sensor}_magnitude"] = np.linalg.norm(
            result[[f"{sensor}_{a}" for a in "xyz"]].to_numpy(), axis=1)
    times = result.seconds_elapsed.to_numpy()
    result["edge_affected"] = ((times - times[0] < config.edge_margin_s) |
                               (times[-1] - times < config.edge_margin_s))
    return result


def diagnostics(baseline: pd.DataFrame, processed: pd.DataFrame, fs: float):
    """Descriptive distortion metrics, not estimates of noise or shot accuracy."""
    rows = []
    interior = ~processed.edge_affected.to_numpy()
    if interior.sum() < 32:
        raise ValueError("Not enough interior samples after excluding filter edges")
    for sensor in ("accel", "gyro"):
        columns = [f"{sensor}_{a}" for a in "xyz"]
        before = baseline.loc[interior, columns].to_numpy()
        after = processed.loc[interior, columns].to_numpy()
        freq, power = signal.welch(after, fs=fs, nperseg=min(256, len(after)), axis=0)
        power = power.sum(axis=1)
        total = float(power.sum())
        magnitude_before = np.linalg.norm(before, axis=1)
        magnitude_after = np.linalg.norm(after, axis=1)
        peak_before = float(magnitude_before.max())
        rough_before = float(np.sqrt(np.mean(np.diff(before, axis=0) ** 2)))
        rough_after = float(np.sqrt(np.mean(np.diff(after, axis=0) ** 2)))
        rows.append({
            "sensor": sensor, "interior_samples": len(after),
            "rms_change": float(np.sqrt(np.mean((after - before) ** 2))),
            "sample_difference_rms": rough_after,
            "roughness_ratio": rough_after / rough_before if rough_before else None,
            "peak_magnitude_ratio": float(magnitude_after.max()) / peak_before if peak_before else None,
            "power_fraction_above_15hz": float(power[freq > 15].sum()) / total if total else None,
        })
    return rows
