"""Read sensor axes, compute magnitudes, then synchronize and filter magnitudes.

Selected offline pipeline: acceleration 5 Hz, gyro 10 Hz, order 4, at 100 Hz.
When Gravity.csv exists, an arm_angle_deg column is added (see orientation.py).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from .io import SensorStream, load_recording, load_sensor
from .orientation import ARM_ANGLE_COLUMN, arm_angle_deg


# The only sensor inputs for segmentation, feature extraction, classification,
# and counting. Time/edge flags are metadata and must not become model features.
MAGNITUDE_COLUMNS = ("accel_magnitude", "gyro_magnitude")
OUTPUT_COLUMNS = ("seconds_elapsed", *MAGNITUDE_COLUMNS, "edge_affected")


@dataclass(frozen=True)
class ProcessingConfig:
    sample_rate_hz: float = 100.0
    max_gap_s: float = 0.05
    accel_cutoff_hz: float = 5.0
    gyro_cutoff_hz: float = 10.0
    butter_order: int = 4
    edge_margin_s: float = 0.5

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if max(self.gyro_cutoff_hz, self.accel_cutoff_hz) >= self.sample_rate_hz / 2:
            raise ValueError("Both cutoff frequencies must be below the output Nyquist frequency")
        if not isinstance(self.butter_order, int):
            raise ValueError("Butterworth order must be an integer")


def _resample(stream: SensorStream, grid: np.ndarray, target_fs: float):
    """Compute raw magnitude first; all interpolation/filtering is scalar."""
    native_fs = stream.quality["median_hz"]
    anti_alias = native_fs > target_fs * (1 + 1e-6)
    magnitude, time = np.linalg.norm(stream.axes, axis=1), stream.time
    if anti_alias:
        # First regularize timing; digital filters assume uniform sampling.
        native_grid = time[0] + np.arange(
            int(np.floor((time[-1] - time[0]) * native_fs)) + 1) / native_fs
        uniform = np.interp(native_grid, time, magnitude)
        sos = signal.butter(6, 0.45 * target_fs, fs=native_fs, output="sos")
        uniform = signal.sosfiltfilt(sos, uniform)
        # Append the final original time with the last filtered value only when
        # needed for endpoint interpolation, over less than one native interval.
        time = np.append(native_grid, stream.time[-1]) if native_grid[-1] < stream.time[-1] else native_grid
        magnitude = np.append(uniform, uniform[-1]) if len(time) > len(uniform) else uniform
    return np.interp(grid, time, magnitude), anti_alias


def synchronize(streams: dict, config: ProcessingConfig):
    """Align raw magnitudes on the shared elapsed-time span; preserve time origin."""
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
        magnitude, anti_alias = _resample(stream, grid, config.sample_rate_hz)
        frame[f"{name}_magnitude"] = magnitude
        quality[name] = dict(stream.quality, anti_alias_applied=anti_alias,
                             trimmed_start_s=float(start - stream.time[0]),
                             trimmed_end_s=float(stream.time[-1] - grid[-1]))
    return frame, quality


def butterworth_filter(values: np.ndarray, cutoff_hz: float,
                       sample_rate_hz: float = 100.0, order: int = 4) -> np.ndarray:
    """Low-pass a magnitude signal using offline forward/backward SOS."""
    sos = signal.butter(order, cutoff_hz, fs=sample_rate_hz, output="sos")
    return signal.sosfiltfilt(sos, values, axis=0)


# Alternative smoothers, compared against Butterworth in
# scripts/experiment_detection.py. Window sizes are in samples at 100 Hz.

def median_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Running median: removes isolated spikes while keeping sharp edges."""
    if window < 1 or window % 2 == 0:
        raise ValueError("Median window must be a positive odd number of samples")
    return ndimage.median_filter(np.asarray(values, dtype=float), size=window, mode="nearest")


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centered running mean over window samples."""
    if window < 1:
        raise ValueError("Moving-average window must be at least one sample")
    return ndimage.uniform_filter1d(np.asarray(values, dtype=float), size=window, mode="nearest")


def ema_smooth(values: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average; causal (uses only past samples), so it works live.

    alpha in (0, 1]: higher follows the signal faster, lower smooths more.
    """
    if not 0 < alpha <= 1:
        raise ValueError("EMA alpha must be in (0, 1]")
    values = np.asarray(values, dtype=float)
    smoothed, _ = signal.lfilter([alpha], [1, alpha - 1], values, zi=[(1 - alpha) * values[0]])
    return smoothed


def filter_frame(frame: pd.DataFrame, config: ProcessingConfig) -> pd.DataFrame:
    """Smooth only magnitudes and export only magnitudes plus timing metadata."""
    result = frame.loc[:, ["seconds_elapsed", *MAGNITUDE_COLUMNS]].copy()
    for sensor, cutoff in (("accel", config.accel_cutoff_hz),
                           ("gyro", config.gyro_cutoff_hz)):
        column = f"{sensor}_magnitude"
        result[column] = butterworth_filter(frame[column].to_numpy(), cutoff,
                                            config.sample_rate_hz, config.butter_order)
    times = result.seconds_elapsed.to_numpy()
    result["edge_affected"] = ((times - times[0] < config.edge_margin_s) |
                               (times[-1] - times < config.edge_margin_s))
    return result.loc[:, list(OUTPUT_COLUMNS)]


def read_and_filter_recording(directory: Path, config: ProcessingConfig | None = None):
    """Read original CSVs and return smoothed magnitudes and timing QA.

    Uses seconds_elapsed, keeps only the shared sensor span, rejects invalid
    values/large gaps, and never modifies source files. Axes are only used to
    calculate raw magnitudes before any resampling or smoothing. No labels are required.
    """
    config = config or ProcessingConfig()
    streams = load_recording(Path(directory), max_gap_s=config.max_gap_s)
    aligned, quality = synchronize(streams, config)
    result = filter_frame(aligned, config)
    gravity_path = Path(directory) / "Gravity.csv"
    if gravity_path.is_file():
        # Arm angle is an extra column after the standard outputs; magnitude-only
        # readers select OUTPUT_COLUMNS by name and are unaffected.
        gravity = load_sensor(gravity_path, max_gap_s=config.max_gap_s)
        result[ARM_ANGLE_COLUMN] = arm_angle_deg(gravity, result.seconds_elapsed.to_numpy())
    return result, quality
