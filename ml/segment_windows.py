"""Stage 1: cut one fixed-length window around every shot the counter detects.

For each smoothed recording, the shot counter's final shots (accel peak + gyro >= 0.4 s
+ arm >= 60 deg) are the anchors. Each window covers -1.5 s .. +0.99 s around the peak
(250 samples at 100 Hz, peak at index 150) for accel magnitude, gyro magnitude and arm
angle. Raw x/y/z axes are not used. Windows that would run past the recording are
edge-padded (end value repeated) and flagged.

Run from the repository root:  python3 ml/segment_windows.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CLASS_LABELS, CLASSES, LABEL_FILE, ML_DATA, ML_RESULTS, PLAYERS,
                    POST_SAMPLES, PRE_SAMPLES, SAMPLE_RATE, SIGNAL_LABELS, SIGNALS,
                    SMOOTHED_DIR, WINDOW_SAMPLES, window_time_axis)
from basketball_shots.counting import count_recording
from basketball_shots.io import load_labels

DATA_DIR = ML_RESULTS / "00_data"
CLASS_COLORS = {"layup": "#1f77b4", "free_throw": "#ff7f0e", "three_pointer": "#2ca02c"}
WINDOW_COLUMNS = ["window_id", "recording_id", "player", "shot_type", "peak_time_s",
                  "start_s", "end_s", "edge_padded", "recording_detected_count", "peak_height"]


def cut_window(values: np.ndarray, peak_index: int,
               pre: int = PRE_SAMPLES, post: int = POST_SAMPLES):
    """Return (window, edge_padded) for samples [peak-pre, peak+post) of a 1-D or [n, c] array.

    Out-of-range samples repeat the first/last value of the recording.
    """
    n = len(values)
    start, stop = peak_index - pre, peak_index + post
    idx = np.clip(np.arange(start, stop), 0, n - 1)
    return values[idx], bool(start < 0 or stop > n)


def segment_recording(frame: pd.DataFrame, shot_indices, recording_id: str,
                      player: str, shot_type: str):
    """Cut windows around shot_indices (positions in frame). Returns (rows, signals[k, 3, 250])."""
    missing = [c for c in SIGNALS if c not in frame.columns]
    if missing:
        raise ValueError(f"{recording_id}: missing columns {missing}")
    values = frame[list(SIGNALS)].to_numpy(dtype=float)
    times = frame["seconds_elapsed"].to_numpy(dtype=float)
    order = np.argsort(np.asarray(shot_indices), kind="stable")
    rows, windows = [], []
    for number, k in enumerate(order, start=1):
        index = int(shot_indices[k])
        window, padded = cut_window(values, index)
        peak_time = float(times[index])
        rows.append({
            "window_id": f"{recording_id}__{number:02d}",
            "recording_id": recording_id,
            "player": player,
            "shot_type": shot_type,
            "peak_time_s": round(peak_time, 4),
            # Nominal grid times of the first and last sample (defined even when padded).
            "start_s": round(peak_time - PRE_SAMPLES / SAMPLE_RATE, 4),
            "end_s": round(peak_time + (POST_SAMPLES - 1) / SAMPLE_RATE, 4),
            "edge_padded": padded,
            "recording_detected_count": len(order),
        })
        windows.append(window.T)  # [3, 250]
    signals = np.stack(windows) if windows else np.empty((0, len(SIGNALS), WINDOW_SAMPLES))
    return rows, signals


def build_windows(smoothed_dir: Path = SMOOTHED_DIR, label_file: Path = LABEL_FILE):
    """Segment every labeled recording. Returns (index DataFrame, signals [n, 3, 250])."""
    labels = load_labels(label_file).set_index("recording_id")
    all_rows, all_signals = [], []
    for recording_id in sorted(labels.index):
        path = smoothed_dir / f"{recording_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run python3 scripts/process_data.py")
        player = labels.at[recording_id, "participant"]
        shot_type = labels.at[recording_id, "shot_type"]
        if player not in PLAYERS or shot_type not in CLASSES:
            raise ValueError(f"{recording_id}: unexpected label {player!r}/{shot_type!r}")
        shots = count_recording(path)["shots"]
        frame = pd.read_csv(path)
        rows, signals = segment_recording(frame, shots.indices, recording_id, player, shot_type)
        heights = dict(zip(np.asarray(shots.indices).tolist(), np.asarray(shots.heights).tolist()))
        for row, index in zip(rows, sorted(np.asarray(shots.indices).tolist())):
            row["peak_height"] = round(float(heights[index]), 4)
        all_rows.extend(rows)
        all_signals.append(signals)
    index = pd.DataFrame(all_rows, columns=WINDOW_COLUMNS)
    return index, np.concatenate(all_signals).astype(np.float64)


def dataset_summary(index: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(index.player, index.shot_type).reindex(index=list(PLAYERS),
                                                                 columns=list(CLASSES), fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["all"] = table.sum(axis=0)
    table.index.name = "player"
    return table


def example_windows(index: pd.DataFrame) -> dict:
    """Per class, the window whose accel peak height is the class median (lower middle if even)."""
    picks = {}
    for cls in CLASSES:
        group = index[index.shot_type == cls].sort_values(["peak_height", "window_id"])
        picks[cls] = int(group.index[(len(group) - 1) // 2])
    return picks


def plot_examples(index: pd.DataFrame, signals: np.ndarray, path: Path) -> dict:
    t = window_time_axis()
    picks = example_windows(index)
    fig, axes = plt.subplots(len(SIGNALS), len(CLASSES), figsize=(14, 9), sharex=True, sharey="row")
    for col, cls in enumerate(CLASSES):
        i = picks[cls]
        row = index.loc[i]
        for r, signal in enumerate(SIGNALS):
            ax = axes[r, col]
            ax.plot(t, signals[i, r], color=CLASS_COLORS[cls], lw=1.5)
            ax.axvline(0, color="grey", ls="--", lw=0.8)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(SIGNAL_LABELS[signal])
            if r == len(SIGNALS) - 1:
                ax.set_xlabel("Time relative to detected peak (s)")
        axes[0, col].set_title(f"{CLASS_LABELS[cls]}\n{row.player}, shot {row.window_id[-2:]} of "
                               f"{row.recording_id}\n(peak t = {row.peak_time_s:.2f} s)", fontsize=9.5)
    fig.suptitle("Raw (smoothed) signals: one example shot per class\n"
                 "example = shot with the median accel peak height in its class; dashed line = detected peak",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return picks


def plot_averages(index: pd.DataFrame, signals: np.ndarray, path: Path) -> None:
    t = window_time_axis()
    fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(10, 10), sharex=True)
    for r, signal in enumerate(SIGNALS):
        ax = axes[r]
        for cls in CLASSES:
            data = signals[(index.shot_type == cls).to_numpy(), r]
            mean, std = data.mean(axis=0), data.std(axis=0)
            ax.plot(t, mean, color=CLASS_COLORS[cls], lw=1.8,
                    label=f"{CLASS_LABELS[cls]} (n={len(data)})")
            ax.fill_between(t, mean - std, mean + std, color=CLASS_COLORS[cls], alpha=0.15)
        ax.axvline(0, color="grey", ls="--", lw=0.8)
        ax.set_ylabel(SIGNAL_LABELS[signal])
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    axes[-1].set_xlabel("Time relative to detected peak (s)")
    fig.suptitle("Average window per shot type (line = mean, band = ± 1 std)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    index, signals = build_windows()
    ML_DATA.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    index.to_csv(ML_DATA / "windows.csv", index=False)
    np.savez_compressed(ML_DATA / "windows.npz", signals=signals,
                        window_id=index.window_id.to_numpy(dtype=str))
    summary = dataset_summary(index)
    summary.to_csv(DATA_DIR / "dataset_summary.csv")
    picks = plot_examples(index, signals, DATA_DIR / "raw_signals_by_class.png")
    plot_averages(index, signals, DATA_DIR / "average_window_by_class.png")

    print(f"{len(index)} windows, signals {signals.shape} ({', '.join(SIGNALS)})")
    print(summary.to_string())
    print(f"edge-padded windows: {int(index.edge_padded.sum())}")
    extra = index.groupby("recording_id").recording_detected_count.first()
    extra = extra[extra != 10]
    print("recordings with detected count != 10: "
          + (", ".join(f"{r} ({c})" for r, c in extra.items()) or "none"))
    print("example windows: " + ", ".join(f"{c}={index.at[i, 'window_id']}" for c, i in picks.items()))
    print(f"wrote {ML_DATA / 'windows.csv'}, {ML_DATA / 'windows.npz'}, {DATA_DIR}/")


if __name__ == "__main__":
    main()
