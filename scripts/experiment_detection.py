"""Compare peak-detection variants against the current counter.

Variants: arm-angle check, combined accel+gyro signal, DTW shape check, and
median / moving-average / EMA smoothing (vs. Butterworth), plus combinations.

Scoring (no verified shot counts exist yet):
  * target = 10 shots per recording (the reported count, NOT verified truth)
  * dev error   = sum |count - 10| over the 10 recordings with a known player
  * held-out    = leave-one-player-out: any threshold a variant tunes is picked
                  on two players and scored on the third; summed over 3 folds
  * new-2 error = the two screenshot-labeled recordings (unknown player), scored
                  with settings picked on all 10 dev recordings

Writes results/detection_experiments.csv and plots_experiments/.
Run: .venv/bin/python scripts/experiment_detection.py
"""

import itertools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from basketball_shots.counting import (
    PeakReading, confirm_arm_raise, confirm_shots, detect_combined, detect_peaks, dtw_distances,
)
from basketball_shots.dtw import build_template, shot_window
from basketball_shots.io import load_labels, load_recording
from basketball_shots.orientation import ARM_ANGLE_COLUMN
from basketball_shots.preprocessing import (
    ProcessingConfig, butterworth_filter, ema_smooth, median_smooth, moving_average, synchronize,
)

TARGET = 10
# The experiments ran with the earlier 0.3 s gyro rule; pinned so results reproduce.
GYRO_MIN = 30
SMOOTHED = ROOT / "data" / "smoothed"
LABELS = ROOT / "data" / "labels" / "recording_labels.csv"
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots_experiments"

# Smoothers applied to the raw (resampled, unfiltered) magnitudes: (accel, gyro).
SMOOTHERS = {
    "butterworth": (lambda v: butterworth_filter(v, 5.0), lambda v: butterworth_filter(v, 10.0)),
    "median": (lambda v: median_smooth(v, 15), lambda v: median_smooth(v, 7)),
    "moving_avg": (lambda v: moving_average(v, 9), lambda v: moving_average(v, 5)),
    "ema": (lambda v: ema_smooth(v, 0.3), lambda v: ema_smooth(v, 0.5)),
}


# ---------------------------------------------------------------- data -----

def load_data():
    labels = load_labels(LABELS).set_index("recording_id")
    data = {}
    config = ProcessingConfig()
    for path in sorted(SMOOTHED.glob("*.csv")):
        frame = pd.read_csv(path)
        if ARM_ANGLE_COLUMN not in frame:
            raise SystemExit("arm_angle_deg missing: run scripts/process_data.py first")
        raw, _ = synchronize(load_recording(ROOT / "data" / "raw" / path.stem), config)
        label = labels.loc[path.stem] if path.stem in labels.index else None
        data[path.stem] = {
            "frame": frame, "raw": raw,
            "player": label.participant if label is not None else "",
            "shot_type": label.shot_type if label is not None else "unlabeled",
        }
    return data


def smoothed_frame(rec, smoother):
    """Frame with magnitudes re-smoothed by the named method (edges/angle kept)."""
    if smoother == "butterworth":
        return rec["frame"]
    accel_fn, gyro_fn = SMOOTHERS[smoother]
    frame = rec["frame"].copy()
    frame["accel_magnitude"] = accel_fn(rec["raw"].accel_magnitude.to_numpy())
    frame["gyro_magnitude"] = gyro_fn(rec["raw"].gyro_magnitude.to_numpy())
    return frame


def accel_peaks(frame, height, prominence, width=10):
    """Main accel detector with adjustable height/prominence/width (distance 200).

    Width is tunable because lighter smoothing (e.g. EMA) gives narrower peaks.
    """
    values = np.where(frame.edge_affected.to_numpy(dtype=bool), 0.0, frame.accel_magnitude.to_numpy())
    idx, props = find_peaks(values, height=height, distance=200, prominence=prominence,
                            width=width or None)
    return PeakReading(idx, frame.seconds_elapsed.to_numpy()[idx], props["peak_heights"], props["prominences"])


def shot_windows(data, names, smoother="butterworth"):
    """Normalized accel windows around current-counter shots, for DTW templates."""
    windows = []
    for name in names:
        frame = smoothed_frame(data[name], smoother)
        values = frame.accel_magnitude.to_numpy()
        windows += [shot_window(values, i) for i in confirm_shots(frame, detect_peaks(frame, "accel_magnitude"), GYRO_MIN).indices]
    return windows


# ------------------------------------------------------------ variants -----
# Each variant: (grid of tunable params, count_fn(data, name, params, train_names) -> PeakReading)

def v_baseline(data, name, params, train):
    frame = data[name]["frame"]
    return confirm_shots(frame, detect_peaks(frame, "accel_magnitude"), GYRO_MIN)


def v_arm(data, name, params, train):
    frame = data[name]["frame"]
    return confirm_arm_raise(frame, detect_peaks(frame, "accel_magnitude"), params["min_angle"])


def v_gyro_arm(data, name, params, train):
    frame = data[name]["frame"]
    return confirm_arm_raise(frame, v_baseline(data, name, params, train), params["min_angle"])


def v_combined(data, name, params, train):
    return detect_combined(data[name]["frame"], params["height"], params["prominence"])


_template_cache = {}


def template_for(data, train):
    key = tuple(sorted(train))
    if key not in _template_cache:
        _template_cache[key] = build_template(shot_windows(data, train))
    return _template_cache[key]


_dtw_cache = {}


def v_dtw(data, name, params, train):
    frame = data[name]["frame"]
    reading = detect_peaks(frame, "accel_magnitude")
    key = (name, tuple(sorted(train)))
    if key not in _dtw_cache:
        _dtw_cache[key] = dtw_distances(frame, reading, template_for(data, train))
    keep = _dtw_cache[key] <= params["max_dtw"]
    return PeakReading(reading.indices[keep], reading.times_s[keep], reading.heights[keep], reading.prominences[keep])


def make_smoothing_variant(smoother):
    def variant(data, name, params, train):
        frame = smoothed_frame(data[name], smoother)
        return confirm_shots(frame, accel_peaks(frame, params["height"], params["prominence"], params["width"]), GYRO_MIN)
    return variant


def v_combined_arm(data, name, params, train):
    reading = detect_combined(data[name]["frame"], params["height"], params["prominence"])
    return confirm_arm_raise(data[name]["frame"], reading, params["min_angle"])


ANGLES = [40, 50, 60, 70, 80]
SMOOTH_GRID = {"height": [8, 10, 12, 14], "prominence": [6, 8, 10, 12], "width": [0, 5, 10]}
VARIANTS = {
    "baseline (accel + gyro duration)": ({}, v_baseline),
    "accel + arm angle": ({"min_angle": ANGLES}, v_arm),
    "accel + gyro duration + arm angle": ({"min_angle": ANGLES}, v_gyro_arm),
    "combined accel+gyro signal": ({"height": [1.0, 1.2, 1.4, 1.6, 1.8],
                                    "prominence": [0.6, 0.8, 1.0, 1.2]}, v_combined),
    "combined signal + arm angle": ({"height": [1.0, 1.2, 1.4, 1.6], "prominence": [0.6, 0.8, 1.0],
                                     "min_angle": ANGLES}, v_combined_arm),
    "accel + DTW shape": ({"max_dtw": [0.06, 0.08, 0.10, 0.12, 0.15, 0.20]}, v_dtw),
    **{f"smoothing: {s}": (SMOOTH_GRID, make_smoothing_variant(s)) for s in SMOOTHERS},
}


# ---------------------------------------------------------- evaluation -----

def grid_points(grid):
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))] or [{}]


def error(data, fn, names, params, train):
    return sum(abs(fn(data, n, params, train).count - TARGET) for n in names)


def pick(data, fn, grid, names):
    """Best params on names; ties -> the middle tied option (avoids grid edges)."""
    points = grid_points(grid)
    errors = [error(data, fn, names, p, names) for p in points]
    tied = [p for p, e in zip(points, errors) if e == min(errors)]
    return tied[len(tied) // 2]


def evaluate(data):
    dev = [n for n, r in data.items() if r["player"]]
    new = [n for n, r in data.items() if not r["player"]]
    players = sorted({data[n]["player"] for n in dev})
    summary, counts, chosen = [], [], {}
    for variant, (grid, fn) in VARIANTS.items():
        held_out = 0
        for player in players:
            train = [n for n in dev if data[n]["player"] != player]
            test = [n for n in dev if data[n]["player"] == player]
            params = pick(data, fn, grid, train)
            held_out += error(data, fn, test, params, train)
        params = pick(data, fn, grid, dev)
        chosen[variant] = params
        per = {n: fn(data, n, params, dev).count for n in data}
        dev_err = sum(abs(per[n] - TARGET) for n in dev)
        summary.append({"variant": variant, "dev_error": dev_err,
                        "dev_exactly_10": sum(per[n] == TARGET for n in dev),
                        "held_out_player_error": held_out,
                        "new_2_error": sum(abs(per[n] - TARGET) for n in new),
                        "settings": ", ".join(f"{k}={v}" for k, v in params.items()) or "fixed"})
        counts += [{"variant": variant, "recording": n, "player": data[n]["player"] or "unknown",
                    "shot_type": data[n]["shot_type"], "count": c} for n, c in per.items()]
        print(f"  done: {variant}")
    return pd.DataFrame(summary), pd.DataFrame(counts), chosen


# --------------------------------------------------------------- plots -----

def plot_recordings(data, variant, params):
    fn = VARIANTS[variant][1]
    dev = [n for n, r in data.items() if r["player"]]
    for name, rec in data.items():
        frame = rec["frame"]
        shots = fn(data, name, params, dev)
        candidates = detect_peaks(frame, "accel_magnitude")
        rejected = ~np.isin(candidates.indices, shots.indices)
        t = frame.seconds_elapsed
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        panels = ((axes[0], "accel_magnitude", "tab:blue", "Accelerometer"),
                  (axes[1], "gyro_magnitude", "tab:orange", "Gyroscope"),
                  (axes[2], ARM_ANGLE_COLUMN, "tab:green", "Arm angle (deg from usual position)"))
        for ax, column, color, title in panels:
            ax.plot(t, frame[column], color=color, lw=0.8)
            ax.fill_between(t, 0, frame[column].max(), where=frame.edge_affected.to_numpy(), color="grey", alpha=.15)
            y = frame[column].to_numpy()
            ax.plot(shots.times_s, y[shots.indices], "rv", ms=8)
            for k, i in enumerate(shots.indices, 1):
                ax.annotate(str(k), (t[i], y[i]), textcoords="offset points", xytext=(0, 6), ha="center",
                            fontsize=8, color="red")
            if rejected.any():
                ax.plot(candidates.times_s[rejected], y[candidates.indices[rejected]], "kx", ms=11, mew=2)
            ax.set_title(title, fontsize=10, loc="left")
        if "min_angle" in params:
            axes[2].axhline(params["min_angle"], color="red", ls="--", lw=.8)
        settings = ", ".join(f"{k}={v}" for k, v in params.items())
        fig.suptitle(f"{name}  [{rec['shot_type']}]  {variant} ({settings}): {shots.count} shots"
                     "  (red = counted, black X = rejected)", fontsize=11, weight="bold")
        axes[2].set_xlabel("seconds")
        fig.tight_layout()
        folder = PLOTS / rec["shot_type"]
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.png", dpi=90)
        plt.close(fig)


def plot_smoothing(data):
    rec = data["neal_3-2026-12-11_21-53-05"]
    i = detect_peaks(rec["frame"], "accel_magnitude").indices[1]
    sl = slice(i - 150, i + 150)
    t = rec["raw"].seconds_elapsed.to_numpy()[sl]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, sensor in zip(axes, ("accel", "gyro")):
        raw = rec["raw"][f"{sensor}_magnitude"].to_numpy()
        ax.plot(t, raw[sl], color="lightgrey", lw=1, label="raw")
        for name, fns in SMOOTHERS.items():
            fn = fns[0] if sensor == "accel" else fns[1]
            ax.plot(t, fn(raw)[sl], lw=1.4, label=name)
        ax.set_title(f"{sensor} magnitude around one shot (Neal, three-pointer #2)", loc="left", fontsize=10)
        ax.legend(fontsize=8, ncol=5)
    axes[1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(PLOTS / "smoothing_comparison.png", dpi=90)
    plt.close(fig)


def plot_dtw(data):
    dev = [n for n, r in data.items() if r["player"]]
    windows = shot_windows(data, dev)
    template = build_template(windows)
    x = (np.arange(len(template)) - len(template) // 2) * 0.02
    fig, ax = plt.subplots(figsize=(10, 5))
    for w in windows:
        ax.plot(x, w, color="tab:blue", alpha=.08)
    ax.plot(x, template, color="black", lw=2.5, label=f"template (mean of {len(windows)} shots)")
    frame = data["jayant_free-2026-12-11_21-47-49"]["frame"]
    values = frame.accel_magnitude.to_numpy()
    bump = detect_peaks(frame, "accel_magnitude").indices[1]  # the rejected ~8 s bump
    ax.plot(x, shot_window(values, bump), color="red", lw=2, label="Jayant free-throw bump at ~8 s (not a shot)")
    ax.set_xlabel("seconds from peak")
    ax.set_ylabel("accel / peak")
    ax.set_title("DTW template: average shot shape (each window divided by its own peak)", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "dtw_template.png", dpi=90)
    plt.close(fig)


def plot_arm_angle(data):
    shots, others = [], []
    for rec in data.values():
        frame = rec["frame"]
        angle = frame[ARM_ANGLE_COLUMN].to_numpy()
        counted = set(confirm_shots(frame, detect_peaks(frame, "accel_magnitude"), GYRO_MIN).indices)
        values = np.where(frame.edge_affected, 0, frame.accel_magnitude)
        for i in find_peaks(values, height=5, prominence=3)[0]:
            (shots if i in counted else others).append(angle[max(i - 20, 0):i + 21].max())
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.arange(0, 160, 5)
    ax.hist(others, bins, alpha=.6, label=f"other accel spikes (n={len(others)})", color="grey")
    ax.hist(shots, bins, alpha=.7, label=f"counted shots (n={len(shots)})", color="tab:green")
    ax.set_xlabel("arm angle at the spike (deg above usual position)")
    ax.set_ylabel("number of spikes")
    ax.set_title("Arm angle: shots vs. other motion (all 12 recordings)", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "arm_angle_shots_vs_other.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main -----

def main():
    print("Loading recordings...")
    data = load_data()
    print("Evaluating variants...")
    summary, counts, chosen = evaluate(data)
    RESULTS.mkdir(exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    wide = counts.pivot_table(index=["recording", "player", "shot_type"], columns="variant",
                              values="count").reset_index()
    wide.to_csv(RESULTS / "detection_experiments.csv", index=False)
    summary.to_csv(RESULTS / "detection_summary.csv", index=False)

    # Ties: prefer more independent checks (a shot must pass each one), then baseline.
    checks = {"accel + gyro duration + arm angle": 0}
    summary["tie_order"] = summary.variant.map(lambda v: checks.get(v, 1))
    ranked = summary.sort_values(["held_out_player_error", "dev_error", "new_2_error", "tie_order"],
                                 kind="stable").drop(columns="tie_order")
    summary = summary.drop(columns="tie_order")
    best = ranked.iloc[0].variant
    print(f"\nTarget = {TARGET} per recording (reported, not verified).")
    print(ranked.to_string(index=False))
    print(f"\nBest by held-out-player error: {best} ({ranked.iloc[0].settings})")
    show = counts[counts.variant.isin(["baseline (accel + gyro duration)", best])]
    print("\n" + show.pivot_table(index=["shot_type", "recording"], columns="variant",
                                  values="count").to_string())

    print("\nPlotting...")
    plot_recordings(data, best, chosen[best])
    plot_smoothing(data)
    plot_dtw(data)
    plot_arm_angle(data)
    print(f"Saved results/ and {PLOTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
