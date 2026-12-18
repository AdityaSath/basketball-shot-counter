"""Stage 2: turn each 250-sample shot window into one row of hand-made features.

Input: ml/data/windows.csv + windows.npz (Stage 1). Each window holds accel magnitude,
gyro magnitude and arm angle at 100 Hz, with the detected accel peak at index 150
(t = 0, window = -1.5 s .. +0.99 s).

Output:
  ml/data/features.csv                       metadata (window_id, recording_id, player,
                                             shot_type) + one column per feature
  ml/data/feature_list.md                    every feature: signal, group, definition, units
  ml/results/00_data/feature_sanity.csv      per-feature range, spread, per-class means

Feature names are <signal>_<feature> with signal in accel / gyro / arm.
Every feature is finite for every window: cases that would give NaN/inf (zero variance,
no spectral power, no crossing found) are mapped to fixed values documented below and
in ml/PROCESS.md.

Deliberately NOT features (they identify the player/recording or the shot's position,
not the shot type): time in recording, peak_time_s / start_s / end_s, shot index,
recording length, recording_detected_count, player, phone, recording_id. The
windows.csv `peak_height` column is not used either; accel_peak_height is recomputed
from the signal and only checked against it.

Run from the repository root:  python3 ml/features.py
"""

from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, peak_prominences, peak_widths
from scipy.stats import kurtosis, skew

from common import (CLASSES, FEATURES_CSV, METADATA_COLUMNS, ML_DATA, ML_RESULTS, PRE_SAMPLES,
                    SAMPLE_RATE, SIGNALS, WINDOW_SAMPLES, load_windows)

SANITY_CSV = ML_RESULTS / "00_data" / "feature_sanity.csv"
FEATURE_LIST_MD = ML_DATA / "feature_list.md"

# Short prefixes used in feature names, in the same order as SIGNALS / windows.npz channels.
PREFIX = {"accel_magnitude": "accel", "gyro_magnitude": "gyro", "arm_angle_deg": "arm"}
UNITS = {"accel": "m/s²", "gyro": "rad/s", "arm": "deg"}
SIGNAL_NAMES = {"accel": "accel magnitude", "gyro": "gyro magnitude", "arm": "arm angle"}

# Phase index ranges (half-open) inside the 250-sample window; peak is index 150.
PHASES = {
    "pre": (0, 130),        # -1.5 .. -0.21 s: wind-up / run-up
    "release": (130, 170),  # -0.2 .. +0.19 s: around the release peak
    "post": (170, 250),     # +0.2 .. +0.99 s: follow-through
}
BANDS = {"band_0_2": (0.0, 2.0), "band_2_5": (2.0, 5.0), "band_5_10": (5.0, 10.0)}  # Hz, [lo, hi)
PEAK_PROMINENCE_FRACTION = 0.10   # n_local_peaks: prominence >= 10% of the window's range
GYRO_ACTIVE_THRESHOLD = 3.0       # rad/s
GYRO_ACTIVE_RANGE = (50, 250)     # indices = -1.0 .. +0.99 s (peak +-1 s, clipped at window end)
ARM_RAISED_DEG = 60.0
EPS = 1e-12                       # "zero" for variances / powers


# ---------------------------------------------------------------------------
# Catalog: name -> (signal, group, definition, units). The order here is the column order.
# ---------------------------------------------------------------------------

def _catalog():
    cat = []

    def add(name, signal, group, definition, units):
        cat.append({"name": name, "signal": signal, "group": group,
                    "definition": definition, "units": units})

    for p in ("accel", "gyro", "arm"):
        u, s = UNITS[p], SIGNAL_NAMES[p]
        stats = [
            ("mean", f"Average {s} over the window", u),
            ("std", f"Standard deviation of {s} (population, ddof=0)", u),
            ("min", f"Smallest {s} value", u),
            ("max", f"Largest {s} value", u),
            ("range", f"max - min of {s}", u),
            ("median", f"Median {s}", u),
            ("iqr", f"75th minus 25th percentile of {s}", u),
            ("rms", f"Root mean square of {s}", u),
            ("energy", f"Sum of squares of {s} divided by the number of samples", f"({u})²"),
            ("skew", f"Skewness of {s} (0 if the signal is constant)", "unitless"),
            ("kurtosis", f"Excess (Fisher) kurtosis of {s} (0 if the signal is constant)", "unitless"),
        ]
        for f, d, unit in stats:
            add(f"{p}_{f}", p, "statistics", d, unit)
        shape = [
            ("time_to_max", f"Time of the {s} maximum relative to the detected peak (t=0)", "s"),
            ("rise_time", f"Time from the last sample below 50% of the window max (before the max) "
                          f"to the max; from window start if there is none", "s"),
            ("fall_time", f"Time from the max to the first sample after it below 50% of the window max; "
                          f"to window end if there is none", "s"),
            ("area", f"Trapezoid integral of {s} over the window", f"{u}·s"),
            ("n_local_peaks", f"Number of local peaks in {s} with prominence >= 10% of the window range",
             "count"),
            ("mean_abs_slope", f"Mean absolute sample-to-sample change of {s}, per second", f"{u}/s"),
            ("max_slope", f"Largest absolute sample-to-sample change of {s}, per second", f"{u}/s"),
        ]
        for f, d, unit in shape:
            add(f"{p}_{f}", p, "shape", d, unit)
        phase_text = {"pre": "before release (-1.5..-0.2 s)", "release": "around release (-0.2..+0.2 s)",
                      "post": "after release (+0.2..+1.0 s)"}
        for ph in PHASES:
            add(f"{p}_{ph}_mean", p, "phase", f"Average {s} {phase_text[ph]}", u)
            add(f"{p}_{ph}_max", p, "phase", f"Largest {s} {phase_text[ph]}", u)
            add(f"{p}_{ph}_std", p, "phase", f"Standard deviation of {s} {phase_text[ph]}", u)
        freq = [
            ("dominant_freq", f"Frequency with the most power in the mean-removed {s} (0 Hz excluded)",
             "Hz"),
            ("spectral_centroid", f"Power-weighted average frequency of {s}", "Hz"),
            ("spectral_entropy", f"How spread out the {s} power spectrum is (0 = one frequency, "
                                 f"1 = flat), normalized", "0-1"),
            ("band_0_2", f"Fraction of {s} power between 0 and 2 Hz (DC excluded)", "fraction"),
            ("band_2_5", f"Fraction of {s} power between 2 and 5 Hz", "fraction"),
            ("band_5_10", f"Fraction of {s} power between 5 and 10 Hz", "fraction"),
        ]
        for f, d, unit in freq:
            add(f"{p}_{f}", p, "frequency", d, unit)

    add("accel_peak_height", "accel", "shot_specific",
        "Accel magnitude at the detected peak (index 150, t=0)", "m/s²")
    add("accel_peak_prominence", "accel", "shot_specific",
        "How far the detected accel peak rises above its surroundings (scipy peak_prominences)", "m/s²")
    add("accel_peak_width_s", "accel", "shot_specific",
        "Width of the detected accel peak at half its prominence (scipy peak_widths, rel_height 0.5)",
        "s")
    add("gyro_active_time_s", "gyro", "shot_specific",
        "Time gyro magnitude is above 3 rad/s within -1.0..+1.0 s of the peak", "s")
    add("arm_time_above_60_s", "arm", "shot_specific",
        "Time the arm angle is above 60° anywhere in the window", "s")
    add("arm_at_release", "arm", "shot_specific", "Arm angle at the detected peak (t=0)", "deg")
    # "arm max" from the spec's shot-specific list is identical to arm_max (statistics), so
    # it is not duplicated.

    add("corr_accel_gyro", "cross", "cross_signal",
        "Pearson correlation of accel and gyro magnitude over the window (0 if either is constant)",
        "-1..1")
    add("corr_accel_arm", "cross", "cross_signal",
        "Pearson correlation of accel magnitude and arm angle over the window (0 if either is constant)",
        "-1..1")
    add("lag_accel_gyro_s", "cross", "cross_signal",
        "Time of the gyro max minus time of the accel max, both within -0.2..+0.2 s "
        "(positive = gyro peaks later)", "s")
    add("ratio_gyro_accel_peak", "cross", "cross_signal",
        "Gyro max around release (-0.2..+0.2 s) divided by accel_peak_height (0 if that is 0)",
        "(rad/s)/(m/s²)")
    return cat


FEATURE_CATALOG = _catalog()
FEATURE_NAMES = [f["name"] for f in FEATURE_CATALOG]   # everything window_features computes

# Computed but not written to features.csv (team decision, Stage 2 review):
# accel_time_to_max is always 0 because every window is centered on the accel peak.
DROPPED_FEATURES = ("accel_time_to_max",)
OUTPUT_FEATURE_NAMES = [n for n in FEATURE_NAMES if n not in DROPPED_FEATURES]
OUTPUT_CATALOG = [f for f in FEATURE_CATALOG if f["name"] not in DROPPED_FEATURES]


# ---------------------------------------------------------------------------
# Per-signal helpers. All return finite floats.
# ---------------------------------------------------------------------------

def _std(x):
    return float(np.std(x))


def statistics(x: np.ndarray) -> dict:
    q25, q75 = np.percentile(x, [25, 75])
    constant = np.std(x) < EPS
    return {
        "mean": float(np.mean(x)),
        "std": _std(x),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "range": float(np.ptp(x)),
        "median": float(np.median(x)),
        "iqr": float(q75 - q25),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "energy": float(np.mean(x ** 2)),
        "skew": 0.0 if constant else float(skew(x)),
        "kurtosis": 0.0 if constant else float(kurtosis(x)),
    }


def shape(x: np.ndarray, fs: float = SAMPLE_RATE, peak_index: int = PRE_SAMPLES) -> dict:
    n = len(x)
    m = int(np.argmax(x))                      # first occurrence of the max
    mx = float(x[m])
    if mx > 0:
        thr = 0.5 * mx
        below_before = np.flatnonzero(x[:m] < thr)
        start = int(below_before[-1]) if len(below_before) else 0
        below_after = np.flatnonzero(x[m + 1:] < thr)
        end = m + 1 + int(below_after[0]) if len(below_after) else n - 1
        rise, fall = (m - start) / fs, (end - m) / fs
    else:                                      # "50% of max" is meaningless for max <= 0
        rise = fall = 0.0
    rng = float(np.ptp(x))
    n_peaks = len(find_peaks(x, prominence=PEAK_PROMINENCE_FRACTION * rng)[0]) if rng > EPS else 0
    slope = np.abs(np.diff(x)) * fs
    return {
        "time_to_max": (m - peak_index) / fs,
        "rise_time": rise,
        "fall_time": fall,
        "area": float(trapezoid(x, dx=1.0 / fs)),
        "n_local_peaks": float(n_peaks),
        "mean_abs_slope": float(slope.mean()),
        "max_slope": float(slope.max()),
    }


def phases(x: np.ndarray) -> dict:
    out = {}
    for ph, (a, b) in PHASES.items():
        seg = x[a:b]
        out[f"{ph}_mean"] = float(seg.mean())
        out[f"{ph}_max"] = float(seg.max())
        out[f"{ph}_std"] = _std(seg)
    return out


def frequency(x: np.ndarray, fs: float = SAMPLE_RATE) -> dict:
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    power, freqs = power[1:], freqs[1:]       # drop the 0 Hz (DC) bin
    total = float(power.sum())
    if total < EPS:                           # constant window: no spectrum to describe
        return {"dominant_freq": 0.0, "spectral_centroid": 0.0, "spectral_entropy": 0.0,
                **{b: 0.0 for b in BANDS}}
    p = power / total
    nz = p[p > 0]
    out = {
        "dominant_freq": float(freqs[np.argmax(power)]),
        "spectral_centroid": float(np.sum(freqs * p)),
        "spectral_entropy": float(-np.sum(nz * np.log(nz)) / np.log(len(p))),
    }
    for name, (lo, hi) in BANDS.items():
        out[name] = float(p[(freqs >= lo) & (freqs < hi)].sum())
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < EPS or np.std(b) < EPS:
        return 0.0
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))


def shot_specific(accel, gyro, arm, fs: float = SAMPLE_RATE, peak_index: int = PRE_SAMPLES) -> dict:
    with warnings.catch_warnings():           # non-peak at index 150 -> prominence 0, width 0
        warnings.simplefilter("ignore")
        prom = peak_prominences(accel, [peak_index])[0][0]
        width = peak_widths(accel, [peak_index], rel_height=0.5)[0][0] if prom > 0 else 0.0
    a, b = GYRO_ACTIVE_RANGE
    return {
        "accel_peak_height": float(accel[peak_index]),
        "accel_peak_prominence": float(np.nan_to_num(prom)),
        "accel_peak_width_s": float(np.nan_to_num(width)) / fs,
        "gyro_active_time_s": float(np.sum(gyro[a:b] > GYRO_ACTIVE_THRESHOLD)) / fs,
        "arm_time_above_60_s": float(np.sum(arm > ARM_RAISED_DEG)) / fs,
        "arm_at_release": float(arm[peak_index]),
    }


def cross_signal(accel, gyro, arm, fs: float = SAMPLE_RATE, peak_index: int = PRE_SAMPLES) -> dict:
    a, b = PHASES["release"]
    gyro_rel_max = float(gyro[a:b].max())
    height = float(accel[peak_index])
    return {
        "corr_accel_gyro": _pearson(accel, gyro),
        "corr_accel_arm": _pearson(accel, arm),
        "lag_accel_gyro_s": (int(np.argmax(gyro[a:b])) - int(np.argmax(accel[a:b]))) / fs,
        "ratio_gyro_accel_peak": gyro_rel_max / height if abs(height) > EPS else 0.0,
    }


def window_features(window: np.ndarray) -> dict:
    """Features for one window of shape [3, WINDOW_SAMPLES] (channels in SIGNALS order)."""
    window = np.asarray(window, dtype=float)
    if window.shape != (len(SIGNALS), WINDOW_SAMPLES):
        raise ValueError(f"expected window shape {(len(SIGNALS), WINDOW_SAMPLES)}, got {window.shape}")
    accel, gyro, arm = window
    feats = {}
    for signal, x in zip(SIGNALS, window):
        p = PREFIX[signal]
        for part in (statistics(x), shape(x), phases(x), frequency(x)):
            feats.update({f"{p}_{k}": v for k, v in part.items()})
    feats.update(shot_specific(accel, gyro, arm))
    feats.update(cross_signal(accel, gyro, arm))
    out = {name: feats[name] for name in FEATURE_NAMES}   # fixed column order
    if len(out) != len(feats):
        raise RuntimeError("feature catalog and extractor disagree")
    return out


def extract_features(index: pd.DataFrame, signals: np.ndarray) -> pd.DataFrame:
    """Metadata columns + one row of features per window, in the order of `index`."""
    rows = [window_features(w) for w in signals]
    feats = pd.DataFrame(rows, columns=FEATURE_NAMES)[OUTPUT_FEATURE_NAMES]
    table = pd.concat([index[METADATA_COLUMNS].reset_index(drop=True), feats], axis=1)
    values = table[OUTPUT_FEATURE_NAMES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [c for c in OUTPUT_FEATURE_NAMES if not np.isfinite(table[c]).all()]
        raise ValueError(f"non-finite feature values in {bad}")
    if "peak_height" in index.columns:
        # windows.csv rounds peak_height to 4 decimals, so agreement is within 5e-5.
        diff = np.abs(table["accel_peak_height"].to_numpy() - index["peak_height"].to_numpy())
        if diff.max() > 5e-5 + 1e-9:
            raise ValueError(f"accel_peak_height disagrees with windows.csv peak_height (max {diff.max()})")
    return table


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def sanity_table(table: pd.DataFrame) -> pd.DataFrame:
    X = table[OUTPUT_FEATURE_NAMES]
    out = pd.DataFrame({
        "min": X.min(), "max": X.max(), "mean": X.mean(), "std": X.std(ddof=0),
        "n_unique": X.nunique(),
    })
    class_means = X.groupby(table["shot_type"]).mean().T
    for c in CLASSES:
        out[f"mean_{c}"] = class_means[c]
    out["constant"] = out["std"] == 0
    # Preview of class separation: spread of the three class means relative to the
    # overall spread (0 for constant features). Not a selection result.
    spread = class_means[list(CLASSES)].std(axis=1, ddof=0)
    out["class_separation"] = np.where(out["std"] > 0, spread / out["std"].where(out["std"] > 0, 1), 0.0)
    out.index.name = "feature"
    return out


def feature_list_markdown() -> str:
    lines = ["# Feature list (Stage 2)", "",
             f"{len(OUTPUT_FEATURE_NAMES)} features per shot window, generated by `ml/features.py`. "
             "Time 0 is the detected accel peak (window index 150); the window covers "
             "-1.5 s .. +0.99 s at 100 Hz. Signal `cross` = uses two signals.", "",
             "| # | Name | Signal | Group | Definition | Units |",
             "| --- | --- | --- | --- | --- | --- |"]
    for i, f in enumerate(OUTPUT_CATALOG, start=1):
        lines.append(f"| {i} | `{f['name']}` | {f['signal']} | {f['group']} | {f['definition']} | {f['units']} |")
    lines += ["", "Not features on purpose (identity / position leakage): time in recording, "
              "peak_time_s, start_s, end_s, shot index, recording length, recording_detected_count, "
              "player, phone, recording_id, windows.csv peak_height.",
              "", "Dropped after review: `accel_time_to_max` (always 0, because every window is "
              "centered on the accel peak).", ""]
    return "\n".join(lines)


def main():
    index, signals = load_windows()
    table = extract_features(index, signals)
    ML_DATA.mkdir(parents=True, exist_ok=True)
    SANITY_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(FEATURES_CSV, index=False)
    FEATURE_LIST_MD.write_text(feature_list_markdown(), encoding="utf-8")
    sanity = sanity_table(table)
    sanity.to_csv(SANITY_CSV)

    cat = pd.DataFrame(OUTPUT_CATALOG)
    print(f"{len(table)} windows x {len(OUTPUT_FEATURE_NAMES)} features")
    print(pd.crosstab(cat.group, cat.signal, margins=True).to_string())
    constant = sanity.index[sanity.constant].tolist()
    print("constant features: " + (", ".join(constant) or "none"))
    low = sanity[(sanity.n_unique <= 5) & ~sanity.constant]
    print("features with <= 5 distinct values: "
          + (", ".join(f"{n} ({k})" for n, k in low.n_unique.items()) or "none"))
    top = sanity.sort_values("class_separation", ascending=False).head(10)
    print("top class-separation preview:")
    print(top[["class_separation"] + [f"mean_{c}" for c in CLASSES]].round(3).to_string())
    print(f"wrote {FEATURES_CSV}, {FEATURE_LIST_MD}, {SANITY_CSV}")


if __name__ == "__main__":
    main()
