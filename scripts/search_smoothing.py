"""Which smoothing configuration counts shots best?

Sweeps the settings of each smoother (Butterworth cutoffs, EMA alpha, moving-average
and median windows). For each smoothing config, the detector's height, prominence
and width are re-tuned (peaks get taller/narrower with lighter smoothing); the gyro
check (level 3, 0.3 s) and minimum gap (2 s) stay fixed.

Scored like search_configs.py: dev error over the 10 player recordings (target 10,
not verified) and leave-one-player-out held-out error (average over tied picks).
Run: .venv/bin/python scripts/search_smoothing.py
"""

import itertools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from experiment_detection import load_data
from basketball_shots.preprocessing import butterworth_filter, ema_smooth, median_smooth, moving_average

TARGET = 10
SMOOTHERS = {}
for a, g in itertools.product([3, 4, 5, 6, 8], [6, 8, 10, 12, 15]):
    SMOOTHERS[f"butterworth accel {a} Hz / gyro {g} Hz"] = (
        lambda v, a=a: butterworth_filter(v, a), lambda v, g=g: butterworth_filter(v, g))
for a, g in itertools.product([0.1, 0.2, 0.3, 0.5], [0.2, 0.3, 0.5, 0.7]):
    SMOOTHERS[f"ema accel alpha {a} / gyro {g}"] = (
        lambda v, a=a: ema_smooth(v, a), lambda v, g=g: ema_smooth(v, g))
for a, g in itertools.product([5, 9, 15, 21], [3, 5, 9]):
    SMOOTHERS[f"moving_avg accel {a} / gyro {g} samples"] = (
        lambda v, a=a: moving_average(v, a), lambda v, g=g: moving_average(v, g))
for a, g in itertools.product([7, 11, 15], [5, 7, 11]):
    SMOOTHERS[f"median accel {a} / gyro {g} samples"] = (
        lambda v, a=a: median_smooth(v, a), lambda v, g=g: median_smooth(v, g))

DETECT = list(itertools.product([8, 10, 12, 14, 16], [6, 8, 10, 12, 14], [0, 5, 10]))


def counts_for(data, names, accel_fn, gyro_fn):
    out = np.zeros((len(DETECT), len(names)), dtype=int)
    for r, name in enumerate(names):
        rec = data[name]
        edge = rec["frame"].edge_affected.to_numpy(dtype=bool)
        accel = np.where(edge, 0.0, accel_fn(rec["raw"].accel_magnitude.to_numpy()))
        gyro = gyro_fn(rec["raw"].gyro_magnitude.to_numpy())
        active = np.convolve(gyro > 3, np.ones(200), mode="same")
        for d, (h, p, w) in enumerate(DETECT):
            idx, _ = find_peaks(accel, height=h, prominence=p, distance=200, width=w or None)
            out[d, r] = np.count_nonzero(active[idx] >= 30)
    return out


def main():
    data = load_data()
    names = list(data)
    dev = [i for i, n in enumerate(names) if data[n]["player"]]
    players = np.array([data[n]["player"] for n in names])
    rows = []
    for label, (accel_fn, gyro_fn) in SMOOTHERS.items():
        err = np.abs(counts_for(data, names, accel_fn, gyro_fn) - TARGET)
        held = 0.0
        for player in sorted(set(players[dev])):
            train = [i for i in dev if players[i] != player]
            test = [i for i in dev if players[i] == player]
            train_err = err[:, train].sum(axis=1)
            held += err[train_err == train_err.min()][:, test].sum(axis=1).mean()
        dev_err = err[:, dev].sum(axis=1)
        best = int(np.argmin(dev_err))
        h, p, w = DETECT[best]
        rows.append({"method": label.split()[0], "smoothing": label, "held_out_error": round(held, 2),
                     "dev_error": int(dev_err.min()),
                     "settings_robust_share": round(float(np.mean(dev_err <= dev_err.min() + 1)), 2),
                     "best_detector": f"height {h}, prom {p}, width {w}"})
    table = pd.DataFrame(rows).sort_values(["held_out_error", "dev_error", "settings_robust_share"],
                                           ascending=[True, True, False])
    pd.set_option("display.width", 200)
    print("Top 15 smoothing configs:")
    print(table.head(15).to_string(index=False))
    print("\nBest of each method:")
    print(table.groupby("method").head(1).to_string(index=False))
    (ROOT / "results").mkdir(exist_ok=True)
    table.to_csv(ROOT / "results" / "smoothing_search.csv", index=False)
    print("\nsettings_robust_share = fraction of detector settings within 1 of the best dev error "
          "(higher = less sensitive to tuning). Saved results/smoothing_search.csv")


if __name__ == "__main__":
    main()
