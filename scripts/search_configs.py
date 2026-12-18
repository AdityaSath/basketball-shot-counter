"""Large configuration search for the shot counter, ranked by held-out-player error.

Searches every combination of:
  smoothing (butterworth / ema / moving_avg), accel height, prominence, minimum gap
  (distance), width, gyro active level, gyro minimum active time, arm-angle cutoff.

Scores (target = 10 per recording, reported not verified):
  dev_error  : sum |count - 10| over the 10 recordings with a known player
  held_out   : leave-one-player-out. In each fold, every config tied for the lowest
               training error is a candidate; held_out is the AVERAGE error of those
               candidates on the held-out player (= expected error if you pick any
               of them), summed over folds. Lower = generalizes better.
  new_2      : the two screenshot-labeled recordings (never used for picking)

Writes results/config_search.csv (top configs) and prints a summary.
Run: .venv/bin/python scripts/search_configs.py
"""

import itertools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from experiment_detection import load_data, smoothed_frame
from basketball_shots.orientation import ARM_ANGLE_COLUMN

TARGET = 10
SMOOTHING = ["butterworth", "ema", "moving_avg"]
HEIGHT = [8, 10, 12, 14, 16, 18, 20]
PROMINENCE = [6, 8, 10, 12, 14, 16]
DISTANCE = [150, 200, 250, 300, 350, 400]      # samples at 100 Hz
WIDTH = [0, 5, 10, 15]                          # 0 = no width rule
GYRO_LEVEL = [2, 3, 4]
GYRO_MIN = [0, 20, 30, 40, 50]                  # samples above GYRO_LEVEL within +-1 s; 0 = off
ARM_MIN = [0, 50, 60, 70, 80, 90]               # degrees; 0 = off
GYRO_WINDOW, ARM_WINDOW = 100, 20

CONFIRM = list(itertools.product(GYRO_LEVEL, GYRO_MIN, ARM_MIN))
DETECT = list(itertools.product(SMOOTHING, HEIGHT, PROMINENCE, DISTANCE, WIDTH))


def count_matrix(data, names):
    """counts[detect_config, confirm_config, recording]"""
    counts = np.zeros((len(DETECT), len(CONFIRM), len(names)), dtype=np.int16)
    for r, name in enumerate(names):
        for s in SMOOTHING:
            frame = smoothed_frame(data[name], s)
            accel = np.where(frame.edge_affected.to_numpy(dtype=bool), 0.0, frame.accel_magnitude.to_numpy())
            gyro = frame.gyro_magnitude.to_numpy()
            kernel = np.ones(2 * GYRO_WINDOW)
            active = {lvl: np.convolve(gyro > lvl, kernel, mode="same") for lvl in GYRO_LEVEL}
            arm = maximum_filter1d(frame[ARM_ANGLE_COLUMN].to_numpy(), size=2 * ARM_WINDOW + 1)
            for d, (sm, h, p, dist, w) in enumerate(DETECT):
                if sm != s:
                    continue
                idx, _ = find_peaks(accel, height=h, prominence=p, distance=dist, width=w or None)
                for c, (lvl, gmin, amin) in enumerate(CONFIRM):
                    counts[d, c, r] = np.count_nonzero((active[lvl][idx] >= gmin) & (arm[idx] >= amin))
        print(f"  counted {name}")
    return counts


def main():
    data = load_data()
    names = list(data)
    dev = [i for i, n in enumerate(names) if data[n]["player"]]
    new = [i for i, n in enumerate(names) if not data[n]["player"]]
    players = np.array([data[n]["player"] for n in names])
    print(f"Searching {len(DETECT) * len(CONFIRM):,} configurations on {len(names)} recordings...")
    counts = count_matrix(data, names).reshape(len(DETECT) * len(CONFIRM), len(names))
    err = np.abs(counts.astype(int) - TARGET)
    dev_error = err[:, dev].sum(axis=1)
    new_error = err[:, new].sum(axis=1)

    held_out = 0.0
    fold_notes = []
    for player in sorted(set(players[dev])):
        train = [i for i in dev if players[i] != player]
        test = [i for i in dev if players[i] == player]
        train_err = err[:, train].sum(axis=1)
        tied = train_err == train_err.min()
        fold = err[tied][:, test].sum(axis=1).mean()
        held_out += fold
        fold_notes.append(f"{player}: best training error {train_err.min()}, "
                          f"{tied.sum():,} tied configs, held-out error {fold:.2f}")

    configs = [(*d, *c) for d in DETECT for c in CONFIRM]
    table = pd.DataFrame(configs, columns=["smoothing", "height", "prominence", "distance", "width",
                                           "gyro_level", "gyro_min_samples", "arm_min_deg"])
    table["dev_error"], table["new_2_error"] = dev_error, new_error
    for i, n in enumerate(names):
        table[n.split("-2026")[0] or n] = counts[:, i]

    print("\nLeave-one-player-out (pick on 2 players, score on the 3rd):")
    for note in fold_notes:
        print("  " + note)
    print(f"  => expected held-out-player error of the search: {held_out:.2f}")
    print(f"\nLowest error on all 10 player recordings: {dev_error.min()} "
          f"({np.count_nonzero(dev_error == dev_error.min()):,} configs)")
    print(f"Current counter (butterworth 12/10/200/10, gyro 3/30, no arm): "
          f"dev {dev_error[((table.smoothing == 'butterworth') & (table.height == 12) & (table.prominence == 10) & (table.distance == 200) & (table.width == 10) & (table.gyro_level == 3) & (table.gyro_min_samples == 30) & (table.arm_min_deg == 0)).to_numpy()][0]}")

    best = table[table.dev_error == dev_error.min()]
    rec_cols = [c for c in table.columns if c not in configs and c not in
                ("smoothing", "height", "prominence", "distance", "width", "gyro_level",
                 "gyro_min_samples", "arm_min_deg", "dev_error", "new_2_error")]
    print("\nHow often each setting appears among the lowest-error configs:")
    for col in ("smoothing", "height", "prominence", "distance", "width", "gyro_level",
                "gyro_min_samples", "arm_min_deg"):
        share = best[col].value_counts(normalize=True).sort_index()
        print(f"  {col:17s} " + ", ".join(f"{k}: {v:.0%}" for k, v in share.items()))
    print("\nCounts of the lowest-error configs (most common pattern first):")
    print(best[rec_cols].value_counts().head(5).to_string())

    RESULTS = ROOT / "results"
    RESULTS.mkdir(exist_ok=True)
    table.sort_values(["dev_error", "new_2_error"]).head(5000).to_csv(RESULTS / "config_search.csv", index=False)
    print("\nSaved top 5,000 configs to results/config_search.csv")


if __name__ == "__main__":
    main()
