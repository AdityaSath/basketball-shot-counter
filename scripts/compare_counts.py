"""Compare the old per-shot-type find_peaks settings with the new shared settings.

"Before" re-creates the original three routines (layup / free throw / three),
routed by data/labels/recording_labels.csv. "After" is the current find_shot_peaks routine, which
needs no shot type. Reads data/smoothed; writes nothing.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from basketball_shots.counting import count_recording
from basketball_shots.io import load_labels

OLD_SETTINGS = {  # (height, distance, prominence) from the earlier class-specific routines
    "layup": {"accel_magnitude": (5, 200, 5), "gyro_magnitude": (3, 200, 1.5)},
    "free_throw": {"accel_magnitude": (8, 300, 6), "gyro_magnitude": (3, 300, 2)},
    "three_pointer": {"accel_magnitude": (10, 350, 8), "gyro_magnitude": (4, 350, 2.5)},
}


def old_count(path, shot_type, column):
    if shot_type not in OLD_SETTINGS:
        return None
    frame = pd.read_csv(path)
    values = frame[column].to_numpy()[~frame.edge_affected.to_numpy(dtype=bool)]
    height, distance, prominence = OLD_SETTINGS[shot_type][column]
    return len(find_peaks(values, height=height, distance=distance, prominence=prominence)[0])


def main():
    labels = load_labels(ROOT / "data" / "labels" / "recording_labels.csv")
    hints = dict(zip(labels.recording_id, labels.shot_type))
    rows = []
    for path in sorted((ROOT / "data" / "smoothed").glob("*.csv")):
        hint = hints.get(path.stem, "")
        new = count_recording(path)
        before_a = old_count(path, hint, "accel_magnitude")
        before_g = old_count(path, hint, "gyro_magnitude")
        rows.append({
            "session": path.stem.split("-2026")[0] or path.stem,
            "shot_type": hint or "unlabeled",
            "accel_before": "N/A" if before_a is None else before_a,
            "accel_after": new["accel"].count,
            "gyro_before": "N/A" if before_g is None else before_g,
            "gyro_after": new["gyro"].count,
            "shots_confirmed": new["shots"].count,
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    labeled = table[table.shot_type != "unlabeled"]
    for sensor in ("accel", "gyro"):
        before = np.abs(labeled[f"{sensor}_before"].astype(int) - 10).sum()
        after = np.abs(labeled[f"{sensor}_after"].astype(int) - 10).sum()
        print(f"\n{sensor}: total distance from 10 shots/recording, before {before} -> after {after}")
    confirmed = np.abs(labeled.shots_confirmed - 10).sum()
    print(f"\nconfirmed shots (accel + sustained gyro): total distance from 10 = {confirmed}")
    print("\n'10 per recording' is the reported target, not verified ground truth.")


if __name__ == "__main__":
    main()
