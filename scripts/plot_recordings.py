"""Plot each smoothed recording with the shots the shared find_peaks routine counts.

Writes one PNG per recording to plots/ (or --output-dir). Red triangles are
peaks, black X marks accel peaks rejected by the gyro-duration check, dashed lines are the height thresholds, grey bands are the
edge regions excluded from counting.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from basketball_shots.counting import confirm_shots, detect_peaks
from basketball_shots.preprocessing import OUTPUT_COLUMNS

HEIGHT_LINES = {"accel_magnitude": 12, "gyro_magnitude": 5}  # keep in sync with find_shot_peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "smoothed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.input_dir.glob("*.csv")):
        frame = pd.read_csv(path, usecols=list(OUTPUT_COLUMNS))
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
        for ax, column, color, name in ((axes[0], "accel_magnitude", "tab:blue", "Accelerometer"),
                                        (axes[1], "gyro_magnitude", "tab:orange", "Gyroscope")):
            time = frame.seconds_elapsed
            ax.plot(time, frame[column], color=color, lw=0.8)
            ax.fill_between(time, 0, frame[column].max(), where=frame.edge_affected.to_numpy(),
                            color="grey", alpha=0.15)
            reading = detect_peaks(frame, column)
            ax.plot(reading.times_s, reading.heights, "rv", ms=8)
            title = f"{name}: {reading.count} peaks"
            if column == "accel_magnitude":
                shots = confirm_shots(frame, reading)
                rejected = ~np.isin(reading.indices, shots.indices)
                ax.plot(reading.times_s[rejected], reading.heights[rejected], "kx", ms=12, mew=2)
                title += f", {shots.count} confirmed shots (black X = rejected: too little gyro rotation)"
            for number, (x, y) in enumerate(zip(reading.times_s, reading.heights), 1):
                ax.annotate(str(number), (x, y), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8, color="red")
            ax.axhline(HEIGHT_LINES[column], color="red", ls="--", lw=0.8, alpha=0.6)
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_ylabel("magnitude")
        axes[1].set_xlabel("seconds")
        fig.suptitle(path.stem, fontsize=12, weight="bold")
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{path.stem}.png", dpi=90)
        plt.close(fig)
        print(f"Saved {args.output_dir / (path.stem + '.png')}")


if __name__ == "__main__":
    main()
