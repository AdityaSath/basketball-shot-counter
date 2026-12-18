"""Export two presentation graphs: original acceleration magnitude and filtered.

Reads existing data only. Creates PNG/SVG figures, without copying sensor CSVs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs328-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RECORDING = "aditya_free_throws_10_-2026-12-11_21-41-43"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=4.0)
    parser.add_argument("--end", type=float, default=13.0)
    args = parser.parse_args()
    if not np.isfinite([args.start, args.end]).all() or args.end <= args.start:
        parser.error("Provide finite start/end times with end after start")
    source = ROOT / "data" / "raw" / RECORDING / "Accelerometer.csv"
    smoothed = ROOT / "data" / "smoothed" / f"{RECORDING}.csv"
    manifest = json.loads((smoothed.parent / "manifest.json").read_text())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != manifest["recordings"][RECORDING]["source_sha256"]["Accelerometer.csv"]:
        raise ValueError("Raw source has changed; rerun process_data.py before plotting")
    config = manifest["configuration"]
    if config["accel_cutoff_hz"] != 5 or config["butter_order"] != 4:
        raise ValueError("Expected the selected 5 Hz, order-4 accelerometer filter")
    raw = pd.read_csv(source, usecols=["seconds_elapsed", "x", "y", "z"])
    filtered = pd.read_csv(smoothed, usecols=["seconds_elapsed", "accel_magnitude"])
    raw_magnitude = np.linalg.norm(raw[["x", "y", "z"]].to_numpy(), axis=1)
    raw_mask = raw.seconds_elapsed.between(args.start, args.end)
    filtered_mask = filtered.seconds_elapsed.between(args.start, args.end)
    if raw_mask.sum() < 2 or filtered_mask.sum() < 2:
        parser.error("The selected interval contains insufficient samples")
    raw_values = raw_magnitude[raw_mask]
    filtered_values = filtered.loc[filtered_mask, "accel_magnitude"].to_numpy()
    lower = min(0, raw_values.min(), filtered_values.min()) - 1
    upper = np.ceil(max(raw_values.max(), filtered_values.max()) / 5) * 5
    destination = ROOT / "artifacts" / "presentation" / "filtering"
    destination.mkdir(parents=True, exist_ok=True)
    views = [
        ("accelerometer_raw", "Raw accelerometer magnitude", "Original samples, no smoothing",
         raw.loc[raw_mask, "seconds_elapsed"].to_numpy(), raw_values, "#4B5563"),
        ("accelerometer_filtered", "Filtered accelerometer magnitude",
         "5 Hz Butterworth low-pass, order 4, offline forward/backward filtering",
         filtered.loc[filtered_mask, "seconds_elapsed"].to_numpy(), filtered_values, "#0072B2"),
    ]
    with plt.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "axes.linewidth": .8}):
        for name, title, subtitle, times, values, color in views:
            fig, ax = plt.subplots(figsize=(11.5, 4.8))
            fig.subplots_adjust(left=.095, right=.985, bottom=.22, top=.77)
            fig.text(.095, .94, title, fontsize=22, fontweight="bold", color="#152536", va="top")
            fig.text(.095, .85, subtitle, fontsize=13, color="#465365", va="top")
            ax.plot(times, values, color=color, lw=1.35 if name.endswith("raw") else 2.2)
            ax.set(xlim=(args.start, args.end), ylim=(lower, upper),
                   xlabel="Elapsed time (s)", ylabel="Magnitude (sensor units)")
            ax.xaxis.set_major_locator(MultipleLocator(1))
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis="y", color="#DDE3E9", linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#89939E")
            fig.text(.095, .045,
                     f"Aditya, free-throw recording ({args.start:g}–{args.end:g} s). Identical axes in both graphs.",
                     fontsize=11, color="#465365")
            for extension in ("png", "svg"):
                fig.savefig(destination / f"{name}.{extension}", dpi=300, facecolor="white")
            plt.close(fig)
    (destination / "source.json").write_text(json.dumps({
        "recording_id": RECORDING, "start_s": args.start, "end_s": args.end,
        "raw_sha256": source_hash,
        "smoothed_sha256": hashlib.sha256(smoothed.read_bytes()).hexdigest(),
        "raw_definition": "sqrt(x*x + y*y + z*z) on original exported samples, no interpolation/filtering",
        "filtered_definition": "Existing magnitude-first, 100 Hz, 5 Hz order-4 Butterworth output",
        "window_peak_raw": float(raw_values.max()), "window_peak_filtered": float(filtered_values.max()),
        "note": "Illustrative filtering example. Display window has no independently verified shot annotations.",
    }, indent=2) + "\n")
    print(f"Saved two graphs as PNG and SVG: {destination}")


if __name__ == "__main__":
    main()
