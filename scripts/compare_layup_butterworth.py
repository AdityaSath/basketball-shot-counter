"""Compare accelerometer-only Butterworth settings on one layup recording."""

import argparse
import hashlib
import json
import sys

from plot_filter_examples import ROOT
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from basketball_shots.io import load_sensor
from basketball_shots.preprocessing import ProcessingConfig, smooth


RECORDING = "Aditya_Layups_10-2026-12-11_21-40-21"
SETTINGS = [(5, 4), (10, 4), (15, 4), (20, 4), (15, 2), (15, 6)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=7.24)
    parser.add_argument("--end", type=float, default=10.24)
    args = parser.parse_args()
    if not np.isfinite([args.start, args.end]).all() or args.end <= args.start:
        parser.error("Provide finite times with end greater than start")
    path = ROOT / "data" / "raw" / RECORDING / "Accelerometer.csv"
    stream = load_sensor(path)
    fs = 100.0
    # This recording is sampled just below 100 Hz; regularize by interpolation.
    # Refuse to silently reuse this path for a source requiring anti-aliasing.
    if stream.quality["median_hz"] > fs:
        raise ValueError("Source requires anti-aliasing before downsampling")
    times = stream.time[0] + np.arange(int(np.floor((stream.time[-1] - stream.time[0]) * fs)) + 1) / fs
    raw = np.column_stack([np.interp(times, stream.time, stream.axes[:, i]) for i in range(3)])
    variants = {"baseline": raw}
    for cutoff, order in SETTINGS:
        config = ProcessingConfig(cutoff_hz=cutoff, butter_order=order)
        variants[f"cutoff_{cutoff}hz_order_{order}"] = smooth(raw, "butterworth", config)
    magnitudes = {key: np.linalg.norm(value, axis=1) for key, value in variants.items()}
    detail = (times >= args.start) & (times <= args.end)
    if detail.sum() < 32:
        parser.error("Detail window needs at least 32 samples inside the recording")
    interior = (times >= times[0] + .5) & (times <= times[-1] - .5)
    folder = ROOT / "artifacts" / "preprocessing" / "layup_butterworth"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for view, mask in (("detail", detail), ("full", np.ones(len(times), dtype=bool))):
        destination = folder / view
        destination.mkdir(exist_ok=True)
        upper = max(value[mask].max() for value in magnitudes.values()) * 1.08
        for i, (key, magnitude) in enumerate(magnitudes.items()):
            label = ("Aligned baseline (no smoothing)" if key == "baseline" else
                     key.replace("cutoff_", "Cutoff ").replace("hz_order_", " Hz | design order "))
            fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
            ax.plot(times[mask], magnitude[mask], color="#737373" if i == 0 else "#0072b2", lw=1.7)
            ax.set(title=f"Layup accelerometer | {label}", xlabel="Elapsed time (s)",
                   ylabel="Magnitude (exported units)", xlim=(times[mask][0], times[mask][-1]),
                   ylim=(0, upper))
            ax.grid(alpha=.2)
            fig.savefig(destination / f"{key}.png", dpi=150)
            plt.close(fig)
    for key, axes in variants.items():
        before = raw[interior]
        after = axes[interior]
        rows.append({
            "setting": key,
            "detail_peak_ratio": float(magnitudes[key][detail].max() / magnitudes["baseline"][detail].max()),
            "recording_peak_ratio": float(magnitudes[key][interior].max() / magnitudes["baseline"][interior].max()),
            "roughness_ratio": float(np.sqrt(np.mean(np.diff(after, axis=0)**2)) /
                                     np.sqrt(np.mean(np.diff(before, axis=0)**2))),
        })
        output = pd.DataFrame(axes, columns=["accel_x", "accel_y", "accel_z"])
        output.insert(0, "seconds_elapsed", times)
        output["accel_magnitude"] = magnitudes[key]
        output.to_csv(folder / f"{key}.csv", index=False, float_format="%.10g")
    pd.DataFrame(rows).to_csv(folder / "comparison.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({
        "recording_id": RECORDING, "sensor": "accelerometer only", "quality": stream.quality,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sample_rate_hz": fs, "cutoff_hz_and_design_order": SETTINGS,
        "display_start_s": args.start, "display_end_s": args.end,
        "method": "Butterworth SOS forward/backward on each axis; magnitude calculated afterward",
        "notes": "Orders denote single-pass designs; forward/backward doubles the effective order. "
                 "Whole recording filtered before cropping. Detail is an unverified motion burst. "
                 "Ratios describe signal changes, not shot accuracy or noise removal.",
    }, indent=2) + "\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"Saved individual plots and CSV variants: {folder}")


if __name__ == "__main__":
    main()
