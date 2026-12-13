"""Export one graph and one signal per image for each filter."""

import argparse
import json

from plot_filter_examples import ROOT, STYLES, filter_label
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXAMPLES = {
    "layup": ("Layup", "Aditya_Layups_10-2026-12-11_21-40-21", 7.24, 10.24),
    "three_pointer": ("Three-pointer", "aditys_3_10_-2026-12-11_21-43-38", 3.05, 6.05),
    "free_throw": ("Free throw", "aditya_free_throws_10_-2026-12-11_21-41-43", 4.06, 7.06),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-type", choices=EXAMPLES, default="layup")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    shot_label, recording, start, end = EXAMPLES[args.shot_type]
    args.start = start if args.start is None else args.start
    args.end = end if args.end is None else args.end
    if not np.isfinite([args.start, args.end]).all() or args.end <= args.start:
        parser.error("Provide finite times with --end greater than --start")
    destination = ROOT / "artifacts" / "preprocessing" / f"{args.shot_type}_individual"
    variants = {method: pd.read_csv(ROOT / "data" / "processed" / method / f"{recording}.csv")
                for method in STYLES}
    baseline = variants["none"]
    for view in ("detail", "full"):
        folder = destination / view
        folder.mkdir(parents=True, exist_ok=True)
        mask = (baseline.seconds_elapsed.between(args.start, args.end) if view == "detail"
                else np.ones(len(baseline), dtype=bool))
        if np.count_nonzero(mask) < 2:
            parser.error("Detail interval contains fewer than two samples")
        times = baseline.seconds_elapsed[mask]
        for sensor, sensor_label in (("accel", "Accelerometer"), ("gyro", "Gyroscope")):
            column = f"{sensor}_magnitude"
            # Identical limits across methods; no automatic per-method rescaling.
            upper = max(frame.loc[mask, column].max() for frame in variants.values()) * 1.08
            for method, frame in variants.items():
                _, color, _ = STYLES[method]
                label = filter_label(method, sensor)
                fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
                ax.plot(times, frame.loc[mask, column], color=color, lw=1.7)
                ax.set(title=f"{shot_label} | {sensor_label} | {label}", xlabel="Elapsed time (s)",
                       ylabel="Magnitude (exported units)", xlim=(times.iloc[0], times.iloc[-1]),
                       ylim=(0, upper if upper > 0 else 1))
                ax.grid(alpha=0.2)
                fig.savefig(folder / f"{sensor}_{method}.png", dpi=150)
                plt.close(fig)
    (destination / "settings.json").write_text(json.dumps({
        "recording_id": recording, "detail_start_s": args.start, "detail_end_s": args.end,
        "notes": "One curve per graph. Shared axes across filters for each sensor/view. "
                 "Detail shows an unverified motion burst. none is the aligned/resampled baseline.",
    }, indent=2) + "\n")
    print(f"Saved 20 individual graphs (detail and full recording): {destination}")


if __name__ == "__main__":
    main()
