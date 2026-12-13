"""Create synchronized CSV variants, quality reports, and comparison figures."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "basketball-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from basketball_shots.io import load_recording
from basketball_shots.preprocessing import (
    METHODS, ProcessingConfig, diagnostics, process_frame, synchronize,
)


def plot_comparison(variants, recording_id, config, path, start_s, duration_s):
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    baseline = variants["none"]
    times = baseline.seconds_elapsed.to_numpy()
    start = times[0] + start_s
    zoom = (times >= start) & (times <= start + duration_s)
    if zoom.sum() < 2:
        raise ValueError("Plot interval lies outside recording; choose a smaller --plot-start")
    for column, sensor in enumerate(("accel", "gyro")):
        for method, frame in variants.items():
            alpha = 0.5 if method == "none" else 0.85
            kwargs = {"label": method, "alpha": alpha, "linewidth": 1}
            magnitude = frame[f"{sensor}_magnitude"].to_numpy()
            axes[0, column].plot(times, magnitude, **kwargs)
            axes[1, column].plot(times[zoom], magnitude[zoom], **kwargs)
            freq, power = signal.welch(
                frame[[f"{sensor}_{a}" for a in "xyz"]].to_numpy(),
                fs=config.sample_rate_hz, nperseg=min(512, len(frame)), axis=0)
            axes[2, column].semilogy(freq, np.maximum(power.sum(axis=1), 1e-15), **kwargs)
        axes[0, column].set_title(f"{sensor}: full recording")
        axes[1, column].set_title(f"{sensor}: fixed-time detail (not annotated shots)")
        for row in (0, 1):
            axes[row, column].set_xlabel("Elapsed time (s)")
            axes[row, column].set_ylabel("Magnitude (exported sensor units)")
        axes[0, column].legend(fontsize=8, ncol=2)
        axes[2, column].set(xlabel="Frequency (Hz)", ylabel="Summed axis PSD (export units²/Hz)",
                            title=f"{sensor}: spectrum, axes demeaned by Welch")
        for row in range(3):
            axes[row, column].grid(alpha=0.2)
    fig.suptitle(f"{recording_id}\nOffline filter comparison; none = aligned/resampled baseline", fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "artifacts" / "preprocessing")
    parser.add_argument("--recording", action="append", help="Exact recording directory name; repeatable")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--sample-rate", type=float, default=100.0)
    parser.add_argument("--cutoff", "--gyro-cutoff", type=float, default=10.0,
                        help="Gyroscope Butterworth cutoff (Hz); still an experimental candidate")
    parser.add_argument("--accel-cutoff", type=float, default=5.0,
                        help="Accelerometer Butterworth cutoff (Hz), selected by the project team")
    parser.add_argument("--average-window", type=float, default=0.11, help="Seconds")
    parser.add_argument("--median-window", type=float, default=0.05, help="Seconds")
    parser.add_argument("--savgol-window", type=float, default=0.11, help="Seconds")
    parser.add_argument("--max-gap", type=float, default=0.05, help="Reject gaps larger than this many seconds")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-start", type=float, default=5.0, help="Seconds after shared stream start")
    parser.add_argument("--plot-duration", type=float, default=10.0)
    args = parser.parse_args()
    if args.plot_start < 0 or args.plot_duration <= 0:
        parser.error("Plot start must be nonnegative and duration must be positive")
    config = ProcessingConfig(
        sample_rate_hz=args.sample_rate, cutoff_hz=args.cutoff,
        accel_cutoff_hz=args.accel_cutoff,
        average_window_s=args.average_window, median_window_s=args.median_window,
        savgol_window_s=args.savgol_window, max_gap_s=args.max_gap)
    raw_dir = (args.data_dir / "raw").resolve()
    output_dir = args.output_dir.resolve()
    report_dir = args.report_dir.resolve()
    if (output_dir == raw_dir or raw_dir in output_dir.parents or
            report_dir == raw_dir or raw_dir in report_dir.parents):
        parser.error("Output and report directories must be outside raw/")
    recordings = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    if args.recording:
        unknown = set(args.recording) - {path.name for path in recordings}
        if unknown:
            parser.error(f"Unknown recordings: {sorted(unknown)}")
        recordings = [p for p in recordings if p.name in args.recording]
    if not recordings:
        parser.error("No recordings found; run scripts/prepare_data.py first")
    methods = list(dict.fromkeys(["none", *args.methods]))
    # Validate every selected input before writing output for any of them.
    loaded = [(path, load_recording(path, config.max_gap_s)) for path in recordings]
    report_dir.mkdir(parents=True, exist_ok=True)
    quality, metric_rows = {}, []
    for path, streams in loaded:
        baseline, qa = synchronize(streams, config)
        variants = {method: process_frame(baseline, method, config) for method in methods}
        # Resolve generated paths too, so existing symlinks cannot redirect writes into raw/.
        for method, frame in variants.items():
            destination = (output_dir / method / f"{path.name}.csv").resolve()
            if raw_dir == destination or raw_dir in destination.parents:
                raise ValueError(f"Refusing to write into raw inputs: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(destination, index=False, float_format="%.10g")
            for row in diagnostics(baseline, frame, config.sample_rate_hz):
                metric_rows.append(dict(recording_id=path.name, method=method, **row))
        source_paths = [path / "Accelerometer.csv", path / "Gyroscope.csv"]
        quality[path.name] = {
            "streams": qa, "output_samples": len(baseline),
            "start_s": float(baseline.seconds_elapsed.iloc[0]),
            "end_s": float(baseline.seconds_elapsed.iloc[-1]),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        }
        if not args.no_plots:
            plot_comparison(variants, path.name, config, report_dir / f"{path.name}.png",
                            args.plot_start, args.plot_duration)
        print(f"Processed {path.name}: {len(baseline)} synchronized samples × {len(methods)} variants")
    metadata = {
        "configuration": asdict(config), "methods": methods,
        "python_version": sys.version,
        "software_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")},
        "raw_directory": str(raw_dir), "output_directory": str(output_dir),
        "units": "Unchanged from sensor exports; physical units/gravity semantics not yet confirmed",
        "notes": [
            "Offline, acausal filters; no learned transformations or label-dependent decisions.",
            "none includes alignment, interpolation, and anti-alias filtering when downsampling.",
            "All axes are filtered independently; magnitudes are computed afterward.",
            "edge_affected is a conservative review flag, not a guarantee of transient duration.",
            "Diagnostics measure signal changes, not noise removal or classification quality.",
            "Unknown labels do not prevent preprocessing and are never inferred here.",
        ],
        "recordings": quality,
    }
    (report_dir / "quality_report.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(report_dir / "filter_comparison.csv", index=False)
    print("\nMedian diagnostic ratios across selected recordings (not accuracy):")
    print(metrics.groupby(["method", "sensor"])[["roughness_ratio", "peak_magnitude_ratio"]].median().round(3))
    print(f"\nCSV variants: {output_dir}\nReports: {report_dir}")


if __name__ == "__main__":
    main()
