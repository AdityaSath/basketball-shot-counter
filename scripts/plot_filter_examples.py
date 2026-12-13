"""Show identical filter settings on one recording of each shot type.

Uses already processed CSVs. Display windows are motion bursts, not annotations.
All examples use Aditya's recordings to hold participant/device constant.
"""

import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "basketball-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "preprocessing" / "examples"
RECORDINGS = {
    "Free throw": "aditya_free_throws_10_-2026-12-11_21-41-43",
    "Layup": "Aditya_Layups_10-2026-12-11_21-40-21",
    "Three-pointer": "aditys_3_10_-2026-12-11_21-43-38",
}
STYLES = {
    "none": ("Aligned baseline", "#737373", 1.0),
    "moving_average": ("Moving average (11 samples)", "#e69f00", 1.6),
    "median": ("Median (5 samples)", "#009e73", 1.4),
    "savgol": ("Savitzky–Golay (11 samples, cubic)", "#0072b2", 1.6),
    "butterworth": ("Butterworth (10 Hz, order 4)", "#cc79a7", 1.8),
}


def filter_label(method, sensor):
    if method != "butterworth":
        return STYLES[method][0]
    report_path = ROOT / "artifacts" / "preprocessing" / "quality_report.json"
    config = json.loads(report_path.read_text())["configuration"]
    cutoff = config.get("accel_cutoff_hz", config["cutoff_hz"]) if sensor == "accel" else config["cutoff_hz"]
    return f"Butterworth ({cutoff:g} Hz, order {config['butter_order']})"


def draw(axes, variants, mask):
    for column, sensor in enumerate(("accel", "gyro")):
        for method, frame in variants.items():
            _, color, width = STYLES[method]
            label = filter_label(method, sensor)
            axes[column].plot(frame.seconds_elapsed[mask], frame[f"{sensor}_magnitude"][mask],
                              label=label, color=color, lw=width,
                              alpha=0.65 if method == "none" else 0.95)
        axes[column].grid(alpha=0.2)
        axes[column].set_xlabel("Elapsed time (s)")
        axes[column].set_ylabel("Magnitude (exported units)")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    manifest, peak_rows = [], []
    for row, (label, recording) in enumerate(RECORDINGS.items()):
        variants = {method: pd.read_csv(ROOT / "data" / "processed" / method / f"{recording}.csv")
                    for method in STYLES}
        baseline = variants["none"]
        # A reproducible display choice, not a shot detector: strongest gyro
        # magnitude within a fixed early interval, centered in a 3-second view.
        early = baseline.seconds_elapsed.between(2, 15)
        anchor_index = baseline.loc[early, "gyro_magnitude"].idxmax()
        anchor = float(baseline.seconds_elapsed[anchor_index])
        mask = baseline.seconds_elapsed.between(anchor - 1.5, anchor + 1.5)
        draw(axes[row], variants, mask)
        for column, sensor in enumerate(("Accelerometer", "Gyroscope")):
            axes[row, column].set_title(f"{label} — {sensor}", fontweight="bold")
        manifest.append({"class_hint": label, "participant_hint": "Aditya", "recording_id": recording,
                         "display_start_s": anchor - 1.5, "display_end_s": anchor + 1.5,
                         "display_anchor_s": anchor, "verified_shot": False})
        for method, frame in variants.items():
            for sensor in ("accel", "gyro"):
                source_peak = baseline.loc[mask, f"{sensor}_magnitude"].max()
                peak_rows.append({"class_hint": label, "recording_id": recording,
                                  "method": method, "sensor": sensor,
                                  "window_peak_ratio": frame.loc[mask, f"{sensor}_magnitude"].max() / source_peak})
        detail, detail_axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
        draw(detail_axes[0], variants, np.ones(len(baseline), dtype=bool))
        draw(detail_axes[1], variants, mask)
        for column, sensor in enumerate(("Accelerometer", "Gyroscope")):
            detail_axes[0, column].set_title(f"{sensor}: full recording")
            detail_axes[1, column].set_title(f"{sensor}: 3-second motion detail")
        handles, labels = detail_axes[0, 0].get_legend_handles_labels()
        handles = [*handles, detail_axes[0, 1].lines[-1]]
        labels = [*labels[:-1], labels[-1] + " accel", filter_label("butterworth", "gyro") + " gyro"]
        detail.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
        detail.suptitle(f"{label} | Aditya | {recording}\nMotion detail is not an independently annotated shot", fontsize=12)
        detail.savefig(OUTPUT / f"{label.lower().replace(' ', '_').replace('-', '_')}.png", dpi=160)
        plt.close(detail)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles = [*handles, axes[0, 1].lines[-1]]
    labels = [*labels[:-1], labels[-1] + " accel", filter_label("butterworth", "gyro") + " gyro"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Filter comparison: one recording per shot type, same participant\n"
                 "Three-second motion details; class labels inferred from recording names; shot times unverified",
                 fontsize=13)
    fig.savefig(OUTPUT / "three_classes_filter_comparison.png", dpi=160)
    fig.savefig(OUTPUT / "three_classes_filter_comparison.svg")
    plt.close(fig)
    (OUTPUT / "examples.json").write_text(json.dumps(manifest, indent=2) + "\n")
    peaks = pd.DataFrame(peak_rows)
    peaks.to_csv(OUTPUT / "window_peak_comparison.csv", index=False)
    print(peaks.pivot(index=["class_hint", "sensor"], columns="method", values="window_peak_ratio").round(3))
    print(f"\nSaved combined comparison and three individual plots in {OUTPUT}")


if __name__ == "__main__":
    main()
