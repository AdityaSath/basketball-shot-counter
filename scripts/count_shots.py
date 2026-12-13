"""Print separate accelerometer/gyro find_peaks counts for each collection session.

Reads existing smoothed magnitude CSVs; creates no data copies or output files.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from basketball_shots.counting import SHOT_TYPES, count_recording, validate_frame
from basketball_shots.preprocessing import OUTPUT_COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "smoothed")
    parser.add_argument("--recording", action="append", help="Exact session stem; repeat to select sessions")
    parser.add_argument("--shot-type", choices=SHOT_TYPES,
                        help="Explicit shot type for selected sessions; overrides filename hints")
    parser.add_argument("--label-file", type=Path, default=ROOT / "data" / "raw" / "inventory.csv",
                        help="Development-only recording_id/class_hint lookup; not classifier predictions")
    parser.add_argument("--include-edges", action="store_true", help="Include samples flagged edge_affected")
    parser.add_argument("--show-peaks", action="store_true", help="Also print accepted peak times in seconds")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    if args.recording:
        unknown = set(args.recording) - {p.stem for p in files}
        if unknown:
            parser.error(f"Unknown sessions: {sorted(unknown)}")
        files = [p for p in files if p.stem in args.recording]
    if not files:
        parser.error("No smoothed CSVs found; run scripts/process_data.py first")
    labels = {}
    if args.label_file.is_file() and args.shot_type is None:
        label_frame = pd.read_csv(args.label_file, usecols=["recording_id", "class_hint"]).fillna("")
        labels = dict(zip(label_frame.recording_id, label_frame.class_hint))
    readings = []
    for path in files:
        try:
            shot_type = args.shot_type or labels.get(path.stem, "")
            if shot_type:
                result = count_recording(path, shot_type, include_edges=args.include_edges)
                result["type_source"] = "manual" if args.shot_type else "filename_hint"
            else:
                frame = pd.read_csv(path, usecols=list(OUTPUT_COLUMNS))
                validate_frame(frame)
                result = {"session": path.stem, "shot_type": "unknown", "type_source": "unlabeled",
                          "duration_s": float(frame.seconds_elapsed.iloc[-1] - frame.seconds_elapsed.iloc[0]),
                          "accel": None, "gyro": None}
            readings.append(result)
        except (ValueError, KeyError) as error:
            parser.error(f"{path.name}: {error}")
    print("Class-specific find_peaks routines: find_layup_peaks, find_free_throw_peaks, find_three_pointer_peaks")
    print("Types below are manual inputs or filename hints; classification is not implemented yet.")
    print(f"Flagged edge samples: {'included' if args.include_edges else 'excluded'}\n")
    table = pd.DataFrame([{
        "session": result["session"], "duration_s": round(result["duration_s"], 2),
        "shot_type": result["shot_type"], "type_source": result["type_source"],
        "accel_count": result["accel"].count if result["accel"] is not None else "N/A",
        "gyro_count": result["gyro"].count if result["gyro"] is not None else "N/A",
    } for result in readings])
    print(table.to_string(index=False))
    print("\nCounts are peak-based shot estimates; true event counts have not been verified.")
    if any(result["accel"] is None for result in readings):
        print("Unlabeled sessions need --recording SESSION --shot-type TYPE, or a completed class_hint.")
    if args.show_peaks:
        for result in readings:
            print(f"\n{result['session']}")
            if result["accel"] is None:
                print("  Assign a shot type before using a class-specific detector.")
                continue
            for sensor in ("accel", "gyro"):
                print(f"  {sensor} peak times (s): " + ", ".join(f"{t:.2f}" for t in result[sensor].times_s))


if __name__ == "__main__":
    main()
