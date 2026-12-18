"""Print separate accelerometer/gyro find_peaks counts for each collection session.

One detection routine is used for every shot type. Reads existing smoothed
magnitude CSVs; creates no data copies or output files.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from basketball_shots.counting import count_recording
from basketball_shots.io import load_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "smoothed")
    parser.add_argument("--recording", action="append", help="Exact session stem; repeat to select sessions")
    parser.add_argument("--include-edges", action="store_true", help="Include samples flagged edge_affected")
    parser.add_argument("--label-file", type=Path, default=ROOT / "data" / "labels" / "recording_labels.csv",
                        help="Shot-type labels shown for reference only; detection never uses them")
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
    readings = []
    for path in files:
        try:
            readings.append(count_recording(path, include_edges=args.include_edges))
        except (ValueError, KeyError) as error:
            parser.error(f"{path.name}: {error}")
    labels = {}
    if args.label_file.is_file():
        frame = load_labels(args.label_file)
        labels = dict(zip(frame.recording_id, frame.shot_type))
    print("Single find_peaks routine for all shot types: find_shot_peaks")
    print(f"Flagged edge samples: {'included' if args.include_edges else 'excluded'}\n")
    table = pd.DataFrame([{
        "session": result["session"], "shot_type": labels.get(result["session"]) or "unlabeled",
        "duration_s": round(result["duration_s"], 2),
        "accel_count": result["accel"].count, "gyro_count": result["gyro"].count,
        "shot_count": result["shots"].count,
    } for result in readings])
    print(table.to_string(index=False))
    print("\nshot_count = accel peaks with >= 0.4 s of gyro rotation and the arm raised >= 60 deg (the main count).")
    print("Counts are peak-based shot estimates; true event counts have not been verified.")
    if args.show_peaks:
        for result in readings:
            print(f"\n{result['session']}")
            for sensor in ("accel", "gyro", "shots"):
                print(f"  {sensor} peak times (s): " + ", ".join(f"{t:.2f}" for t in result[sensor].times_s))


if __name__ == "__main__":
    main()
