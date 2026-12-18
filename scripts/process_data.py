"""Read raw sensor axes and write only smoothed accelerometer/gyro magnitudes.

Run: .venv/bin/python scripts/process_data.py
Acceleration: 5 Hz low-pass; gyroscope: 10 Hz low-pass; Butterworth order 4.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basketball_shots.preprocessing import MAGNITUDE_COLUMNS, ProcessingConfig, read_and_filter_recording
from basketball_shots.orientation import ARM_ANGLE_COLUMN


def process_data(data_dir: Path, output_dir: Path | None = None) -> int:
    """Save two magnitude signals plus time/edge metadata per recording."""
    raw_dir = (Path(data_dir) / "raw").resolve()
    output_dir = (output_dir or Path(data_dir) / "smoothed").resolve()
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        raise ValueError("Smoothed outputs must be outside raw/")
    if not raw_dir.is_dir():
        raise ValueError(f"Raw directory not found: {raw_dir}; run prepare_data.py first")
    recordings = []
    for directory in sorted(raw_dir.iterdir()):
        if not directory.is_dir():
            continue
        missing = [name for name in ("Accelerometer.csv", "Gyroscope.csv")
                   if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"{directory.name}: missing sensor files {missing}")
        recordings.append(directory)
    if not recordings:
        raise ValueError(f"No recordings found in {raw_dir}")

    config = ProcessingConfig()
    # Complete input validation and filtering before changing any output files.
    prepared = []
    for directory in recordings:
        frame, quality = read_and_filter_recording(directory, config)
        destination = (output_dir / f"{directory.name}.csv").resolve()
        if raw_dir == destination or raw_dir in destination.parents:
            raise ValueError(f"Output resolves into raw inputs: {destination}")
        prepared.append((directory, destination, frame, quality))

    metadata = {
        "configuration": asdict(config),
        "filter": "Raw vector magnitude first, then resample, then Butterworth SOS forward/backward on each magnitude",
        "model_input_columns": [*MAGNITUDE_COLUMNS, ARM_ANGLE_COLUMN]
        if any(ARM_ANGLE_COLUMN in frame for _, _, frame, _ in prepared) else list(MAGNITUDE_COLUMNS),
        "python_version": sys.version,
        "software_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy")},
        "notes": ["Original elapsed-time origin and exported units are retained.",
                  "Classification and counting use magnitudes and the derived arm angle when available.",
                  "Individual sensor axes are used to calculate magnitudes or arm angle.",
                  "Offline processing uses future samples; gravity is not subtracted.",
                  "edge_affected flags the first/last 0.5 seconds for review.",
                  "Unlabeled recordings are processed without inferring shot types.",
                  "arm_angle_deg: degrees between gravity direction and the recording's median "
                  "direction (upper-arm raise), from Gravity.csv; not smoothed further."],
        "recordings": {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for directory, destination, frame, quality in prepared:
        frame.to_csv(destination, index=False, float_format="%.10g")
        source_names = ["Accelerometer.csv", "Gyroscope.csv"]
        if ARM_ANGLE_COLUMN in frame:
            source_names.append("Gravity.csv")
        metadata["recordings"][directory.name] = {
            "output_samples": len(frame), "streams": quality,
            "source_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                              for name in source_names},
        }
        print(f"Smoothed {directory.name}: {len(frame)} samples")
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(prepared)} smoothed recordings to {output_dir}")
    return len(prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, help="Default: <data-dir>/smoothed")
    args = parser.parse_args()
    process_data(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
