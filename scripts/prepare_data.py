"""Extract original recordings and inventory accelerometer/gyroscope streams.

Uses only Python's standard library. Filenames supply hints, never verified labels.
Input ZIPs are removed after successful extraction and inventory writing.
"""

import argparse
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import statistics
import zipfile


def profile(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"seconds_elapsed", "x", "y", "z"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected sensor columns: {path}")
        times = [float(row["seconds_elapsed"]) for row in reader]
    differences = [b - a for a, b in zip(times, times[1:])]
    positive = [dt for dt in differences if dt > 0]
    median_dt = statistics.median(positive) if positive else None
    return {
        "rows": len(times),
        "duration_s": round(times[-1] - times[0], 6) if times else 0,
        "median_hz": round(1 / median_dt, 3) if median_dt else "",
        "nonincreasing_timestamps": sum(dt <= 0 for dt in differences),
        "gaps_over_3x_median": sum(dt > 3 * median_dt for dt in positive)
        if median_dt else 0,
    }


def filename_hints(stem):
    name = stem.lower()
    participant = next((p for p in ("aditya", "jayant", "neal")
                        if name.startswith(p)), "")
    # Preserve the source archive's misspelling; normalize only this hint.
    if name.startswith("aditys_"):
        participant = "aditya"
    label = ("layup" if "layup" in name else
             "free_throw" if "free" in name else
             "three_pointer" if "_3" in name else "")
    return participant, label


def prepare(data_dir):
    archives = sorted(data_dir.glob("*.zip"))
    if not archives:
        if any((data_dir / "raw").glob("*/Accelerometer.csv")):
            print("No new ZIPs; existing raw recordings are ready.")
            return
        raise ValueError(f"No ZIP archives in {data_dir}")
    rows = []
    for archive in archives:
        destination = data_dir / "raw" / archive.stem
        with zipfile.ZipFile(archive) as source:
            # Preflight paths and existing content before writing this archive.
            entries = []
            for member in source.infolist():
                relative = PurePosixPath(member.filename)
                if relative.is_absolute() or ".." in relative.parts or "\\" in member.filename:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                if member.is_dir():
                    continue
                target = destination.joinpath(*relative.parts)
                if not target.resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Archive path escapes destination: {target}")
                content = source.read(member)  # Also verifies the ZIP CRC.
                if target.exists() and target.read_bytes() != content:
                    raise ValueError(f"Refusing to overwrite changed file: {target}")
                entries.append((target, content))
            for target, content in entries:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(content)
        participant, label = filename_hints(archive.stem)
        metadata = next(csv.DictReader(io.StringIO(
            (destination / "Metadata.csv").read_text(encoding="utf-8-sig"))))
        row = {
            "recording_id": archive.stem,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "participant_hint": participant,
            "class_hint": label,
            "filename_shot_count_hint": "10" if "_10" in archive.stem.lower() else "",
            "device_name": metadata.get("device name", ""),
            "annotation_bytes": (destination / "Annotation.csv").stat().st_size,
        }
        for sensor in ("Accelerometer", "Gyroscope"):
            row.update({f"{sensor.lower()}_{key}": value
                        for key, value in profile(destination / f"{sensor}.csv").items()})
        rows.append(row)
    inventory = data_dir / "raw" / "inventory.csv"
    if inventory.exists():
        with inventory.open(newline="", encoding="utf-8") as stream:
            previous = {row["recording_id"]: row for row in csv.DictReader(stream)}
        previous.update({row["recording_id"]: row for row in rows})
        inventory_rows = [previous[key] for key in sorted(previous)]
    else:
        inventory_rows = rows
    with inventory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(inventory_rows)
    # Extraction, metadata parsing, and inventory writing have all succeeded.
    # The byte-identical extracted CSVs are now the retained raw source.
    for archive in archives:
        archive.unlink()
    print(f"Prepared {len(rows)} recordings in {data_dir / 'raw'}")
    print(f"Inventory: {inventory}")
    for row in rows:
        print(f"{row['recording_id']}: {row['class_hint'] or 'UNKNOWN'}, "
              f"{row['accelerometer_rows']} accel samples, "
              f"{row['accelerometer_duration_s']:.2f}s, "
              f"{row['accelerometer_median_hz']} Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data")
    prepare(parser.parse_args().data_dir.resolve())
