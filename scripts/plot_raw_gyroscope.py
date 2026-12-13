"""Plot directly exported gyro samples: no resampling or smoothing."""

import hashlib
import json
import sys

from plot_individual_filters import EXAMPLES
from plot_filter_examples import ROOT
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np

from basketball_shots.io import load_sensor


def main():
    destination = ROOT / "artifacts" / "preprocessing" / "raw_gyroscope"
    destination.mkdir(parents=True, exist_ok=True)
    recordings = {}
    for key, (label, recording, start, end) in EXAMPLES.items():
        path = ROOT / "data" / "raw" / recording / "Gyroscope.csv"
        stream = load_sensor(path)
        recordings[key] = (label, path, stream, np.linalg.norm(stream.axes, axis=1), start, end)
    upper = max(item[3].max() for item in recordings.values()) * 1.05
    manifest = []
    for key, (label, path, stream, magnitude, start, end) in recordings.items():
        for view in ("full", "detail"):
            mask = np.ones(len(magnitude), dtype=bool) if view == "full" else ((stream.time >= start) & (stream.time <= end))
            fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
            ax.plot(stream.time[mask], magnitude[mask], color="#0072b2", lw=1.2)
            ax.set(title=f"{label} | Raw gyroscope magnitude | {'Full recording' if view == 'full' else 'Motion detail'}",
                   xlabel="Elapsed time (s)", ylabel="Angular-speed magnitude (exported units)",
                   xlim=(stream.time[mask][0], stream.time[mask][-1]), ylim=(0, upper))
            ax.grid(alpha=.2)
            fig.savefig(destination / f"{key}_{view}.png", dpi=150)
            plt.close(fig)
        manifest.append({"class_hint": label, "recording_id": path.parent.name,
                         "source_file": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "samples": len(magnitude), "detail_start_s": start, "detail_end_s": end,
                         "transform": "sqrt(x*x + y*y + z*z) on exported samples; no filtering or resampling"})
    (destination / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved six raw gyroscope plots: {destination}")


if __name__ == "__main__":
    main()
