"""Run preprocessing and all completed ML experiment stages in order."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    "scripts/process_data.py",
    "ml/segment_windows.py",
    "ml/features.py",
    "ml/run_decision_tree.py",
    "ml/run_models.py",
    "ml/run_sensors.py",
    "ml/export_counting.py",
)


def main():
    for script in STEPS:
        print(f"\nRunning {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
