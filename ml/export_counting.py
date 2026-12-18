"""Export the final rule-based counter results for the 12 collection sessions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import LABEL_FILE, ML_RESULTS, SMOOTHED_DIR
from basketball_shots.counting import count_recording
from basketball_shots.io import load_labels

OUT_DIR = ML_RESULTS / "04_counting"
TRUE_COUNT = 10  # Team-recorded attempt count per session.


def counting_results(smoothed_dir: Path = SMOOTHED_DIR,
                     label_file: Path = LABEL_FILE) -> pd.DataFrame:
    rows = []
    labels = load_labels(label_file).sort_values("recording_id")
    for label in labels.itertuples(index=False):
        detected = count_recording(smoothed_dir / f"{label.recording_id}.csv")["shots"].count
        rows.append({"recording_id": label.recording_id, "player": label.participant,
                     "shot_type": label.shot_type, "detected_count": detected,
                     "true_count": TRUE_COUNT, "error": detected - TRUE_COUNT,
                     "absolute_error": abs(detected - TRUE_COUNT)})
    return pd.DataFrame(rows)


def main():
    results = counting_results()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "counting_results.csv", index=False)
    print(results.to_string(index=False))
    print(f"\nDetected {results.detected_count.sum()} / {results.true_count.sum()} attempts")
    print(f"Total absolute error: {results.absolute_error.sum()}")
    print(f"MAE: {results.absolute_error.mean():.4f} shots per recording")
    print(f"MAPE: {(100 * results.absolute_error / results.true_count).mean():.2f}%")


if __name__ == "__main__":
    main()
