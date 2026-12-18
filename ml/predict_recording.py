"""Demonstrate detection and classification on a raw held-out-player recording.

Refit the Stage 5 forest on the other two players using the corresponding
fold's selected hyperparameters. The recording's class label is never passed to
the detector or model. Print each event's predicted class and counts by class.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import CLASSES, FEATURES_CSV, LABEL_FILE, ML_RESULTS, PLAYERS, SIGNALS, load_features
from features import window_features
from run_models import build_pipeline
from run_sensors import SENSOR_SUBSETS, select_sensor_features
from segment_windows import cut_window
from basketball_shots.counting import detect_peaks, final_shots
from basketball_shots.io import load_labels
from basketball_shots.preprocessing import read_and_filter_recording


def train_held_out_model(subset: str, held_out_player: str,
                         features_path: Path = FEATURES_CSV,
                         per_fold_path: Path = ML_RESULTS / "03_sensors" / "per_fold.csv"):
    """Recreate a fitted Stage 5 outer-fold forest from its inner-CV choice."""
    X, y, groups, _ = load_features(features_path)
    selected = select_sensor_features(X, subset)
    per_fold = pd.read_csv(per_fold_path, dtype=str,
                           keep_default_na=False)
    match = per_fold[(per_fold.subset == subset) & (per_fold.scheme == "group") &
                     (per_fold.test_player == held_out_player)]
    if len(match) != 1:
        raise ValueError("Expected one Stage 5 outer-fold result; run ml/run_sensors.py first")
    row = match.iloc[0]
    params = {
        "select__k": "all" if row["select__k"] == "all" else int(row["select__k"]),
        "model__n_estimators": int(row["model__n_estimators"]),
        "model__max_depth": None if row["model__max_depth"] == "None" else int(row["model__max_depth"]),
        "model__min_samples_leaf": int(row["model__min_samples_leaf"]),
    }
    train = groups != held_out_player
    model = build_pipeline("rf").set_params(**params).fit(selected.loc[train], y.loc[train])
    return model, list(selected.columns)


def predict_recording(directory: Path, model, feature_names: list[str]) -> pd.DataFrame:
    """Apply the raw-to-magnitude pipeline and classify the detected shot windows."""
    frame, _ = read_and_filter_recording(directory)
    missing = set(SIGNALS) - set(frame.columns)
    if missing:
        raise ValueError(f"Recording is missing required signals: {sorted(missing)}")
    shots = final_shots(frame, detect_peaks(frame, "accel_magnitude"))
    values = frame[list(SIGNALS)].to_numpy(dtype=float)
    if shots.count == 0:
        return pd.DataFrame(columns=["peak_time_s", "predicted_shot_type"])
    feature_rows = []
    for index in shots.indices:
        window, _ = cut_window(values, int(index))
        feature_rows.append(window_features(window.T))
    X = pd.DataFrame(feature_rows).loc[:, feature_names]
    return pd.DataFrame({"peak_time_s": shots.times_s, "predicted_shot_type": model.predict(X)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Raw recording directory containing sensor CSVs")
    parser.add_argument("--held-out-player", required=True, choices=PLAYERS)
    parser.add_argument("--subset", choices=SENSOR_SUBSETS, default="accel",
                        help="Classifier signal subset (default: accel)")
    args = parser.parse_args()
    labels = load_labels(LABEL_FILE).set_index("recording_id")
    if args.recording.name in labels.index:
        actual_player = labels.at[args.recording.name, "participant"]
        if actual_player != args.held_out_player:
            parser.error(f"This recording belongs to {actual_player}; hold that player out for evaluation")
    model, features = train_held_out_model(args.subset, args.held_out_player)
    predictions = predict_recording(args.recording, model, features)
    print(f"Held-out player: {args.held_out_player}; signal subset: {args.subset}")
    print(predictions.to_string(index=False, formatters={"peak_time_s": "{:.2f}".format}))
    counts = predictions.predicted_shot_type.value_counts().reindex(CLASSES, fill_value=0)
    print(f"\nTotal detected attempts: {len(predictions)}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
