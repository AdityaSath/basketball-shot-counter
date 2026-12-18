"""Evaluate shot classification and counts from raw held-out-player recordings.

Each selected player is held out completely. The forest is fitted on the other
players with the parameters selected by training-only inner CV in Stage 5.
Test recordings go through preprocessing, detection, segmentation, feature
extraction and prediction directly from the raw sensor CSVs.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import CLASSES, LABEL_FILE, PLAYERS, ROOT, load_features
from export_counting import TRUE_COUNT
from predict_recording import predict_recording, train_held_out_model
from basketball_shots.io import load_labels


SUBSET = "accel"


def evaluate_player(player: str, labels: pd.DataFrame, raw_dir: Path):
    """Refit on other players, predict every raw session from the held-out player."""
    test_labels = labels[labels.participant == player].sort_values("recording_id")
    if test_labels.empty:
        raise ValueError(f"No test recordings for {player}")
    model, feature_names = train_held_out_model(SUBSET, player)
    rows, event_tables = [], []
    for label in test_labels.itertuples(index=False):
        # Only the recording directory is passed to the prediction pipeline.
        events = predict_recording(raw_dir / label.recording_id, model, feature_names)
        counts = events.predicted_shot_type.value_counts().reindex(CLASSES, fill_value=0)
        rows.append({
            "player": player,
            "recording_id": label.recording_id,
            "actual_type": label.shot_type,
            "actual_total": TRUE_COUNT,
            "detected_total": len(events),
            **{shot_type: int(counts[shot_type]) for shot_type in CLASSES},
        })
        event_tables.append(events.assign(player=player, recording_id=label.recording_id,
                                          recording_label=label.shot_type))
    return pd.DataFrame(rows), pd.concat(event_tables, ignore_index=True)


def print_results(recordings: pd.DataFrame, events: pd.DataFrame):
    """Compare detected totals, predicted class counts and recording-label agreement."""
    print("\nPer-recording results (the three class columns are predicted counts)")
    print(recordings.to_string(index=False))

    expected = pd.DataFrame({shot_type: recordings.actual_total.where(
        recordings.actual_type == shot_type, 0) for shot_type in CLASSES})
    predicted = recordings[list(CLASSES)]
    class_errors = (predicted - expected).abs()
    print("\nCounts by shot type across the test recordings")
    print(pd.DataFrame({
        "actual": expected.sum(),
        "predicted": predicted.sum(),
        "error": predicted.sum() - expected.sum(),
        "sum_absolute_session_error": class_errors.sum(),
    }).to_string())

    total_errors = (recordings.detected_total - recordings.actual_total).abs()
    print(f"\nTotal attempts: {recordings.detected_total.sum()} detected / {recordings.actual_total.sum()} actual")
    print(f"Total-count MAE: {total_errors.mean():.3f} shots per session")
    print(f"Total-count MAPE: {(100 * total_errors / recordings.actual_total).mean():.2f}%")
    print(f"Sessions with exact total counts: {(total_errors == 0).sum()} / {len(recordings)}")
    print(f"Sessions with exact counts for every type: {(class_errors.sum(axis=1) == 0).sum()} / {len(recordings)}")
    print(f"Class-count MAE: {class_errors.to_numpy().mean():.3f} shots per session per class")

    print("\nClassification agreement with recording labels")
    correct = events.predicted_shot_type == events.recording_label
    for player in recordings.player.unique():
        player_matches = correct[events.player == player]
        if player_matches.empty:
            print(f"  {player}: N/A (no detections)")
        else:
            print(f"  {player}: {player_matches.sum()} / {len(player_matches)} ({player_matches.mean():.1%})")
    if len(events):
        print(f"  Pooled: {correct.sum()} / {len(events)} ({correct.mean():.1%})")
        player_accuracy = correct.groupby(events.player).mean()
        if len(player_accuracy) > 1:
            print(f"  Mean across players with detections: {player_accuracy.mean():.1%}")
    print("\nConfusion matrix (rows = recording label, columns = predicted shot type)")
    print(pd.crosstab(events.recording_label, events.predicted_shot_type)
          .reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out-player", choices=(*PLAYERS, "all"), default="all",
                        help="Test one player, or rotate through each of the three held-out players")
    parser.add_argument("--show-events", action="store_true", help="Print each detected event's time and predicted type")
    args = parser.parse_args()

    labels = load_labels(LABEL_FILE)
    _, _, groups, _ = load_features()
    test_players = PLAYERS if args.held_out_player == "all" else (args.held_out_player,)
    print("Held-out-player raw-data evaluation — accel-only Random Forest")
    print("Each test player is excluded from classifier fitting and inner-CV parameter selection.")
    print("The detector and sensor subset were selected using this collection; the results are cross-validated estimates.")
    print("Recording-level labels and 10 attempts per session are the evaluation reference.")

    recordings, events = [], []
    for player in test_players:
        train_players = ", ".join(p for p in PLAYERS if p != player)
        print(f"\nTrain on {train_players} ({(groups != player).sum()} training windows); "
              f"test on {player} ({(labels.participant == player).sum()} raw recordings)", flush=True)
        player_recordings, player_events = evaluate_player(player, labels, ROOT / "data/raw")
        recordings.append(player_recordings)
        events.append(player_events)

    recordings = pd.concat(recordings, ignore_index=True)
    events = pd.concat(events, ignore_index=True)
    print_results(recordings, events)
    if args.show_events:
        print("\nDetected events (estimated peak times from raw recordings)")
        print(events[["player", "recording_id", "peak_time_s", "recording_label", "predicted_shot_type"]]
              .to_string(index=False, formatters={"peak_time_s": "{:.2f}".format}))


if __name__ == "__main__":
    main()
