"""Shared paths, constants and loaders for the shot-type classification pipeline (ml/).

Also holds the two cross-validation schemes (spec section 5) used by stages 3-5.
"""

from pathlib import Path
from typing import Iterator, NamedTuple, Optional
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

SMOOTHED_DIR = ROOT / "data" / "smoothed"
LABEL_FILE = ROOT / "data" / "labels" / "recording_labels.csv"
ML_DIR = ROOT / "ml"
ML_DATA = ML_DIR / "data"
ML_RESULTS = ML_DIR / "results"
WINDOWS_CSV = ML_DATA / "windows.csv"
WINDOWS_NPZ = ML_DATA / "windows.npz"
FEATURES_CSV = ML_DATA / "features.csv"

# Columns of features.csv that are NOT features. load_features() strips them from X so later
# stages cannot train on the player, recording or label by accident.
METADATA_COLUMNS = ["window_id", "recording_id", "player", "shot_type"]

SAMPLE_RATE = 100                       # Hz (smoothed CSVs are on a uniform 100 Hz grid)
WINDOW_PRE_S = 1.5                      # seconds before the detected peak
WINDOW_POST_S = 1.0                     # seconds after the detected peak (exclusive)
PRE_SAMPLES = int(round(WINDOW_PRE_S * SAMPLE_RATE))    # 150
POST_SAMPLES = int(round(WINDOW_POST_S * SAMPLE_RATE))  # 100
WINDOW_SAMPLES = PRE_SAMPLES + POST_SAMPLES             # 250; the peak is at index PRE_SAMPLES

SIGNALS = ("accel_magnitude", "gyro_magnitude", "arm_angle_deg")
SIGNAL_LABELS = {
    "accel_magnitude": "Accel magnitude (m/s²)",
    "gyro_magnitude": "Gyro magnitude (rad/s)",
    "arm_angle_deg": "Arm angle (deg)",
}
CLASSES = ("layup", "free_throw", "three_pointer")
CLASS_LABELS = {"layup": "Layup", "free_throw": "Free throw", "three_pointer": "Three-pointer"}
PLAYERS = ("aditya", "jayant", "neal")


def window_time_axis() -> np.ndarray:
    """Seconds relative to the peak for each of the WINDOW_SAMPLES samples (-1.5 .. +0.99)."""
    return (np.arange(WINDOW_SAMPLES) - PRE_SAMPLES) / SAMPLE_RATE


def load_windows(csv_path: Path = WINDOWS_CSV, npz_path: Path = WINDOWS_NPZ):
    """Return (index DataFrame, signals array [n, len(SIGNALS), WINDOW_SAMPLES]) in matching order."""
    index = pd.read_csv(csv_path)
    with np.load(npz_path, allow_pickle=False) as data:
        signals = data["signals"]
        ids = data["window_id"].astype(str)
    if list(ids) != index.window_id.astype(str).tolist():
        raise ValueError("windows.csv and windows.npz are out of sync; rerun ml/segment_windows.py")
    return index, signals


def load_features(csv_path: Path = FEATURES_CSV):
    """Return (X, y, groups, meta) from features.csv.

    X: DataFrame of feature columns only (no metadata), y: shot_type Series,
    groups: player Series (for GroupKFold), meta: the METADATA_COLUMNS DataFrame.
    """
    table = pd.read_csv(csv_path)
    missing = [c for c in METADATA_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing metadata columns {missing}; rerun ml/features.py")
    meta = table[METADATA_COLUMNS].copy()
    X = table.drop(columns=METADATA_COLUMNS)
    return X, table["shot_type"].copy(), table["player"].copy(), meta


# ---------------------------------------------------------------------------
# Cross-validation schemes (spec section 5)
#   "group"      (A): does it work on a NEW player?   outer test fold = one whole player
#   "stratified" (B): does it work on a player already seen?  random stratified 20% test
# ---------------------------------------------------------------------------

SCHEMES = ("group", "stratified")
SCHEME_LABELS = {
    "group": "A. GroupKFold by player (new player)",
    "stratified": "B. StratifiedKFold (player already seen)",
}
RANDOM_STATE = 42


class Fold(NamedTuple):
    scheme: str
    fold: int                    # 1-based
    train_idx: np.ndarray        # positional indices into X / y / groups
    test_idx: np.ndarray
    test_player: Optional[str]   # the held-out player for scheme "group", else None


def _check_scheme(scheme: str) -> None:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown CV scheme {scheme!r}; use one of {SCHEMES}")


def make_outer_cv(scheme: str):
    """Outer splitter (gives the TEST folds). Group: one player per fold. Stratified: 5 folds."""
    _check_scheme(scheme)
    if scheme == "group":
        return GroupKFold(n_splits=len(PLAYERS))
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_inner_cv(scheme: str):
    """Inner splitter (gives the VALIDATION folds for GridSearchCV, Stage 4).

    Group: GroupKFold(2) on the two training players, so GridSearchCV must be fit with
    groups=<training players>. Stratified: same settings as the outer splitter.
    """
    _check_scheme(scheme)
    if scheme == "group":
        return GroupKFold(n_splits=2)
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def outer_folds(X, y, groups, scheme: str) -> Iterator[Fold]:
    """Yield the outer folds of a scheme. Group folds are ordered by test player name."""
    _check_scheme(scheme)
    y = np.asarray(y)
    groups = np.asarray(groups)
    split_groups = groups if scheme == "group" else None   # StratifiedKFold ignores (and warns about) groups
    splits = list(make_outer_cv(scheme).split(X, y, split_groups))
    if scheme == "group":
        for _, test_idx in splits:
            players = np.unique(groups[test_idx])
            if len(players) != 1:
                raise RuntimeError(f"group fold should hold one player, got {players}")
        splits.sort(key=lambda s: str(groups[s[1][0]]))
    for k, (train_idx, test_idx) in enumerate(splits, start=1):
        player = str(groups[test_idx[0]]) if scheme == "group" else None
        yield Fold(scheme, k, np.asarray(train_idx), np.asarray(test_idx), player)


def inner_splits(X_train, y_train, groups_train, scheme: str):
    """List of (train, validation) index pairs inside an outer training set (positional)."""
    split_groups = np.asarray(groups_train) if scheme == "group" else None
    return list(make_inner_cv(scheme).split(X_train, np.asarray(y_train), split_groups))


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> np.ndarray:
    """Save a confusion matrix (rows = true class, CLASSES order): count + row % per cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(CLASSES))
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    names = [CLASS_LABELS[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.0f}%)", ha="center", va="center",
                    fontsize=13, color="white" if row_pct[i, j] > 55 else "black")
    ax.set_xticks(range(len(CLASSES)), names, fontsize=11)
    ax.set_yticks(range(len(CLASSES)), names, fontsize=11)
    ax.set_xlabel("Predicted shot type", fontsize=11)
    ax.set_ylabel("True shot type", fontsize=11)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return cm
