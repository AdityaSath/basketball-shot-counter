"""Stage 5: compare Random Forest classifiers using seven signal subsets.

All subsets use the same windows, labels, outer/inner splits and model grid as
Stage 4. The detector still uses all three signals to generate shot windows.
Run from the repository root: python3 ml/run_sensors.py
"""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ML_RESULTS, SCHEMES, load_features
from run_models import METRICS, PARAM_GRIDS, nested_cv

OUT_DIR = ML_RESULTS / "03_sensors"
SENSOR_SUBSETS = {
    "accel": ("accel",),
    "gyro": ("gyro",),
    "arm": ("arm",),
    "accel_gyro": ("accel", "gyro"),
    "accel_arm": ("accel", "arm"),
    "gyro_arm": ("gyro", "arm"),
    "all": ("accel", "gyro", "arm"),
}
SUBSET_LABELS = {
    "accel": "Accel", "gyro": "Gyro", "arm": "Arm angle",
    "accel_gyro": "Accel + gyro", "accel_arm": "Accel + arm",
    "gyro_arm": "Gyro + arm", "all": "All three",
}
CROSS_SIGNAL_FEATURES = {
    "corr_accel_gyro": {"accel", "gyro"},
    "lag_accel_gyro_s": {"accel", "gyro"},
    "ratio_gyro_accel_peak": {"accel", "gyro"},
    "corr_accel_arm": {"accel", "arm"},
}


def select_sensor_features(X: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Keep features whose complete set of required signals is available."""
    sensors = set(SENSOR_SUBSETS[subset])
    columns = []
    for column in X.columns:
        if column in CROSS_SIGNAL_FEATURES:
            if CROSS_SIGNAL_FEATURES[column] <= sensors:
                columns.append(column)
        elif column.split("_", 1)[0] in sensors:
            columns.append(column)
    return X.loc[:, columns]


def sensor_grid(n_features: int) -> dict:
    """Reuse Stage 4's RF grid and cap k at the number of available features.

    'all' represents k=n_features, so equivalent numeric choices are redundant.
    """
    if n_features < 1:
        raise ValueError("A sensor subset needs at least one feature")
    grid = {name: list(values) for name, values in PARAM_GRIDS["rf"].items()}
    grid["select__k"] = [k for k in grid["select__k"]
                         if isinstance(k, int) and k < n_features] + ["all"]
    return grid


def summarize_sensors(per_fold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (subset, scheme), folds in per_fold.groupby(["subset", "scheme"], sort=False):
        row = {"subset": subset, "scheme": scheme, "n_features": int(folds.n_features.iloc[0]),
               "n_folds": len(folds)}
        for metric in ("train_accuracy", "train_f1_macro", "val_accuracy", "val_f1_macro",
                       *(f"test_{metric}" for metric in METRICS)):
            row[f"{metric}_mean"] = folds[metric].mean()
            row[f"{metric}_std"] = folds[metric].std(ddof=0)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Mean test scores and one standard deviation across outer folds."""
    x = np.arange(len(SENSOR_SUBSETS))
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8), sharex=True, layout="constrained")
    for ax, metric, title in zip(axes, ("test_accuracy", "test_f1_macro"),
                                 ("Accuracy", "Macro F1")):
        for offset, scheme, label, color in ((-.19, "group", "A: held-out player", "#C0392B"),
                                              (.19, "stratified", "B: stratified windows", "#2471A3")):
            rows = summary[summary.scheme == scheme].set_index("subset").loc[list(SENSOR_SUBSETS)]
            means = rows[f"{metric}_mean"].to_numpy()
            errors = rows[f"{metric}_std"].to_numpy()
            bars = ax.bar(x + offset, means, .36, label=label, color=color, alpha=.9,
                          yerr=errors, capsize=3)
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in means], label_type="center",
                         color="white", fontsize=9, fontweight="bold")
        ax.set_ylabel(title)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.axhline(1, color="#808080", lw=.7)
    axes[0].legend(loc="upper left", ncols=2, fontsize=10, frameon=False)
    axes[-1].set_xticks(x, [SUBSET_LABELS[s] for s in SENSOR_SUBSETS], fontsize=10)
    fig.suptitle("Random Forest: classification by signal subset", fontsize=16, weight="bold")
    fig.get_layout_engine().set(rect=(0, .045, 1, .955))
    fig.text(.5, .012, "Mean ± standard deviation across outer test folds. Shot detection uses all signals.",
             ha="center", fontsize=9, color="#444444")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_comparison(n_jobs: int = -1) -> pd.DataFrame:
    X, y, groups, meta = load_features()
    rows = []
    predictions = meta.copy()
    for subset in SENSOR_SUBSETS:
        features = select_sensor_features(X, subset)
        grid = sensor_grid(features.shape[1])
        for scheme in SCHEMES:
            start = time.monotonic()
            print(f"Running {SUBSET_LABELS[subset]} / {scheme}: {features.shape[1]} features", flush=True)
            result = nested_cv(features, y, groups, "rf", scheme, grid=grid, n_jobs=n_jobs)
            if result["pooled"].isna().any():
                raise RuntimeError(f"Missing outer-test predictions for {subset}/{scheme}")
            predictions[f"pred_{subset}_{scheme}"] = result["pooled"].to_numpy()
            rows.extend({"subset": subset, "n_features": features.shape[1], **row}
                        for row in result["rows"])
            test_f1 = np.mean([r["test_f1_macro"] for r in result["rows"]])
            print(f"  Test macro F1: {test_f1:.3f} ({time.monotonic() - start:.1f}s)", flush=True)
    per_fold = pd.DataFrame(rows)
    summary = summarize_sensors(per_fold)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(OUT_DIR / "per_fold.csv", index=False, float_format="%.6f")
    predictions.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    summary.to_csv(OUT_DIR / "sensor_comparison.csv", index=False, float_format="%.6f")
    plot_comparison(summary, OUT_DIR / "sensor_comparison.png")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=-1, help="GridSearchCV jobs (default: all CPUs)")
    args = parser.parse_args()
    summary = run_comparison(n_jobs=args.jobs)
    print(summary[["subset", "scheme", "n_features", "test_accuracy_mean", "test_f1_macro_mean"]]
          .round(4).to_string(index=False))
    print(f"Saved sensor comparison to {OUT_DIR}")


if __name__ == "__main__":
    main()
