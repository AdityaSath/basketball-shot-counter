"""Stage 4: model comparison with nested GridSearchCV (spec section 7).

Three models (decision tree, KNN, random forest), each a Pipeline that starts with
SelectKBest(f_classif), tuned with GridSearchCV inside every outer fold of both CV schemes:
  A. "group"      outer GroupKFold(3) by player, inner GroupKFold(2) on the 2 training players
  B. "stratified" outer and inner StratifiedKFold(5, shuffle=True, random_state=42)

Per outer fold:  train score      = best (refit) pipeline on the outer-training data
                 validation score = GridSearchCV best_score_ (mean inner-CV macro F1)
                 test score       = outer test fold (never seen during tuning)  <- the number to report

Run from the repository root:  python3 ml/run_models.py
Writes ml/results/02_models/.
"""

from collections import Counter
from pathlib import Path
import sys
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, f1_score, make_scorer, precision_recall_fscore_support,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (CLASSES, ML_RESULTS, PLAYERS, RANDOM_STATE, SCHEME_LABELS, SCHEMES, inner_splits,
                    load_features, outer_folds, plot_confusion_matrix)

OUT_DIR = ML_RESULTS / "02_models"
MODELS = ("dt", "knn", "rf")
MODEL_LABELS = {"dt": "Decision tree", "knn": "KNN", "rf": "Random forest"}
MODEL_COLORS = {"dt": "#7f8c8d", "knn": "#8e44ad", "rf": "#27ae60"}
SCHEME_SHORT = {"group": "A (new player)", "stratified": "B (player seen)"}
SCHEME_COLORS = {"group": "#c0392b", "stratified": "#2471a3"}
# zero_division=0: a weak candidate (e.g. a depth-1 tree) can predict only two of the three
# classes on an inner validation fold; precision for the missing class is then 0 (same value
# sklearn uses by default) without an UndefinedMetricWarning per fit.
SCORING = {"f1_macro": make_scorer(f1_score, average="macro", zero_division=0, pos_label=None),
           "accuracy": "accuracy",
           "precision_macro": make_scorer(precision_score, average="macro", zero_division=0, pos_label=None),
           "recall_macro": make_scorer(recall_score, average="macro", zero_division=0, pos_label=None)}
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
K_VALUES = [10, 20, 40, "all"]
TOP_N = 20

# Grids exactly as spec section 7. Pipeline steps are named "select", ("scale",) "model".
PARAM_GRIDS = {
    "dt": {"select__k": K_VALUES,
           "model__max_depth": list(range(1, 11)) + [None],
           "model__min_samples_leaf": [1, 2, 4, 8],
           "model__criterion": ["gini", "entropy"]},
    "knn": {"select__k": K_VALUES,
            "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]},
    "rf": {"select__k": K_VALUES,
           "model__n_estimators": [50, 100, 200, 500],
           "model__max_depth": [None, 3, 5, 10],
           "model__min_samples_leaf": [1, 2, 4]},
}

# Validation curves (diagnostic only, on the OUTER folds): model -> (param, values, x label, file)
CURVES = {
    "knn": ("model__n_neighbors", [1, 3, 5, 7, 9, 11, 15], "n_neighbors", "validation_curve_knn_k.png"),
    "dt": ("model__max_depth", list(range(1, 11)) + [None], "max_depth (None = unlimited)",
           "validation_curve_dt_depth.png"),
    "rf": ("model__n_estimators", [10, 25, 50, 100, 200, 500], "n_estimators",
           "validation_curve_rf_trees.png"),
}


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

def build_pipeline(model: str) -> Pipeline:
    """SelectKBest first in every pipeline; StandardScaler only for KNN (distance-based).

    Trees and forests split on one feature at a time, so the scale of a feature does not
    change them and they get no scaler.
    """
    select = ("select", SelectKBest(score_func=f_classif, k="all"))
    if model == "dt":
        return Pipeline([select, ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))])
    if model == "knn":
        return Pipeline([select, ("scale", StandardScaler()), ("model", KNeighborsClassifier())])
    if model == "rf":
        return Pipeline([select, ("model", RandomForestClassifier(random_state=RANDOM_STATE))])
    raise ValueError(f"unknown model {model!r}; use one of {MODELS}")


def check_knn_grid(grid: dict, splits) -> None:
    """KNN cannot ask for more neighbours than there are training windows in a fold."""
    k_max = max(grid.get("model__n_neighbors", [0]))
    smallest = min(len(tr) for tr, _ in splits)
    if k_max > smallest:
        raise ValueError(f"n_neighbors={k_max} > smallest inner training fold ({smallest} windows)")


def check_f_classif(X_train, y_train, splits) -> None:
    """Fail loudly if f_classif would warn (constant feature -> division by zero -> NaN score)
    on the outer-training data or any inner training fold. GridSearchCV runs in worker
    processes, so warnings raised there would only be printed, not caught."""
    parts = [np.arange(len(X_train))] + [tr for tr, _ in splits]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for idx in parts:
            F, _ = f_classif(X_train.iloc[idx], y_train.iloc[idx])
            if not np.isfinite(F).all():
                raise ValueError("f_classif produced a non-finite score (constant feature in a fold)")


def selected_feature_mask(pipeline: Pipeline, n_features: int) -> np.ndarray:
    """Boolean mask over the ORIGINAL feature columns kept by the fitted SelectKBest."""
    mask = pipeline.named_steps["select"].get_support()
    if len(mask) != n_features:
        raise ValueError("selector mask does not match the number of input features")
    return mask


def importance_in_original_space(pipeline: Pipeline, n_features: int) -> np.ndarray:
    """RF impurity importance mapped back to all input features (not selected -> 0)."""
    mask = selected_feature_mask(pipeline, n_features)
    full = np.zeros(n_features)
    full[mask] = pipeline.named_steps["model"].feature_importances_
    return full


def scores(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(CLASSES),
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p,
            "recall_macro": r, "f1_macro": f}


def param_str(value) -> str:
    return "None" if value is None else str(value)


# ---------------------------------------------------------------------------
# Nested cross-validation
# ---------------------------------------------------------------------------

def nested_cv(X, y, groups, model: str, scheme: str, grid=None, n_jobs=-1) -> dict:
    """Run nested CV for one model x scheme.

    Returns dict with: rows (one per outer fold), pooled (Series of test predictions),
    cv_results (DataFrame, all outer folds), masks [folds, features] of selected features,
    importances [folds, features] (RF only, else None).
    """
    grid = PARAM_GRIDS[model] if grid is None else grid
    n_feat = X.shape[1]
    rows, cv_tables, masks, importances = [], [], [], []
    pooled = pd.Series(index=y.index, dtype=object)
    for f in outer_folds(X, y, groups, scheme):
        Xtr, ytr, gtr = X.iloc[f.train_idx], y.iloc[f.train_idx], groups.iloc[f.train_idx]
        Xte, yte = X.iloc[f.test_idx], y.iloc[f.test_idx]
        # Inner (validation) splits are built from the outer-training windows only. For A this is
        # GroupKFold(2) on the two training players' groups (common.inner_splits); passing the
        # precomputed splits is the same as cv=GroupKFold(2) with groups=gtr.
        splits = inner_splits(Xtr, ytr, gtr, scheme)
        if model == "knn":
            check_knn_grid(grid, splits)
        check_f_classif(Xtr, ytr, splits)
        search = GridSearchCV(build_pipeline(model), grid, cv=splits, scoring=SCORING,
                              refit="f1_macro", n_jobs=n_jobs, error_score="raise")
        with warnings.catch_warnings():
            # sklearn 1.5 builds the cv_results_ "param_*" columns by casting an uninitialised
            # np.empty() buffer to the parameter dtype and then masking all of it; when the garbage
            # happens to be NaN numpy warns. Cosmetic only (every value is overwritten/masked).
            warnings.filterwarnings("ignore", message="invalid value encountered in cast",
                                    category=RuntimeWarning, module="numpy.ma.core")
            search.fit(Xtr, ytr)
        best = search.best_estimator_
        pred_te = best.predict(Xte)
        pooled.iloc[f.test_idx] = pred_te

        row = {"model": model, "scheme": scheme, "fold": f.fold, "test_player": f.test_player or "",
               "n_train": len(f.train_idx), "n_test": len(f.test_idx)}
        for name in grid:
            row[name] = param_str(search.best_params_[name])
        mask = selected_feature_mask(best, n_feat)
        row["n_selected"] = int(mask.sum())
        row["val_f1_macro"] = search.best_score_
        row["val_accuracy"] = search.cv_results_["mean_test_accuracy"][search.best_index_]
        for split, s in (("train", scores(ytr, best.predict(Xtr))), ("test", scores(yte, pred_te))):
            for k, v in s.items():
                row[f"{split}_{k}"] = v
        rows.append(row)

        table = pd.DataFrame(search.cv_results_)
        table = table.drop(columns=["params"])
        for c in [c for c in table.columns if c.startswith("param_")]:
            table[c] = table[c].map(param_str)
        table.insert(0, "outer_fold", f.fold)
        table.insert(1, "test_player", f.test_player or "")
        cv_tables.append(table)
        masks.append(mask)
        importances.append(importance_in_original_space(best, n_feat) if model == "rf" else None)

    return {"rows": rows, "pooled": pooled, "cv_results": pd.concat(cv_tables, ignore_index=True),
            "masks": np.array(masks), "importances": np.array(importances) if model == "rf" else None}


def most_common_params(rows, grid_keys) -> dict:
    """param -> (value, count, n_folds), most frequent value per parameter (first seen wins ties)."""
    out = {}
    for key in grid_keys:
        values = [r[key] for r in rows]
        value, count = Counter(values).most_common(1)[0]
        out[key] = (value, count, len(values))
    return out


def params_text(common: dict) -> str:
    parts = []
    for key, (value, count, n) in common.items():
        name = key.split("__", 1)[1] if key.startswith("model__") else "k"
        parts.append(f"{name}={value} ({count}/{n})")
    return ", ".join(parts)


def summarise(per_fold: pd.DataFrame, best_params: dict) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for scheme in SCHEMES:
            sub = per_fold[(per_fold.model == model) & (per_fold.scheme == scheme)]
            row = {"model": model, "scheme": scheme, "n_folds": len(sub)}
            cols = ["train_accuracy", "train_f1_macro", "val_accuracy", "val_f1_macro"] + \
                   [f"test_{m}" for m in METRICS]
            for c in cols:
                row[f"{c}_mean"] = sub[c].mean()
                row[f"{c}_std"] = sub[c].std(ddof=0)
            row["most_common_best_params"] = params_text(best_params[(model, scheme)])
            rows.append(row)
    return pd.DataFrame(rows)


def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def summary_markdown(summary: pd.DataFrame) -> str:
    lines = ["# Stage 4: model comparison (nested GridSearchCV)", "",
             "Mean ± std over outer folds (A: 3 folds = one held-out player each; B: 5 stratified folds).",
             "Train = best pipeline refit on the outer-training data; validation = mean inner-CV score of the "
             "chosen settings (GridSearchCV `best_score_`); **test = outer fold, never used for tuning**.", "",
             "| Model | Scheme | Train acc | Train F1 | Val acc | Val F1 | **Test acc** | **Test F1** | "
             "Test precision | Test recall |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in summary.iterrows():
        vals = [fmt(r[f"{c}_mean"], r[f"{c}_std"]) for c in
                ("train_accuracy", "train_f1_macro", "val_accuracy", "val_f1_macro", "test_accuracy",
                 "test_f1_macro", "test_precision_macro", "test_recall_macro")]
        vals[4], vals[5] = f"**{vals[4]}**", f"**{vals[5]}**"
        lines.append(f"| {MODEL_LABELS[r.model]} | {SCHEME_SHORT[r.scheme]} | " + " | ".join(vals) + " |")
    lines += ["", "F1, precision and recall are macro averages over the three shot types.", "",
              "## Most common best hyperparameters (count = outer folds that chose the value)", "",
              "| Model | Scheme | Best parameters |", "| --- | --- | --- |"]
    for _, r in summary.iterrows():
        lines.append(f"| {MODEL_LABELS[r.model]} | {SCHEME_SHORT[r.scheme]} | {r.most_common_best_params} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_per_player(per_fold: pd.DataFrame, path: Path):
    sub = per_fold[per_fold.scheme == "group"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    width = 0.26
    x = np.arange(len(PLAYERS))
    for i, model in enumerate(MODELS):
        accs = [sub[(sub.model == model) & (sub.test_player == p)].test_accuracy.iloc[0] for p in PLAYERS]
        bars = ax.bar(x + (i - 1) * width, accs, width, label=MODEL_LABELS[model], color=MODEL_COLORS[model])
        for b, a in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=9)
    n = {p: int(sub[sub.test_player == p].n_test.iloc[0]) for p in PLAYERS}
    ax.set_xticks(x, [f"{p.capitalize()} (n={n[p]})" for p in PLAYERS])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Test accuracy (held-out player)")
    ax.set_title("Scheme A (new player): test accuracy when each player is held out\n"
                 "trained and tuned on the other two players only", fontsize=11)
    ax.axhline(1 / 3, color="black", lw=0.7, ls=":", label="chance (1/3)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_group_vs_stratified(per_fold: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    width = 0.36
    x = np.arange(len(MODELS))
    for i, scheme in enumerate(SCHEMES):
        means, stds = [], []
        for j, model in enumerate(MODELS):
            vals = per_fold[(per_fold.model == model) & (per_fold.scheme == scheme)].test_f1_macro
            means.append(vals.mean())
            stds.append(vals.std(ddof=0))
            ax.scatter(np.full(len(vals), x[j] + (i - 0.5) * width), vals, color="black", s=12, zorder=3)
        bars = ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, capsize=4, color=SCHEME_COLORS[scheme],
                      alpha=0.8, label=SCHEME_LABELS[scheme])
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, 0.04, f"{m:.2f}\n±{s:.2f}", ha="center",
                    fontsize=9, color="white", fontweight="bold")
    for j, model in enumerate(MODELS):
        a = per_fold[(per_fold.model == model) & (per_fold.scheme == "group")].test_f1_macro.mean()
        b = per_fold[(per_fold.model == model) & (per_fold.scheme == "stratified")].test_f1_macro.mean()
        ax.text(x[j], 1.07, f"gap B−A: {b - a:+.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [MODEL_LABELS[m] for m in MODELS])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test macro F1 (outer folds)")
    ax.set_title("New player (A) vs. player already seen (B): test macro F1, mean ± std over outer folds\n"
                 "dots = individual outer folds", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def curve_fixed_params(model, scheme, best_params, sweep):
    """Other parameters fixed at the most common nested-CV choice for this model x scheme."""
    return {k: (None if v == "None" else (int(v) if v.isdigit() else v))
            for k, (v, _, _) in best_params[(model, scheme)].items() if k != sweep}


def validation_curves(X, y, groups, best_params):
    tables = {}
    for model, (param, values, _, _) in CURVES.items():
        rows = []
        for scheme in SCHEMES:
            folds = list(outer_folds(X, y, groups, scheme))
            cv = [(f.train_idx, f.test_idx) for f in folds]
            fixed = curve_fixed_params(model, scheme, best_params, param)
            pipe = build_pipeline(model).set_params(**fixed)
            tr, te = validation_curve(pipe, X, y, param_name=param, param_range=values, cv=cv,
                                      scoring="f1_macro", n_jobs=-1)
            for v, a, b in zip(values, tr, te):
                rows.append({"scheme": scheme, "value": param_str(v), "train_mean": a.mean(),
                             "train_std": a.std(), "test_mean": b.mean(), "test_std": b.std(),
                             "fixed": ", ".join(f"{k.split('__')[-1] if k.startswith('model') else 'k'}="
                                                f"{param_str(val)}" for k, val in fixed.items())})
        tables[model] = pd.DataFrame(rows)
    return tables


def plot_validation_curve(model, table, path):
    param, values, xlabel, _ = CURVES[model]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    x = np.arange(len(values))
    for ax, scheme in zip(axes, SCHEMES):
        sub = table[table.scheme == scheme]
        for split, color, ls, label in (("train", "#7f8c8d", "--", "train"),
                                        ("test", SCHEME_COLORS[scheme], "-", "held-out outer fold")):
            m, s = sub[f"{split}_mean"].to_numpy(), sub[f"{split}_std"].to_numpy()
            ax.plot(x, m, ls, color=color, marker="o", ms=4, lw=1.8, label=f"{label} macro F1 (mean)")
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, label=f"{label} ± 1 std over folds")
        ax.set_xticks(x, [param_str(v) for v in values])
        ax.set_xlabel(xlabel)
        ax.set_title(f"{SCHEME_LABELS[scheme]}\nfixed: {sub.fixed.iloc[0]}", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Macro F1")
    fig.suptitle(f"{MODEL_LABELS[model]} validation curve: train vs. held-out score by {xlabel.split(' ')[0]} "
                 "(other settings = most common nested-CV choice per scheme)", fontsize=11)
    fig.text(0.5, 0.01, "Diagnostic only: scores on the OUTER folds of each scheme (A: 3 players, B: 5 folds). "
             "Nothing is tuned from this plot; tuning is the nested GridSearchCV.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rf_importance(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, scheme in zip(axes, SCHEMES):
        mean, std = f"{scheme}_mean", f"{scheme}_std"
        top = table.sort_values(mean, ascending=False).head(TOP_N)[::-1]
        ax.barh(top.feature, top[mean], xerr=[np.minimum(top[std], top[mean]), top[std]],
                color=SCHEME_COLORS[scheme], alpha=0.85, capsize=2, error_kw={"lw": 0.8})
        n_nonzero = int((table[mean] > 0).sum())
        ax.set_title(f"{SCHEME_LABELS[scheme]}\n{n_nonzero} of {len(table)} features non-zero; top {TOP_N} shown",
                     fontsize=11)
        ax.set_xlabel("Mean decrease in impurity (sums to 1 per forest; not selected = 0)")
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Random forest impurity importance of the best (tuned) forest in each outer fold, "
                 f"mapped back through SelectKBest, mean ± std over outer folds, top {TOP_N}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_selection_frequency(freq: pd.DataFrame, per_fold: pd.DataFrame, path: Path):
    cols = [f"{m}_{s}" for m in MODELS for s in SCHEMES]
    n_folds = {c: per_fold[(per_fold.model + "_" + per_fold.scheme) == c].shape[0] for c in cols}
    share = pd.DataFrame({c: freq[c] / n_folds[c] for c in cols})
    share.index = freq.feature
    order = share.mean(axis=1).sort_values(ascending=False).index[:TOP_N]
    top = share.loc[order]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.imshow(top.to_numpy(), cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for i, feat in enumerate(order):
        for j, c in enumerate(cols):
            count = int(freq.set_index("feature").loc[feat, c])
            ax.text(j, i, f"{count}/{n_folds[c]}", ha="center", va="center", fontsize=9,
                    color="white" if top.iloc[i, j] > 0.6 else "black")
    ks = []
    for c in cols:
        m, s = c.split("_", 1)
        sub = per_fold[(per_fold.model == m) & (per_fold.scheme == s)]
        ks.append(",".join(sub.select__k.astype(str)))
    ax.set_xticks(range(len(cols)), [f"{MODEL_LABELS[c.split('_', 1)[0]]}\n{'A' if c.endswith('group') else 'B'}"
                                     f"\nk: {k}" for c, k in zip(cols, ks)], fontsize=9)
    ax.set_yticks(range(len(order)), order, fontsize=10)
    ax.set_title(f"How often SelectKBest kept each feature in the tuned pipeline of each outer fold "
                 f"(top {TOP_N} by average share)\n"
                 "cell = outer folds that kept the feature; k = chosen k per fold "
                 "(k=all keeps every feature)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, groups, meta = load_features()
    names = list(X.columns)
    print(f"Loaded {len(X)} windows x {X.shape[1]} features")

    results = {}
    for model in MODELS:
        for scheme in SCHEMES:
            t0 = time.time()
            res = nested_cv(X, y, groups, model, scheme)
            results[(model, scheme)] = res
            res["cv_results"].to_csv(OUT_DIR / f"gridsearch_{model}_{scheme}.csv", index=False,
                                     float_format="%.4f")
            test_f1 = [r["test_f1_macro"] for r in res["rows"]]
            print(f"  {MODEL_LABELS[model]:<14} {scheme:<10} test F1 {np.mean(test_f1):.3f}  "
                  f"({time.time() - t0:.0f} s)")

    per_fold = pd.DataFrame([r for res in results.values() for r in res["rows"]])
    param_cols = list(dict.fromkeys(k for m in MODELS for k in PARAM_GRIDS[m]))
    lead = ["model", "scheme", "fold", "test_player", "n_train", "n_test"]
    per_fold = per_fold[lead + param_cols + [c for c in per_fold.columns if c not in lead + param_cols]]
    per_fold.to_csv(OUT_DIR / "per_fold.csv", index=False, float_format="%.4f")

    best_params = {(m, s): most_common_params(results[(m, s)]["rows"], PARAM_GRIDS[m])
                   for m in MODELS for s in SCHEMES}
    summary = summarise(per_fold, best_params)
    summary.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.4f")
    (OUT_DIR / "summary.md").write_text(summary_markdown(summary))

    for (model, scheme), res in results.items():
        acc = accuracy_score(y, res["pooled"])
        plot_confusion_matrix(y, res["pooled"],
                              f"{MODEL_LABELS[model]} (tuned, nested CV)\n{SCHEME_LABELS[scheme]}\n"
                              f"pooled outer test predictions (n={len(y)}), accuracy {acc:.2f}",
                              OUT_DIR / f"confusion_{model}_{scheme}.png")

    preds = meta[["window_id", "player", "shot_type"]].copy()
    for (model, scheme), res in results.items():
        preds[f"pred_{model}_{scheme}"] = res["pooled"].to_numpy()
    preds.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    plot_per_player(per_fold, OUT_DIR / "per_player_accuracy.png")
    plot_group_vs_stratified(per_fold, OUT_DIR / "group_vs_stratified.png")

    curves = validation_curves(X, y, groups, best_params)
    for model, table in curves.items():
        table.to_csv(OUT_DIR / CURVES[model][3].replace(".png", ".csv"), index=False, float_format="%.4f")
        plot_validation_curve(model, table, OUT_DIR / CURVES[model][3])

    imp = pd.DataFrame({"feature": names})
    for scheme in SCHEMES:
        arr = results[("rf", scheme)]["importances"]
        imp[f"{scheme}_mean"] = arr.mean(axis=0)
        imp[f"{scheme}_std"] = arr.std(axis=0)
        imp[f"{scheme}_rank"] = imp[f"{scheme}_mean"].rank(ascending=False, method="min").astype(int)
    imp = imp.sort_values("group_mean", ascending=False).reset_index(drop=True)
    imp.to_csv(OUT_DIR / "rf_feature_importance.csv", index=False, float_format="%.5f")
    plot_rf_importance(imp, OUT_DIR / "rf_feature_importance.png")

    freq = pd.DataFrame({"feature": names})
    for (model, scheme), res in results.items():
        freq[f"{model}_{scheme}"] = res["masks"].sum(axis=0)
    freq["total"] = freq[[f"{m}_{s}" for m in MODELS for s in SCHEMES]].sum(axis=1)
    freq = freq.sort_values(["total", "feature"], ascending=[False, True]).reset_index(drop=True)
    freq.to_csv(OUT_DIR / "feature_selection_frequency.csv", index=False)
    plot_selection_frequency(freq, per_fold, OUT_DIR / "feature_selection_frequency.png")

    # Console summary
    print(f"\nOutputs in {OUT_DIR}\n")
    for _, r in summary.iterrows():
        print(f"{MODEL_LABELS[r.model]:<14} {SCHEME_SHORT[r.scheme]:<16} "
              f"train acc {fmt(r.train_accuracy_mean, r.train_accuracy_std)}  "
              f"val F1 {fmt(r.val_f1_macro_mean, r.val_f1_macro_std)}  "
              f"test acc {fmt(r.test_accuracy_mean, r.test_accuracy_std)}  "
              f"test F1 {fmt(r.test_f1_macro_mean, r.test_f1_macro_std)}")
        print(f"{'':<31}best: {r.most_common_best_params}")
    print("\nScheme A test accuracy per held-out player:")
    for model in MODELS:
        sub = per_fold[(per_fold.model == model) & (per_fold.scheme == "group")]
        print(f"  {MODEL_LABELS[model]:<14} " + "  ".join(f"{p} {a:.3f}" for p, a in
                                                        zip(sub.test_player, sub.test_accuracy)))
    for scheme in SCHEMES:
        top = imp.sort_values(f"{scheme}_mean", ascending=False).head(10)
        print(f"RF importance top 10 ({scheme}): " +
              ", ".join(f"{a} ({v:.3f})" for a, v in zip(top.feature, top[f"{scheme}_mean"])))
    print(f"\nTotal runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
