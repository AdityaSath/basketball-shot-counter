"""Stage 3: decision-tree exploration (spec section 6).

One DecisionTreeClassifier(random_state=42) on ALL 108 features, NO depth limit and no
feature selection, evaluated on the outer folds of both CV schemes:
  A. "group"      GroupKFold by player   -> does it work on a new player?
  B. "stratified" StratifiedKFold (5)    -> does it work on a player already seen?
Nothing is tuned here, so there is no validation set: every fold has only train and test.

Run from the repository root:  python3 ml/run_decision_tree.py
Writes ml/results/01_decision_tree/.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (CLASS_LABELS, CLASSES, ML_RESULTS, PLAYERS, RANDOM_STATE, SCHEME_LABELS, SCHEMES,
                    load_features, outer_folds, plot_confusion_matrix)

OUT_DIR = ML_RESULTS / "01_decision_tree"
SCHEME_SHORT = {"group": "A (group / new player)", "stratified": "B (stratified / player seen)"}
SCHEME_COLORS = {"group": "#c0392b", "stratified": "#2471a3"}
DEPTHS = list(range(1, 16)) + [None]
TRAIN_FRACTIONS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LEARNING_REPEATS = 10          # random training subsets per fraction and fold
TOP_N = 20


def make_tree(max_depth=None) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=max_depth)


def scores(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(CLASSES),
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p,
            "recall_macro": r, "f1_macro": f}


# ---------------------------------------------------------------------------
# Main evaluation: unlimited tree on the outer folds
# ---------------------------------------------------------------------------

def evaluate(X, y, groups, scheme):
    """Fit the unlimited tree on each outer fold. Returns (rows, pooled preds, gini, perm)."""
    rows, gini, perm = [], [], []
    pooled = pd.Series(index=y.index, dtype=object)
    for f in outer_folds(X, y, groups, scheme):
        Xtr, ytr = X.iloc[f.train_idx], y.iloc[f.train_idx]
        Xte, yte = X.iloc[f.test_idx], y.iloc[f.test_idx]
        model = make_tree().fit(Xtr, ytr)
        pred_te = model.predict(Xte)
        pooled.iloc[f.test_idx] = pred_te
        row = {"scheme": scheme, "fold": str(f.fold), "test_player": f.test_player or "",
               "n_train": len(f.train_idx), "n_test": len(f.test_idx)}
        for split, s in (("train", scores(ytr, model.predict(Xtr))), ("test", scores(yte, pred_te))):
            for k, v in s.items():
                row[f"{split}_{k}"] = v
        row["tree_depth"] = model.get_depth()
        row["n_leaves"] = model.get_n_leaves()
        rows.append(row)
        gini.append(model.feature_importances_)
        pi = permutation_importance(model, Xte, yte, scoring="f1_macro", n_repeats=20,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        perm.append(pi.importances_mean)
    return rows, pooled, np.array(gini), np.array(perm)


def summary_rows(rows):
    """Mean and std rows per scheme (written below the fold rows)."""
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("scheme", "fold", "test_player")]
    out = []
    for scheme in SCHEMES:
        sub = df[df.scheme == scheme][num].astype(float)
        for stat, values in (("mean", sub.mean()), ("std", sub.std(ddof=0))):
            out.append({"scheme": scheme, "fold": stat, "test_player": "", **values.to_dict()})
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def importance_table(names, per_scheme):
    """per_scheme: {scheme: array [folds, features]} -> DataFrame with mean/std/rank per scheme."""
    df = pd.DataFrame({"feature": names})
    for scheme, arr in per_scheme.items():
        df[f"{scheme}_mean"] = arr.mean(axis=0)
        df[f"{scheme}_std"] = arr.std(axis=0)
        df[f"{scheme}_rank"] = df[f"{scheme}_mean"].rank(ascending=False, method="min").astype(int)
    return df.sort_values(f"{SCHEMES[0]}_mean", ascending=False).reset_index(drop=True)


def plot_importance(table, title, xlabel, path, clip_at_zero):
    """Top features per scheme; features whose importance is exactly 0 in every fold are left out
    (the tree never used them, and their order would be arbitrary)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, scheme in zip(axes, SCHEMES):
        mean, std = f"{scheme}_mean", f"{scheme}_std"
        used = table[(table[mean] != 0) | (table[std] != 0)]
        top = used.sort_values(mean, ascending=False).head(TOP_N)[::-1]
        lower = np.minimum(top[std], top[mean]) if clip_at_zero else top[std]
        ax.barh(top.feature, top[mean], xerr=[lower, top[std]], color=SCHEME_COLORS[scheme],
                alpha=0.85, capsize=2, error_kw={"lw": 0.8})
        ax.axvline(0, color="black", lw=0.6)
        n_zero = len(table) - len(used)
        ax.set_title(f"{SCHEME_LABELS[scheme]}\n{len(used)} features non-zero (top {min(TOP_N, len(used))} "
                     f"shown); {n_zero} of {len(table)} are exactly 0", fontsize=11)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def depth_curve(X, y, groups):
    """Mean/std train and test accuracy over outer folds for each max_depth."""
    rows = []
    for scheme in SCHEMES:
        folds = list(outer_folds(X, y, groups, scheme))
        for depth in DEPTHS:
            tr, te = [], []
            for f in folds:
                m = make_tree(depth).fit(X.iloc[f.train_idx], y.iloc[f.train_idx])
                tr.append(m.score(X.iloc[f.train_idx], y.iloc[f.train_idx]))
                te.append(m.score(X.iloc[f.test_idx], y.iloc[f.test_idx]))
            rows.append({"scheme": scheme, "max_depth": "None" if depth is None else depth,
                         "train_mean": np.mean(tr), "train_std": np.std(tr),
                         "test_mean": np.mean(te), "test_std": np.std(te)})
    return pd.DataFrame(rows)


def plot_curves(df, x_ticks, x_labels, xlabel, title, path, note, band_label, mark_best):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, scheme in zip(axes, SCHEMES):
        sub = df[df.scheme == scheme]
        x = np.asarray(x_ticks, dtype=float)
        for split, color, ls in (("train", "#7f8c8d", "--"), ("test", SCHEME_COLORS[scheme], "-")):
            m, s = sub[f"{split}_mean"].to_numpy(), sub[f"{split}_std"].to_numpy()
            ax.plot(x, m, ls, color=color, marker="o", ms=4, lw=1.8, label=f"{split} accuracy (mean)")
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, label=f"{split} ± 1 std {band_label}")
        best = int(np.argmax(sub["test_mean"].to_numpy()))
        if mark_best:
            ax.annotate(f"best test {sub.test_mean.iloc[best]:.2f}", (x[best], sub.test_mean.iloc[best]),
                        xytext=(0, -28), textcoords="offset points", ha="center", fontsize=9,
                        arrowprops={"arrowstyle": "->", "lw": 0.8})
        ax.set_xticks(x, x_labels)
        ax.set_xlabel(xlabel)
        ax.set_title(SCHEME_LABELS[scheme], fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def learning_curve_table(X, y, groups):
    """Train/test accuracy vs. fraction of each outer training set (stratified random subsets).

    Done by hand instead of sklearn.learning_curve so that each fold's fraction refers to
    that fold's own training set (group folds have 61/94/95 training windows) and so that
    small subsets are stratified rather than the first rows (= one recording).
    """
    rows = []
    for scheme in SCHEMES:
        folds = list(outer_folds(X, y, groups, scheme))
        for frac in TRAIN_FRACTIONS:
            tr, te, sizes = [], [], []
            for f in folds:
                ytr_all = y.iloc[f.train_idx]
                repeats = 1 if frac == 1.0 else LEARNING_REPEATS
                for r in range(repeats):
                    if frac == 1.0:
                        idx = f.train_idx
                    else:
                        idx, _ = train_test_split(f.train_idx, train_size=frac, stratify=ytr_all,
                                                  random_state=RANDOM_STATE + r)
                    m = make_tree().fit(X.iloc[idx], y.iloc[idx])
                    tr.append(m.score(X.iloc[idx], y.iloc[idx]))
                    te.append(m.score(X.iloc[f.test_idx], y.iloc[f.test_idx]))
                    sizes.append(len(idx))
            rows.append({"scheme": scheme, "train_fraction": frac, "mean_n_train": np.mean(sizes),
                         "train_mean": np.mean(tr), "train_std": np.std(tr),
                         "test_mean": np.mean(te), "test_std": np.std(te)})
    return pd.DataFrame(rows)


def plot_tree_figure(X, y, path):
    model = make_tree().fit(X, y)
    class_names = [CLASS_LABELS[c] for c in model.classes_]
    fig, ax = plt.subplots(figsize=(28, 13))
    plot_tree(model, max_depth=4, feature_names=list(X.columns), class_names=class_names,
              filled=True, impurity=True, proportion=False, rounded=True, fontsize=13, ax=ax)
    shown = ("the whole tree is drawn" if model.get_depth() <= 4
             else "only the top 4 levels are drawn ('(...)' = cut off)")
    ax.set_title(f"Unlimited decision tree fit on ALL 125 windows (for illustration only, not evaluated).\n"
                 f"Full tree: depth {model.get_depth()}, {model.get_n_leaves()} leaves; {shown}. "
                 f"value = [free throw, layup, three-pointer] counts.", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return model


# ---------------------------------------------------------------------------

def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, groups, meta = load_features()
    names = list(X.columns)
    print(f"Loaded {len(X)} windows x {X.shape[1]} features")

    all_rows, pooled, gini, perm = [], {}, {}, {}
    for scheme in SCHEMES:
        rows, pooled[scheme], gini[scheme], perm[scheme] = evaluate(X, y, groups, scheme)
        all_rows += rows
    metrics = pd.DataFrame(all_rows + summary_rows(all_rows))
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.4f")

    # Confusion matrices (pooled over all outer test predictions)
    for scheme in SCHEMES:
        acc = accuracy_score(y, pooled[scheme])
        plot_confusion_matrix(
            y, pooled[scheme],
            f"Unlimited decision tree, all 108 features\n{SCHEME_LABELS[scheme]}\n"
            f"pooled test predictions (n=125), accuracy {acc:.2f}",
            OUT_DIR / f"confusion_matrix_{scheme}.png")

    # Feature importance
    gini_table = importance_table(names, gini)
    gini_table.to_csv(OUT_DIR / "feature_importance_gini.csv", index=False, float_format="%.5f")
    plot_importance(gini_table, f"Gini (impurity) importance of the unlimited tree, top {TOP_N}, "
                    "mean ± std over outer folds (from the training data)",
                    "Mean decrease in impurity (sums to 1 per tree)", OUT_DIR / "feature_importance_gini.png",
                    clip_at_zero=True)
    perm_table = importance_table(names, perm)
    perm_table.to_csv(OUT_DIR / "feature_importance_permutation.csv", index=False, float_format="%.5f")
    plot_importance(perm_table, f"Permutation importance on the TEST folds, top {TOP_N}, mean ± std over "
                    "outer folds (20 shuffles per feature per fold)",
                    "Drop in test macro F1 when the feature is shuffled",
                    OUT_DIR / "feature_importance_permutation.png", clip_at_zero=False)

    # Depth curve (main overfitting picture)
    depth = depth_curve(X, y, groups)
    depth.to_csv(OUT_DIR / "depth_curve.csv", index=False, float_format="%.4f")
    plot_curves(depth, range(len(DEPTHS)), [str(d) for d in depth.max_depth.unique()],
                "max_depth (None = unlimited)",
                "Decision tree: train vs. test accuracy by maximum depth (all 108 features)",
                OUT_DIR / "depth_curve.png",
                "Mean over outer folds (A: 3 folds = 3 players, B: 5 folds). No tuning here: "
                "the test fold is only used to draw this curve.", "over folds", mark_best=True)

    # Learning curve
    learn = learning_curve_table(X, y, groups)
    learn.to_csv(OUT_DIR / "learning_curve.csv", index=False, float_format="%.4f")
    plot_curves(learn, TRAIN_FRACTIONS,
                [f"{int(fr * 100)}%" for fr in TRAIN_FRACTIONS],
                "Share of each outer training set used (stratified random subset)",
                "Unlimited decision tree: accuracy vs. amount of training data",
                OUT_DIR / "learning_curve.png",
                f"Mean over outer folds x {LEARNING_REPEATS} random subsets per fraction (1 at 100%). "
                "Full training sets: A = 61/94/95 windows, B = 100 windows.", "(folds x subsets)",
                mark_best=False)

    full_tree = plot_tree_figure(X, y, OUT_DIR / "tree.png")

    # Classification report
    lines = ["Stage 3: unlimited DecisionTreeClassifier(random_state=42), all 108 features, no feature "
             "selection.", "No hyperparameters are tuned in this stage, so there is no validation set: "
             "each outer fold has only a training and a test part.", ""]
    for scheme in SCHEMES:
        lines += ["=" * 78, f"{SCHEME_LABELS[scheme]}: pooled outer test predictions (n=125)", "=" * 78,
                  classification_report(y, pooled[scheme], labels=list(CLASSES), digits=3, zero_division=0)]
        lines.append("Test accuracy per player (pooled test predictions):")
        for p in PLAYERS:
            mask = groups == p
            lines.append(f"  {p:<8} n={mask.sum():3d}  accuracy {accuracy_score(y[mask], pooled[scheme][mask]):.3f}")
        lines.append("")
    lines.append("Scheme A: each player's row above is that player's own held-out fold (trained on the "
                 "other two players).")
    (OUT_DIR / "classification_report.txt").write_text("\n".join(lines) + "\n")

    # Console summary
    print(f"\nOutputs in {OUT_DIR}")
    m = metrics.set_index(["scheme", "fold"])
    for scheme in SCHEMES:
        mean, std = m.loc[(scheme, "mean")], m.loc[(scheme, "std")]
        print(f"\n{SCHEME_LABELS[scheme]}")
        print(f"  train acc {fmt(mean.train_accuracy, std.train_accuracy)}  "
              f"test acc {fmt(mean.test_accuracy, std.test_accuracy)}  "
              f"test F1 {fmt(mean.test_f1_macro, std.test_f1_macro)}  "
              f"depth {mean.tree_depth:.1f}  leaves {mean.n_leaves:.1f}")
        for r in all_rows:
            if r["scheme"] == scheme:
                label = f"test {r['test_player']}" if r["test_player"] else f"fold {r['fold']}"
                print(f"    {label:<12} train {r['train_accuracy']:.3f}  test {r['test_accuracy']:.3f}  "
                      f"F1 {r['test_f1_macro']:.3f}  depth {r['tree_depth']}  leaves {r['n_leaves']}")
        d = depth[depth.scheme == scheme].reset_index(drop=True)
        b = d.test_mean.idxmax()
        print(f"  depth curve: best mean test acc {d.test_mean[b]:.3f} at max_depth={d.max_depth[b]}; "
              f"unlimited {d.test_mean.iloc[-1]:.3f}")
        top = perm_table.sort_values(f"{scheme}_mean", ascending=False).head(10)
        print("  top 10 permutation: " + ", ".join(f"{a} ({v:.3f})" for a, v in
                                                   zip(top.feature, top[f"{scheme}_mean"])))
        topg = gini_table.sort_values(f"{scheme}_mean", ascending=False).head(10)
        print("  top 10 Gini:        " + ", ".join(f"{a} ({v:.3f})" for a, v in
                                                   zip(topg.feature, topg[f"{scheme}_mean"])))
    print(f"\nTree fit on all data (illustration): depth {full_tree.get_depth()}, "
          f"{full_tree.get_n_leaves()} leaves")


if __name__ == "__main__":
    main()
