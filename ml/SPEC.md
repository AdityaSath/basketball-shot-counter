# Spec: shot-type classification pipeline

Status: **draft for team review**. Edit anything here; implementation follows this file.
Deadline: Canvas Final Project, **Fri Dec 18, 11:59 PM ET** (one zip: notebook +
scripts, dataset, slides, optional extras).

The shot counter (`src/basketball_shots/counting.py`) is **not changed**.

---

## 1. Pipeline overview

```
1. SEGMENT     12 recordings → shot counter → 125 windows (−1.5 s … +1.0 s)
                     label = recording's shot type, group = player
2. FEATURES    ~150 features per window from accel, gyro, arm angle
3. EXPLORE     one decision tree, all features, no depth limit
                     → overfitting gap, feature importance, depth curve
4. TRAIN       DT, KNN, RF with nested GridSearchCV, run twice:
                     A. GroupKFold by player   ("new player")
                     B. StratifiedKFold        ("player already seen")
5. SENSORS     best model on feature subsets: accel / gyro / arm / combinations
6. RESULTS     train/val/test metrics, confusion matrices, best hyperparameters,
               per-player scores, feature ranking, sensor ranking, A vs. B,
               counting results
```

---

## 2. Data

| Player | Free throw | Layup | Three-pointer | Total |
| --- | --- | --- | --- | --- |
| Aditya (6 recordings, 2 phones) | 21 | 21 | 22 | 64 |
| Jayant (3 recordings) | 10 | 10 | 11 | 31 |
| Neal (3 recordings) | 10 | 10 | 10 | 30 |
| **All** | 41 | 41 | 43 | **125** |

Source: `data/smoothed/*.csv` + `data/labels/recording_labels.csv`.
No sample weighting (decided by team).

---

## 3. Stage 1: Segmentation

| Item | Value |
| --- | --- |
| Window anchor | Each shot from `count_recording(path)["shots"]` (accel peak + gyro ≥ 0.4 s + arm ≥ 60°) |
| Window | −1.5 s to +1.0 s around the peak = 250 samples at 100 Hz |
| Overlap | One window per detected peak. Four neighboring window pairs share 0.15–0.50 s of samples because the minimum peak separation is 2 s and windows are 2.5 s long. |
| Edges | Windows that would extend past the recording are edge-padded (repeat end value) and flagged |
| Signals kept | `accel_magnitude`, `gyro_magnitude`, `arm_angle_deg` |
| Not used | Raw x/y/z axes (they encode how each person strapped the phone → player fingerprint) |
| Label | `shot_type` of the recording |
| Group | `participant` (player) |
| Known label noise | The 5 extra detections (Aditya threes, Aditya layups, Jayant threes, 17:01) keep their recording's label. `recording_detected_count` flags the affected recordings because the individual extra detections are unknown. |

**Outputs**

| File | Format | Contents |
| --- | --- | --- |
| `ml/data/windows.csv` | CSV, 1 row per window | `window_id, recording_id, player, shot_type, peak_time_s, start_s, end_s, edge_padded` |
| `ml/data/windows.npz` | NumPy | `signals[125, 3, 250]` (accel, gyro, arm), `window_id` |
| `ml/results/00_data/raw_signals_by_class.png` | PNG | Example window per shot type, all 3 signals (rubric: raw signals per class) |
| `ml/results/00_data/average_window_by_class.png` | PNG | Mean ± std of each signal per class |
| `ml/results/00_data/dataset_summary.csv` | CSV | Table in section 2 |

---

## 4. Stage 2: Feature extraction (~150 features)

Naming: `<signal>_<feature>`, signal ∈ `accel`, `gyro`, `arm`.

| Group | Per signal | ≈ Count |
| --- | --- | --- |
| Statistics | mean, std, min, max, range, median, iqr, rms, energy, skew, kurtosis | 33 |
| Shape | time_to_max, rise_time, fall_time, area, n_local_peaks, mean_abs_slope, max_slope | 21 |
| Phases | mean / max / std in `pre` (−1.5…−0.2 s), `release` (±0.2 s), `post` (+0.2…+1.0 s) | 27 |
| Frequency | dominant_freq, spectral_centroid, spectral_entropy, band energy 0–2 / 2–5 / 5–10 Hz | 18 |
| Shot-specific | accel peak height, prominence, width; gyro active time (>3); arm max; arm time above 60°; arm at release | ~7 |
| Cross-signal | corr(accel, gyro), corr(accel, arm), lag accel→gyro peak, gyro/accel peak ratio | 4 |

**Excluded on purpose:** time in recording, shot index, recording length, player, phone model.

**Outputs**

| File | Format | Contents |
| --- | --- | --- |
| `ml/data/features.csv` | CSV | `window_id, player, shot_type` + all feature columns |
| `ml/data/feature_list.md` | Markdown | Every feature, its signal and a one-line definition |

---

## 5. Cross-validation schemes (used by stages 3–5)

| | A. GroupKFold (by player) | B. StratifiedKFold (random) |
| --- | --- | --- |
| Question | Does it work on a **new player**? | Does it work on a **player already seen**? |
| Outer split (→ **test**) | `GroupKFold(n_splits=3)`, groups = player → test = 1 whole player | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` → test = 20% |
| Inner split (→ **validation**, GridSearchCV) | `GroupKFold(n_splits=2)` on the 2 training players | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Folds | Test Aditya (train 61) · Test Jayant (train 94) · Test Neal (train 95) | 5 × (≈100 train / 25 test) |

- **Train score** = refit model scored on its own outer-training data (shows overfitting).
- **Validation score** = GridSearchCV `best_score_` (used only to pick hyperparameters).
- **Test score** = outer fold, never seen during tuning. **This is the number to report.**
- Aggregation: mean ± std over outer folds; confusion matrix pooled over all outer test predictions.
- Scheme A keeps recordings and overlapping windows together by player. Scheme B randomly splits windows, so windows from the same recording (including overlapping pairs) can enter different folds. Use A as the primary generalization estimate and B as a within-dataset comparison.
- Scaling and any feature selection live **inside** the `Pipeline`, fit on training folds only.
- GridSearchCV `scoring="f1_macro"`, `refit=True`; also record accuracy, macro precision, macro recall.

---

## 6. Stage 3: Decision-tree exploration (professor's request)

`DecisionTreeClassifier(random_state=42)`, all features, **no depth limit**, run under A and B.

| Output | File | Format |
| --- | --- | --- |
| Train / test metrics per fold + mean (A and B) | `ml/results/01_decision_tree/metrics.csv` | CSV |
| Confusion matrices (pooled test; A and B) | `ml/results/01_decision_tree/confusion_matrix_{group,stratified}.png` | PNG |
| Gini importance, top 20 (mean ± std over folds) | `ml/results/01_decision_tree/feature_importance_gini.png` + `.csv` | PNG + CSV |
| Permutation importance on test folds, top 20 | `ml/results/01_decision_tree/feature_importance_permutation.png` + `.csv` | PNG + CSV |
| Depth curve: train vs. test accuracy, depth 1–15 (A and B) | `ml/results/01_decision_tree/depth_curve.png` | PNG |
| Learning curve: score vs. training size (B) | `ml/results/01_decision_tree/learning_curve.png` | PNG |
| Tree drawing (fit on all data, depth shown up to 4) | `ml/results/01_decision_tree/tree.png` | PNG |
| Classification report | `ml/results/01_decision_tree/classification_report.txt` | Text |

---

## 7. Stage 4: Model comparison (nested GridSearchCV, A and B)

### Feature selection (inside every pipeline)

Every model pipeline starts with `SelectKBest(score_func=f_classif, k=...)`, and
`k` ∈ {10, 20, 40, "all"} is tuned by GridSearchCV together with the model's settings.

- `f_classif` scores each feature on its own: how far apart the three shot types'
  averages are, divided by how much the values vary within each shot type
  (ANOVA F-score). High score = separates shot types well.
- The top `k` features are kept; the rest are dropped before the model sees them.
- Scoring and selection are refit **inside each training fold, on that fold's training
  data only**, so test windows never influence which features are picked.
- Limitation (to state in the notebook): features are scored one at a time, so
  redundant features can both be kept, and features useful only in combination can
  be dropped.
- Stage 3 (decision-tree exploration) does **not** use selection: it uses all features
  on purpose, to show overfitting and the importance ranking.

| Model | Pipeline | Grid |
| --- | --- | --- |
| Decision tree | `SelectKBest` → `DecisionTreeClassifier(random_state=42)` | `select__k`: 10, 20, 40, all · `max_depth`: 1–10, None · `min_samples_leaf`: 1, 2, 4, 8 · `criterion`: gini, entropy |
| KNN | `SelectKBest` → `StandardScaler` → `KNeighborsClassifier` | `select__k`: 10, 20, 40, all · `n_neighbors`: 1, 3, 5, 7, 9, 11, 15 · `weights`: uniform, distance · `p`: 1, 2 |
| Random forest | `SelectKBest` → `RandomForestClassifier(random_state=42)` | `select__k`: 10, 20, 40, all · `n_estimators`: 50, 100, 200, 500 · `max_depth`: None, 3, 5, 10 · `min_samples_leaf`: 1, 2, 4 |

| Output | File | Format |
| --- | --- | --- |
| Summary: model × scheme → train / val / test accuracy, precision, recall, F1 (mean ± std) | `ml/results/02_models/summary.csv` + `summary.md` | CSV + Markdown table |
| Per outer fold: model, scheme, fold, test player (A), best params, all scores | `ml/results/02_models/per_fold.csv` | CSV |
| Full GridSearch results | `ml/results/02_models/gridsearch_{model}_{scheme}.csv` | CSV |
| Confusion matrices (pooled test) | `ml/results/02_models/confusion_{model}_{scheme}.png` | PNG (6 files) |
| Per-player test accuracy (A) | `ml/results/02_models/per_player_accuracy.png` | PNG bar chart |
| Validation curves: train vs. CV score vs. k / max_depth / n_estimators (A and B) | `ml/results/02_models/validation_curve_{knn_k,dt_depth,rf_trees}.png` | PNG |
| A vs. B gap chart (test F1 per model, both schemes) | `ml/results/02_models/group_vs_stratified.png` | PNG |
| Random forest feature importance (top 20) | `ml/results/02_models/rf_feature_importance.png` + `.csv` | PNG + CSV |
| Feature-selection frequency: how often each feature was kept by `SelectKBest` across outer folds, per model and scheme (top 20) | `ml/results/02_models/feature_selection_frequency.png` + `.csv` | PNG + CSV |
| Chosen `k` per model, scheme and fold | included in `per_fold.csv` | CSV |

---

## 8. Stage 5: Which sensors work best (rubric item)

Random forest (approved on December 17), nested CV under A and B, on feature subsets:

`accel only` · `gyro only` · `arm only` · `accel + gyro` · `accel + arm` · `gyro + arm` · `all`
(cross-signal features only in subsets containing both signals; `SelectKBest` stays in
the pipeline, with `k` capped at the subset size)

| Output | File | Format |
| --- | --- | --- |
| Test accuracy / F1 per subset (A and B) | `ml/results/03_sensors/sensor_comparison.csv` | CSV |
| Bar chart | `ml/results/03_sensors/sensor_comparison.png` | PNG |
| Scores and selected parameters per outer fold | `ml/results/03_sensors/per_fold.csv` | CSV |
| Outer-test predictions by subset | `ml/results/03_sensors/test_predictions.csv` | CSV |

Every subset classifies the same 125 windows detected using the final three-signal
counter. The comparison measures the classification contribution of each signal.
The complete RF grid is retained. `all` represents the capped feature count when
a numerical `k` equals or exceeds the number of available features.

---

## 9. Counting results (rubric item)

Copied into the notebook from the existing counter: per-recording counts vs. true 10,
total error 5, plots in `plots/<shot_type>/`. Output:
`ml/results/04_counting/counting_results.csv` (CSV).

---

## 10. Notebook (main deliverable)

`ml/shot_classification.ipynb`, executed top to bottom with outputs saved:

1. Problem and pipeline
2. Data: participants, instances per participant, window size/overlap, raw-signal plots per class
3. Shot counting: method and results table
4. Features: groups and list
5. Decision-tree exploration: overfitting gap, feature importance, depth curve
6. Model comparison: A vs. B, train/val/test, confusion matrices, best hyperparameters
7. Sensor comparison
8. Findings, limitations (3 players, same day, labels from recordings, counter tuned on same data), conclusions

The notebook imports the `ml/` modules; heavy work stays in `.py` files.

---

## 11. Files

**Added**

| File | Purpose |
| --- | --- |
| `ml/SPEC.md` | This spec |
| `ml/README.md` | How to run, what each output means |
| `ml/common.py` | Paths, data loading, CV scheme builders, plotting helpers |
| `ml/segment_windows.py` | Stage 1 |
| `ml/features.py` | Stage 2 |
| `ml/run_decision_tree.py` | Stage 3 |
| `ml/run_models.py` | Stage 4 |
| `ml/run_sensors.py` | Stage 5 |
| `ml/export_counting.py` | Stage 5 counting export |
| `ml/predict_recording.py` | Stage 5 raw-recording demonstration using a held-out-player model |
| `ml/run_all.py` | Runs stages 1–5 + counting export in order |
| `ml/shot_classification.ipynb` | Main deliverable |
| `ml/tests/test_segment_windows.py`, `ml/tests/test_features.py`, `ml/tests/test_cv.py` | Window bounds/labels, feature names/finite values, no player in both train and test for A |
| `scripts/make_submission.py` | Builds the Canvas zip |
| `TEAM.md` | Team members (names to fill in) |

**Changed**

| File | Change |
| --- | --- |
| `requirements.txt` | Add `scikit-learn==1.5.1`, `jupyter` |
| `README.md` | Link to `ml/` and the notebook |
| `docs/development-process.md` | New section: classification |

---

## 12. Submission zip

Validate with `python scripts/make_submission.py --check`. Once the team finalizes and
exports the existing Google Slides deck, run
`python scripts/make_submission.py --slides /path/to/slides.pdf` →
`submission/cs328_final_project.zip`:

```
README.md (instructions for the extracted submission)
notebook/shot_classification.ipynb
code/    src/, scripts/, ml/*.py, tests/, requirements.txt
data/    raw/ (43 MB), smoothed/, labels/, ml/ windows + features
results/ ml/, plots/, plots_experiments/, counter/
slides/  (file passed with --slides)
docs/    README.md, docs/, ml/{README,SPEC,PROCESS}.md, TEAM.md
```

---

## 13. Expected results

- Stage 3: unlimited tree ≈ 100% train; test noticeably lower, lowest under A.
- Stage 4: B (stratified) scores high (≈ 90%+); A (by player) lower, Aditya's fold lowest.
  The A–B gap = how much the model relies on recognizing a player it has seen.
- Likely top features: accel peak height, pre-shot gyro activity (layup run-up), arm max.

## 14. Runtime

All stages ≈ 5–15 minutes on a laptop (125 windows; the RF grid × 4 values of `k`
dominates). Use `n_jobs=-1`.

---

## 15. Workflow: stage by stage, team approves each stage

Each stage is implemented by a separate agent that gets only the context and spec
sections it needs. After each stage: outputs are checked (tests run, plots looked at),
a summary goes to the team, and **the next stage starts only after team approval**.

| Stage | Builds | Spec sections | Gate: team reviews |
| --- | --- | --- | --- |
| 1. Setup + segmentation | `requirements.txt`, `ml/common.py`, `ml/segment_windows.py`, tests, `00_data` outputs | 2, 3, 11 | Window table, class/player counts, raw-signal plots |
| 2. Features | `ml/features.py`, tests, `features.csv`, `feature_list.md` | 4 | Feature list, sanity checks (no NaN, value ranges) |
| 3. Decision-tree exploration | `ml/run_decision_tree.py`, `01_decision_tree` outputs, CV builders + tests | 5, 6 | Overfitting gap, importance rankings, depth curve |
| 4. Model comparison | `ml/run_models.py`, `02_models` outputs | 5, 7 | Summary table, A vs. B, confusion matrices, chosen k |
| 5. Sensors + counting | `ml/run_sensors.py`, `03_sensors`, `04_counting` outputs, `ml/run_all.py` | 8, 9 | Sensor ranking |
| 6. Notebook + submission | `ml/shot_classification.ipynb`, `ml/README.md`, `TEAM.md`, `scripts/make_submission.py`, README/docs updates | 10, 11, 12 | Executed notebook, zip contents |

## 16. Documentation

`ml/PROCESS.md` is the running record of the ML work, written for the submission and
slides. After each stage it gets a section with:

- **Goal** of the stage
- **What was built** (files) and **how to run it**
- **Decisions and why** (e.g. window length, excluded features, CV schemes)
- **Results** (key numbers and the plots to look at)
- **Problems found** and how they were handled
- **Team decision** at the approval gate (approved / changes requested)

At Stage 6 it is linked from the notebook and summarized in
`docs/development-process.md`.
