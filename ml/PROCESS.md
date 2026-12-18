# ML process log: shot-type classification

This is the running record of the machine-learning part of the project (classifying
each detected shot as a layup, free throw or three-pointer). It is written for the
final submission and slides: after each stage we add what was built, the decisions we
made and why, the results, and the problems we ran into. The plan itself is in
[`ml/SPEC.md`](SPEC.md). The shot counter (`src/basketball_shots/counting.py`) is not
changed by any of this work.

---

## Stage 1: Setup and segmentation

### Goal

Turn the 12 recordings into a table of labeled examples: one fixed-length window of
sensor data per detected shot, with the shot type as the label and the player as the
group (for "new player" cross-validation later).

### What was built / how to run

| File | Purpose |
| --- | --- |
| `requirements.txt` | Added `scikit-learn==1.5.1` and `jupyter` |
| `ml/common.py` | Paths, constants (sample rate, window length, signals, classes, players), `load_windows()` |
| `ml/segment_windows.py` | Cuts the windows and writes the data files and plots below |
| `ml/tests/test_segment_windows.py` | 11 tests: window bounds, edge padding, label mapping, no raw axes, real-data totals |

Run from the repository root:

```sh
python3 ml/segment_windows.py                 # writes ml/data/ and ml/results/00_data/
python3 -m unittest discover -s ml/tests      # 11 tests
```

(`data/smoothed/` must exist; if not, run `python3 scripts/process_data.py` first.)

Outputs:

| File | Contents |
| --- | --- |
| `ml/data/windows.csv` | One row per window: `window_id, recording_id, player, shot_type, peak_time_s, start_s, end_s, edge_padded, recording_detected_count, peak_height` |
| `ml/data/windows.npz` | `signals` array `[125, 3, 250]` (accel, gyro, arm angle) and matching `window_id` |
| `ml/results/00_data/dataset_summary.csv` | Window counts per player and shot type |
| `ml/results/00_data/raw_signals_by_class.png` | One example shot per class, all three signals |
| `ml/results/00_data/average_window_by_class.png` | Mean ± 1 std of each signal per class |

`start_s` / `end_s` are the times of the first and last sample of the window
(peak − 1.5 s and peak + 0.99 s). `peak_height` is the counter's accel peak height; it
is kept only to pick the example plot deterministically and to check that the peak sits
at sample 150. Window ids are `<recording_id>__<shot number>`, numbered in time order.

### Decisions and why

- **Anchor = the counter's final shots.** Each window is centered on a shot the
  counter confirmed (accel peak + at least 0.4 s of gyro rotation + arm raised at least
  60°). This means the classifier sees exactly what the counter would hand it in a real
  app, and we do not need hand-marked shot times.
- **Window −1.5 s to +1.0 s (250 samples at 100 Hz, peak at sample 150).** The
  wind-up (bringing the ball up, knee bend, jump) happens before the release peak and
  differs most between shot types, so more time is kept before the peak than after.
  One second after the peak covers the follow-through and the arm coming down. Shots are
  at least about 2 s apart, so a 2.5 s window holds one shot.
- **One window per shot.** Four neighboring window pairs share 0.15–0.50 s of
  samples because the 2 s minimum peak separation is shorter than the 2.5 s
  window. Verified at Stage 5 from `windows.csv`. Grouped CV keeps these pairs
  together, while stratified CV may split their shared samples between folds.
- **Signals: accel magnitude, gyro magnitude, arm angle.** Magnitudes and the arm
  angle do not depend on how the phone was rotated in the armband. **Raw x/y/z axes are
  not used**: they mostly encode how each person strapped the phone, so a model could
  learn to recognise the player instead of the shot.
- **Label = the recording's shot type, group = the participant**, both read from
  `data/labels/recording_labels.csv` (never from filenames).
- **Edges:** if a window would run past the start or end of a recording, the missing
  samples repeat the first/last value and the window is flagged `edge_padded`. On the
  current data this never happens (0 windows).
- **The 5 extra detections.** Every recording has 10 real shots, but the counter finds
  125 instead of 120. The extras are in four recordings (see table below). We do not
  know *which* windows in those recordings are the extras, so we do not guess: every
  window keeps its recording's label, and the column `recording_detected_count` (true
  count is 10) lets later stages flag or test the effect of windows from these
  recordings. This replaces the `extra_candidate` flag in the spec, because any
  per-window value would have been a guess.

### Results

Window counts (`ml/results/00_data/dataset_summary.csv`), matching spec section 2:

| Player | Layup | Free throw | Three-pointer | Total |
| --- | --- | --- | --- | --- |
| Aditya | 21 | 21 | 22 | 64 |
| Jayant | 10 | 10 | 11 | 31 |
| Neal | 10 | 10 | 10 | 30 |
| **All** | **41** | **41** | **43** | **125** |

Recordings with extra detections (true count 10 each):

| Recording | Player / type | Detected |
| --- | --- | --- |
| `2026-12-11_22-01-36` (17:01 local) | Aditya, free throw | 11 |
| `Aditya_Layups_10-2026-12-11_21-40-21` | Aditya, layup | 11 |
| `aditys_3_10_-2026-12-11_21-43-38` | Aditya, three-pointer | 12 |
| `jayant_3-2026-12-11_21-48-57` | Jayant, three-pointer | 11 |

Edge-padded windows: 0. All 125 × 3 × 250 values are finite.

Plots to look at:

- `ml/results/00_data/raw_signals_by_class.png`: one shot per class (the shot with the
  median accel peak height in its class): layup = `neal_layup-…__06`, free throw =
  `neal_free-…__09`, three-pointer = `2026-12-11_22-03-18__06` (Aditya).
- `ml/results/00_data/average_window_by_class.png`: what the classes look like on
  average:
  - **Accel peak height separates the classes**: three-pointers highest (mean ≈ 35
    m/s²), free throws in the middle (≈ 29), layups lowest (≈ 19).
  - **Three-pointers have a clear second accel/gyro bump about 0.25–0.3 s before the
    release** (the jump/leg drive), plus more activity after the peak; free throws
    show a smaller version, layups almost none.
  - **Arm angle comes down sooner after layups**: at +0.5 s the mean is about 26°
    for layups vs. about 50° (free throws) and 55° (threes), which keep the arm up
    longer in the follow-through.
  - The ± 1 std bands overlap a lot, so single values will not be enough; combining
    several features (stage 2) is needed.

Units: accel in m/s² and gyro in rad/s are the phone app's units (not re-checked
here); arm angle is degrees above the recording's usual arm position.

### Problems found

- The 5 extra detections (above) are label noise of unknown position; handled with
  `recording_detected_count` instead of a guessed flag.
- Aditya has twice as many windows as each other player (two phones / six
  recordings), so he is over-represented. The team decided on no sample weighting;
  per-player scores in later stages will show if this matters.
- The column list in `windows.csv` has two additions to the spec
  (`recording_detected_count`, `peak_height`); `extra_candidate` was not added.

### Team decision

**Approved** by the team on 2026-12-17. Extra columns `peak_height` and `recording_detected_count` kept; units (m/s², rad/s) assumed from Sensor Logger, not yet confirmed.

---

## Stage 2: Feature extraction

### Goal

Turn each 250-sample shot window (accel magnitude, gyro magnitude, arm angle) into one
row of numbers ("features") that a classifier can use, with names and definitions the
team can read and check.

### What was built / how to run

| File | Purpose |
| --- | --- |
| `ml/features.py` | Computes the features for every window and writes the files below |
| `ml/common.py` | Added `FEATURES_CSV`, `METADATA_COLUMNS` and `load_features()` |
| `ml/tests/test_features.py` | 21 tests: synthetic windows with known answers, naming rules, no metadata/identity columns, real-data checks |

Run from the repository root (after Stage 1):

```sh
python3 ml/features.py                        # writes features.csv, feature_list.md, feature_sanity.csv
python3 -m unittest discover -s ml/tests      # 32 tests (11 Stage 1 + 21 Stage 2)
```

Outputs:

| File | Contents |
| --- | --- |
| `ml/data/features.csv` | 125 rows (same order as `windows.csv`): `window_id, recording_id, player, shot_type`, then the 109 feature columns |
| `ml/data/feature_list.md` | Every feature: name, signal, group, one-line definition, units |
| `ml/results/00_data/feature_sanity.csv` | Per feature: min, max, mean, std, number of distinct values, mean per shot type, `constant` flag, `class_separation` (see Results) |

Later stages should load the data with `load_features()`, which returns
`(X, y, groups, meta)`: `X` has the feature columns only, `y` is the shot type,
`groups` is the player. The four metadata columns are never in `X`, so a model cannot
accidentally train on the player or recording name.

### Decisions and why

Names are `<signal>_<feature>` with signal `accel`, `gyro` or `arm`; the four
cross-signal features start with `corr_`, `lag_` or `ratio_`.

- **Feature groups** (each computed for all three signals unless noted):
  - *Statistics* (mean, std, min, max, range, median, IQR, RMS, energy, skew,
    kurtosis): how big and how spread out the signal is. Stage 1 already showed shot
    types differ in overall intensity (threes hardest, layups softest).
  - *Shape* (time of the max relative to the peak, rise and fall time to/from 50% of
    the max, area, number of local peaks, mean and max slope): how sudden or drawn-out
    the motion is, and whether there are several bursts (e.g. jump + release).
  - *Phases* (mean, max, std in three time slices): the same motion means different
    things before, during and after the release. Slices: **pre** = −1.5 … −0.2 s
    (wind-up, run-up, jump), **release** = ±0.2 s (the throw itself), **post** =
    +0.2 … +1.0 s (follow-through, arm coming down). The ±0.2 s release slice is wide
    enough to hold the whole accel peak (measured peak width at half height is
    0.14–0.25 s) and keeps the leg drive about 0.25–0.3 s before release (seen in Stage
    1) inside "pre".
  - *Frequency* (dominant frequency, spectral centroid, spectral entropy, share of
    power in 0–2 / 2–5 / 5–10 Hz): smooth slow motions vs. quick ones. The mean is
    removed first and the 0 Hz bin is ignored, so these describe the shape of the
    motion, not its average level. **Band energies are fractions of the total power**
    (they add up to at most 1), so a player who simply moves harder does not get larger
    values in every band; the absolute size is already in the statistics group.
  - *Shot-specific*: accel peak height, prominence and width at the detected peak;
    time the gyro is above 3 rad/s within ±1 s of the peak; time the arm is above 60°;
    arm angle at release. These are the quantities the shot counter and Stage 1 plots
    pointed to. ("Arm max" from the spec is the same number as `arm_max` in statistics,
    so it is not repeated.)
  - *Cross-signal*: correlation of accel with gyro and with arm angle, the time gap
    between the gyro and accel maxima around release, and gyro max / accel peak height.
    These describe coordination between the arm's rotation, its push and its height.
- **Thresholds**: local peaks need a prominence of at least 10% of that window's range
  (so tiny wiggles are ignored whatever the signal's units); gyro "active" = above 3
  rad/s; arm "raised" = above 60° (same idea as the counter's arm check).
- **Excluded on purpose (never features)**: time in the recording, `peak_time_s`,
  `start_s`, `end_s`, shot number, recording length, `recording_detected_count`,
  player, phone, `recording_id`. These describe *who* recorded or *where in the
  session* a shot happened, not *what kind* of shot it was. A model given them could
  score well by recognising a recording or player (every recording has one shot type)
  and then fail on new data. The `peak_height` column of `windows.csv` is also not used;
  `accel_peak_height` is recomputed from the signal and checked against it.
- **Every value is finite**, with fixed rules for edge cases (none of them happen on
  the real data except where noted):
  - constant signal → std 0, skew 0, kurtosis 0, correlation 0, no local peaks;
  - no spectral power (constant window) → dominant frequency, centroid, entropy and band
    fractions all 0;
  - no sample below 50% of the max before (after) the max → rise (fall) time is
    measured from the window start (to the window end);
  - window max ≤ 0 → rise and fall time 0 (cannot happen for accel/gyro magnitudes);
  - sample 150 is not a local peak → peak prominence and width 0;
  - accel peak height 0 → gyro/accel ratio 0.
  `features.py` stops with an error if any NaN or infinity still appears.

### Results

**109 features** (spec estimated "~150" in its heading, but its own group table adds up
to about 110; we built exactly the listed features and did not invent extras).

| Group | accel | gyro | arm | cross | Total |
| --- | --- | --- | --- | --- | --- |
| Statistics | 11 | 11 | 11 | | 33 |
| Shape | 7 | 7 | 7 | | 21 |
| Phases | 9 | 9 | 9 | | 27 |
| Frequency | 6 | 6 | 6 | | 18 |
| Shot-specific | 3 | 1 | 2 | | 6 |
| Cross-signal | | | | 4 | 4 |
| **Total** | **36** | **34** | **35** | **4** | **109** |

All 125 × 109 values are finite. `accel_peak_height` matches `windows.csv` within its
4-decimal rounding (max difference 4.9e-5).

**Constant / nearly constant features** (kept in `features.csv`, listed here):

- `accel_time_to_max` is **always 0**: the detected peak is always the largest accel
  value in its window, so it carries no information.
- For the same reason `accel_max`, `accel_release_max` and `accel_peak_height` are
  **identical columns**, and several others are almost copies (correlation > 0.99):
  mean ≈ area for every signal, rms ≈ energy, max ≈ range, accel peak height ≈
  prominence, band 0–2 ≈ band 2–5 (they share almost all of the power, so one is
  nearly 1 minus the other).
- Dominant frequency takes only a few values (accel 4, gyro 5, arm 2 distinct
  values; 0.4–2.0 Hz): a 2.5 s window gives a frequency resolution of only 0.4 Hz.
  `arm_n_local_peaks` takes 4 values (1–4).

**Preview of which features differ most between shot types** (from
`feature_sanity.csv`). `class_separation` = spread (std) of the three class means
divided by the feature's overall std; larger = class averages further apart compared
with the normal variation. This looks at one feature at a time and ignores players, so
it is **only a preview, not a feature-selection result**.

| Feature | Separation | Layup | Free throw | Three-pointer |
| --- | --- | --- | --- | --- |
| `accel_rms` (m/s²) | 0.90 | 5.80 | 7.95 | 10.77 |
| `accel_energy` (m/s²)² | 0.90 | 34.7 | 63.9 | 116.9 |
| `accel_release_mean` (m/s²) | 0.89 | 9.38 | 14.00 | 18.74 |
| `accel_std` (m/s²) | 0.89 | 3.94 | 5.87 | 7.52 |
| `accel_mean_abs_slope` (m/s² per s) | 0.84 | 27.2 | 36.6 | 49.1 |
| `accel_area` (m/s²·s) | 0.84 | 10.55 | 13.28 | 19.14 |
| `accel_range` (m/s²) | 0.81 | 18.6 | 28.2 | 34.8 |
| `accel_peak_height` (= `accel_max`, `accel_release_max`) | 0.80 | 19.0 | 28.7 | 35.6 |
| `gyro_std` (rad/s) | 0.73 | 1.77 | 2.03 | 2.36 |
| `gyro_release_std` (rad/s) | 0.72 | 1.26 | 2.30 | 2.96 |

Best of the other kinds: `gyro_release_max` 0.64 (5.9 / 8.3 / 10.0 rad/s),
`corr_accel_gyro` 0.43 (0.57 / 0.60 / 0.67), `arm_max_slope` 0.40, `arm_fall_time` 0.38
(0.36 / 0.45 / 0.49 s, the arm comes down sooner after layups), `arm_post_mean` 0.33
(33° / 46° / 54°).

What this suggests: the clearest single difference is **how hard the shot is**
(accel and gyro intensity: layup < free throw < three-pointer), matching Stage 1. Many
of the top features measure the same thing, so later stages should expect redundancy.
Pre-shot gyro activity, which we expected to mark the layup run-up, separates the
classes only weakly (`gyro_pre_mean` 0.20; `gyro_active_time_s` 0.06).

### Problems found

- Spec heading says "~150 features"; the listed features give 109 (see above). Not
  padded with extra features; team can decide whether more are wanted.
- `accel_time_to_max` is constant and three accel columns are exact duplicates, a
  direct consequence of anchoring windows on the accel peak. Kept as the spec lists
  them; tree models will ignore the constant column, and `SelectKBest` (Stage 4) may
  pick duplicates together (the spec already notes this limitation).
- The task asked to check `accel_peak_height` against `windows.csv` `peak_height`
  within 1e-6, but `windows.csv` rounds to 4 decimals, so the check uses 5e-5 (half the
  last digit). Against the unrounded signal at sample 150 it is exact.
- `max_slope` is the largest *absolute* slope (steepest rise or fall), to match
  `mean_abs_slope`; the spec did not say which.
- Phase "pre" ends at index 130 (−0.21 s), "release" covers indices 130–169
  (−0.20 … +0.19 s), "post" 170–249 (+0.20 … +0.99 s); window edges are half-open.

### Team decision

**Approved** by the team on 2026-12-17 with one change: `accel_time_to_max` (always 0) is dropped from `features.csv`, leaving **108 features**. Near-duplicate features are kept; Stage 4 feature selection handles them.

---

## Stage 3: Decision-tree exploration

### Goal

The professor asked us to explore **feature importance and overfitting** with a
decision tree trained on many features. We train one decision tree on all 108 features
with no depth limit, and check three things: how far training accuracy is above test
accuracy, which features the tree relies on, and whether the answers change when the
test player was or was not seen in training. This stage also builds the two
cross-validation schemes that Stages 4–5 reuse.

### What was built / how to run

| File | Purpose |
| --- | --- |
| `ml/common.py` | Added the CV schemes (`SCHEMES`, `make_outer_cv`, `make_inner_cv`, `outer_folds`, `inner_splits`, `Fold`) and `plot_confusion_matrix()` (shared with Stage 4) |
| `ml/run_decision_tree.py` | Runs the tree under both schemes and writes everything below |
| `ml/tests/test_cv.py` | 8 tests: no player in both train and test (A), each player tested once (A), inner folds never contain the outer test player (A), class proportions within ±1 window and same folds with the same seed (B), every window tested exactly once per scheme |

Run from the repository root (after Stages 1–2):

```sh
python3 ml/run_decision_tree.py               # writes ml/results/01_decision_tree/ (about 15 s)
python3 -m unittest discover -s ml/tests      # 40 tests (11 + 21 + 8)
```

Outputs in `ml/results/01_decision_tree/`:

| File | Contents |
| --- | --- |
| `metrics.csv` | One row per outer fold (scheme, fold, test player for A) plus `mean` and `std` rows per scheme: train and test accuracy, macro precision / recall / F1, tree depth, number of leaves |
| `confusion_matrix_group.png`, `confusion_matrix_stratified.png` | All 125 outer test predictions pooled; count and row % per cell |
| `feature_importance_gini.png` + `.csv` | Gini (impurity) importance, mean ± std over outer folds; plot = top 20 per scheme (two panels), CSV = all 108 features with mean, std and rank per scheme |
| `feature_importance_permutation.png` + `.csv` | Permutation importance on each outer **test** fold (`f1_macro`, 20 shuffles, seed 42), same layout |
| `depth_curve.png` + `.csv` | Mean train vs. test accuracy (± 1 std over folds) for `max_depth` 1–15 and unlimited, both schemes |
| `learning_curve.png` + `.csv` | Train vs. test accuracy when only 20%…100% of each outer training set is used, both schemes |
| `tree.png` | The tree fit on all 125 windows (illustration only) |
| `classification_report.txt` | sklearn classification report on the pooled test predictions per scheme, and test accuracy per player |

### Decisions and why

- **Two cross-validation schemes, because they answer two different questions.**
  - **A. "New player"** (`GroupKFold(3)` grouped by player): each test fold is one whole
    player the model has never seen (test Aditya: train on 61 windows; test Jayant: 94;
    test Neal: 95). This is the honest number for "would it work for someone new?".
  - **B. "Player already seen"** (`StratifiedKFold(5, shuffle=True, random_state=42)`):
    random 20% test folds with the same class mix, so every player appears in both
    training and test. This is what you get if the app were calibrated on the user's own
    shots.
  - If B is clearly better than A, the model is partly learning *how a particular
    person shoots* rather than *what each shot type looks like in general*.
  - The inner splits for Stage 4 tuning are built now too: A uses `GroupKFold(2)` on the
    two training players (so the validation set is also a player the model did not
    train on), B uses the same stratified settings as its outer split.
- **No validation set in this stage.** Nothing is tuned here: the tree has fixed
  settings, so each outer fold only has a training part and a test part. (The depth curve
  shows test accuracy at every depth to *describe* overfitting; it is not used to pick a
  depth. Choosing a depth is Stage 4's job, with an inner validation split.)
- **No depth limit and all 108 features, on purpose.** An unlimited tree keeps splitting
  until every training window is classified correctly, which is the easiest way to show
  overfitting. No feature selection, so the importance ranking covers every feature.
- **Two kinds of feature importance.**
  - *Gini importance* = how much each feature's splits purify the training data. It is
    free and always available, but it is measured on the training data only, so it also
    rewards splits that just memorise a few training windows.
  - *Permutation importance* = how much test macro F1 drops when one feature's values are
    shuffled on the test fold. It measures what actually helps on **unseen** data, so we
    treat it as the main ranking.
  - Both share a weakness with near-duplicate features: the tree picks one of two copies
    almost arbitrarily, and the importance goes to whichever was picked (or is split
    between them in different folds). Here `accel_rms` and `accel_energy` (energy = rms²,
    so any split on one equals a split on the other), `accel_area` ≈ `accel_mean`
    (correlation 0.99999), and `accel_max` = `accel_release_max` = `accel_peak_height`.
    So read the ranking as "accel intensity around the release" rather than as one
    exact feature.
- **Learning curve done by hand, not with `sklearn.learning_curve`.** sklearn takes the
  *first* rows of each training set (which would be one recording = one shot type) and
  sizes them from the first fold only. Instead we draw a stratified random subset of
  each fold's own training set (10 random subsets per size, 1 at 100%), for both schemes.

### Results

**Train vs. test per fold** (`metrics.csv`; macro F1 = average F1 over the three shot
types):

| Scheme | Fold (test) | Train acc | Test acc | Test macro F1 | Depth | Leaves |
| --- | --- | --- | --- | --- | --- | --- |
| A | Aditya (64) | 1.000 | 0.719 | 0.693 | 3 | 5 |
| A | Jayant (31) | 1.000 | 0.903 | 0.898 | 4 | 6 |
| A | Neal (30) | 1.000 | 0.800 | 0.792 | 3 | 5 |
| **A** | **mean ± std** | **1.000 ± 0.000** | **0.807 ± 0.075** | **0.794 ± 0.084** | 3.3 | 5.3 |
| B | 1 | 1.000 | 0.960 | 0.960 | 4 | 7 |
| B | 2 | 1.000 | 0.920 | 0.921 | 4 | 7 |
| B | 3 | 1.000 | 0.840 | 0.819 | 3 | 5 |
| B | 4 | 1.000 | 0.880 | 0.882 | 4 | 6 |
| B | 5 | 1.000 | 0.880 | 0.882 | 4 | 6 |
| **B** | **mean ± std** | **1.000 ± 0.000** | **0.896 ± 0.041** | **0.893 ± 0.047** | 3.8 | 6.2 |

Pooled over all 125 test predictions: A 0.784 accuracy (lower than the 0.807 fold
mean because Aditya's weaker fold has twice as many windows), B 0.896.

**Overfitting gap.** Training accuracy is 100% in every fold, test accuracy is 81% (A)
and 90% (B): a gap of about **19 points for a new player** and **10 points for a seen
player**. But the unlimited trees are **tiny**: only 3–4 levels and 5–7 leaves, because
one accel-intensity split already separates most windows. The overfitting is therefore
not a huge memorising tree; it is a few extra leaves that catch 1–3 odd training windows
each (see `tree.png`: leaves with 1 or 2 samples).

**Depth curve** (`depth_curve.png`):
- Depth 1 (one split) gets about 61–66%: one threshold can separate only two of the
  three classes.
- **A peaks at depth 3** (0.807) and stays flat after that: the trees never grow
  deeper than 4, so every limit ≥ 4 gives the same tree.
- **B peaks at depth 2** (0.920 test, 0.970 train) and drops slightly to 0.896 from
  depth 4 on: the extra leaves memorise a few training windows and cost about 2 points.
- Train accuracy reaches 100% at depth 4 for both. So a depth limit of 2–3 would close
  part of the gap, but most of A's gap is **not** fixed by limiting depth; it comes from
  the new player being different.

**Learning curve** (`learning_curve.png`): train accuracy is always 100%. Under B, test
accuracy rises slowly from 0.82 (20 training windows) to 0.90 (100). Under A, it stays
around 0.69–0.75 until the full training set (0.81) and has a wide spread across folds,
so more data from the *same two* players helps a new player only a little.

**Top features** (permutation importance on test folds, `feature_importance_permutation.csv`):

| Rank | A (new player) | drop in F1 | B (seen player) | drop in F1 |
| --- | --- | --- | --- | --- |
| 1 | `accel_release_mean` | 0.144 | `accel_release_mean` | 0.320 |
| 2 | `accel_rms` | 0.138 | `accel_energy` | 0.182 |
| 3 | `accel_energy` | 0.094 | `accel_rms` | 0.117 |
| 4 | `accel_area` | 0.093 | `arm_release_std` | 0.024 |
| 5 | `accel_range` | 0.037 | `arm_skew` | 0.024 |
| 6 | `accel_std` | 0.027 | `accel_post_mean` | 0.024 |
| 7 | (all other features: 0) | | `arm_rise_time` | 0.022 |
| 8 | | | `gyro_max` | 0.020 |
| 9 | | | `accel_post_max` | 0.006 |
| 10 | | | `gyro_time_to_max` | 0.005 |

- **Only 6 (A) and 13 (B) of the 108 features have any permutation importance**; the
  other 95–102 are never used by any fold's tree or never change a test prediction. Gini
  importance agrees: 11 (A) and 14 (B) features non-zero.
- **Both schemes and both importance types agree on the top**: the accel intensity
  around the release (`accel_release_mean`, `accel_rms` / `accel_energy`, `accel_area`)
  carries almost everything. This matches the Stage 1 plots and the Stage 2 preview
  (threes hardest, layups softest). The top-3 split between `rms` and `energy` differs
  between A and B only because they are the same information (see Decisions).
- Under B the tree also uses small arm and gyro features (arm release spread, arm skew,
  gyro max, gyro timing). Under A these contribute nothing on the test player: they help
  separate the last few *training* windows but do not transfer to a new person.
- The std bars are large (often as big as the mean): with 3–5 folds and tiny trees,
  each fold picks a slightly different feature from the same near-duplicate group.

**Confusion matrices** (pooled test predictions):
- **A:** free throws are the problem: only 56% correct, **37% (15/41) predicted as
  layups**, 7% as threes. Layups (93%) and threes (86%; 14% predicted as free throws)
  are fine. Layups and threes are never confused with each other.
- **B:** all classes 85–93% correct; the few errors are again free throw ↔ neighbour
  (layup or three), never layup ↔ three.
- So the classes behave like an ordered scale of shot intensity (layup < free throw <
  three-pointer), and the free throw in the middle is the hard one.

**Group vs. stratified, per player** (`classification_report.txt`):

| Player | A test acc (held out) | B test acc (seen in training) |
| --- | --- | --- |
| Aditya | 0.719 | 0.938 |
| Jayant | 0.903 | 0.935 |
| Neal | 0.800 | 0.767 |

- Aditya drops the most when he is the new player: **13 of his 21 free throws are called
  layups**. His shots are softer overall (mean `accel_release_mean`: free throw 13.1,
  versus 15.2 / 14.7 for Jayant / Neal; his layups 8.5 vs. about 10), so the intensity
  thresholds learned from Jayant and Neal put his free throws on the layup side. When his
  own shots are in training (B), the tree learns his scale and gets 94%.
- That is the main finding of this stage: **the tree mostly learns "how hard the shot
  was", and how hard is "hard" differs per player.** The 9-point A–B gap means part of
  the accuracy in B comes from having seen the player's own intensity scale. Features
  that do not depend on the person's strength (timing, shape, ratios), or more players,
  would be needed to close it.
- Neal is slightly *worse* under B than A (0.77 vs 0.80). With only 30 windows, one
  window is 3.3 points, so this is within noise.

### Problems found

- **Duplicated / near-duplicated features hide each other in the importance rankings**
  (rms vs. energy, area vs. mean, the three identical accel-peak columns). The ranking
  is read by feature group. Stage 4's `SelectKBest` will face the same issue.
- **Small numbers make the std large**: A has only 3 folds (one per player), and fold
  sizes differ (64 / 31 / 30), so the mean ± std of A is rough. The pooled confusion
  matrix weights Aditya twice as much as each other player (no sample weighting, as
  decided).
- **The unlimited tree is much smaller than expected** (depth 3–4, not a large tree),
  because the classes are nearly separable by intensity alone. The overfitting picture
  is therefore "100% train vs. 81–90% test with a tiny tree", not a classic deep-tree
  curve. The depth curve is flat after depth 4.
- `sklearn.learning_curve` was not used (see Decisions); the hand-made version is in
  `learning_curve_table()`.
- In `metrics.csv` the count columns (`n_train`, `tree_depth`, `n_leaves`, …) are written
  as decimals because the same columns hold the mean/std rows.

### Team decision

**Approved** by the team on 2026-12-17. (1) The player-specific shot-strength effect (e.g. Aditya's softer free throws classified as layups when he is the test player) is **reported as a limitation**; no per-player normalization or extra strength-independent features are added. (2) Near-duplicate features are **kept**, because Stage 4 feature selection (SelectKBest inside the pipeline) handles them.

## Stage 4: Model comparison

### Goal

Compare three classifiers (decision tree, KNN, random forest) **fairly**: each one gets
its hyperparameters and its number of features (`k`) tuned automatically, and is then
scored on data that played no part in that tuning. We do this under both CV schemes
(A: new player, B: player already seen), so we can see which model is best and how
much each one depends on having seen the player before.

### What was built / how to run

| File | Purpose |
| --- | --- |
| `ml/run_models.py` | Nested GridSearchCV for 3 models x 2 schemes; writes everything below |
| `ml/tests/test_models.py` | 9 tests: `SelectKBest` is the first step of every pipeline and only KNN has a scaler; grids match the spec; KNN `n_neighbors` guard; our macro scorers give the same numbers as sklearn's built-in ones; selected features map back to the right names (synthetic data) and unselected features get importance 0; `k="all"` keeps everything; **under A the GridSearchCV fit data never contains the outer test player** (checked by recording the row indices GridSearchCV is fit on) and every inner validation fold is one whole player; `per_fold` has the expected columns |

Run from the repository root (after Stages 1–2):

```sh
python3 ml/run_models.py                      # writes ml/results/02_models/ (3-4 min on an 8-core laptop: 194-229 s)
python3 -m unittest discover -s ml/tests      # 49 tests (11 + 21 + 8 + 9), ~5 s
```

The random forest under B takes most of the time (192 settings x 5 inner folds x 5
outer folds, up to 500 trees each). Everything uses `n_jobs=-1` and `random_state=42`,
and two runs give identical results.

Outputs in `ml/results/02_models/`:

| File | Contents |
| --- | --- |
| `summary.csv`, `summary.md` | Model x scheme: train / validation / test accuracy and macro F1 (mean ± std over outer folds), test macro precision and recall, most common best hyperparameters |
| `per_fold.csv` | One row per model x scheme x outer fold: test player (A), every chosen hyperparameter in its own column (incl. `select__k`), number of selected features, validation F1 / accuracy, train and test accuracy / precision / recall / F1 |
| `gridsearch_{dt,knn,rf}_{group,stratified}.csv` | Full `cv_results_` of every GridSearchCV, with an `outer_fold` (and `test_player`) column |
| `confusion_{model}_{scheme}.png` | Confusion matrix of all 125 pooled outer test predictions (6 files) |
| `test_predictions.csv` | *(extra)* the pooled outer test prediction of every window for each model x scheme |
| `per_player_accuracy.png` | Scheme A: test accuracy for each held-out player, per model |
| `group_vs_stratified.png` | Test macro F1 per model, A next to B (mean ± std, dots = folds); the generalisation gap chart |
| `validation_curve_{knn_k,dt_depth,rf_trees}.png` + `.csv` | Train vs. held-out macro F1 while one hyperparameter changes (KNN `n_neighbors`, DT `max_depth`, RF `n_estimators`); A and B side by side |
| `rf_feature_importance.png` + `.csv` | Impurity importance of the tuned forest in each outer fold, mapped back to all 108 features (not selected = 0), mean ± std; top 20 plotted, all in the CSV |
| `feature_selection_frequency.png` + `.csv` | For each model x scheme, in how many outer folds `SelectKBest` kept each feature; top 20 plotted as a grid, all 108 in the CSV |

### Decisions and why

- **Nested cross-validation: three different scores, three different meanings.**
  - The **outer** split (Stage 3's schemes) makes the **test** set: A holds out one whole
    player, B a random stratified 20%.
  - Inside each outer training set, `GridSearchCV` runs its own **inner** split to make
    **validation** sets: A uses `GroupKFold(2)` on the two training players (train on one,
    validate on the other), B uses `StratifiedKFold(5)`. Every setting in the grid is
    scored on these validation folds, and the one with the best mean macro F1 wins.
  - The winning setting is refit on the whole outer training set. **Train score** = that
    model on its own training data (shows overfitting). **Validation score** =
    `best_score_`, the mean inner macro F1 of the winning setting (it was the *selection
    criterion*, so it is slightly optimistic). **Test score** = the outer test fold, which
    neither the model nor the tuning ever saw. **Test is the number we report.**
- **Feature selection lives inside the pipeline** (`SelectKBest(f_classif)` first in every
  pipeline, `k` ∈ {10, 20, 40, all} tuned together with the model).
  - *Why inside:* the features are picked again in every training fold from that fold's
    training windows only. If we picked features once on all 125 windows, the test
    windows would have helped choose them (leakage), and the test score would be too high.
  - *What `f_classif` does, simply:* for each feature on its own it compares how far
    apart the three shot types' averages are with how much the values spread inside each
    shot type (ANOVA F-score). Large = the feature separates shot types well. The top `k`
    are kept.
  - *Limitation:* it judges one feature at a time. Two copies of the same information both
    score high and are both kept (see Problems found), and a feature that only helps in
    combination with another can be dropped.
- **Scaling only for KNN.** KNN measures distances between windows, so a feature measured
  in large units (e.g. accel energy, in the hundreds) would drown out one in small units
  (e.g. a correlation between −1 and 1). `StandardScaler` (fit on training folds only,
  after selection) puts every feature on the same scale. Trees and forests split on one
  feature at a time with a threshold, so scaling does not change them.
- **Refit on macro F1.** `GridSearchCV` records accuracy, macro precision, macro recall
  and macro F1 for every setting, and picks the winner by macro F1 (the average F1 of the
  three shot types), so a model cannot win by being good on two classes and ignoring the
  third. With our almost balanced classes, accuracy and macro F1 are close anyway.
  Precision/recall/F1 use `zero_division=0` (see Problems found).
- **Grids exactly as in the spec** (DT 352 settings, KNN 112, RF 192). The largest KNN
  `n_neighbors` (15) is always possible: the smallest inner training fold is 30 windows
  (A, one player), and the script checks this before each search.
- **Ties.** Many settings score exactly the same on 30–100 validation windows (e.g. a
  depth limit that the tree never reaches). `GridSearchCV` then picks the *first* tied
  setting in grid order, i.e. the smaller `k`, the shallower tree, `gini`, the fewer
  trees. The number of tied winners per fold is in the `gridsearch_*.csv` files
  (`rank_test_f1_macro == 1`): up to 160 of 352 for the tree, 1–7 for KNN, 1–12 for the
  forest (86 in one B fold).
- **Validation curves use the outer folds, for description only.** They sweep one
  hyperparameter with the others fixed at the most common nested-CV choice for that
  model and scheme (stated in each panel). Nothing is tuned from them (the figure
  footnote says so). The RF curve adds 10 and 25 trees to the grid's 50–500 to show the
  low end.

### Results

**In short** (for slides):
- Every model was run **twice**: once with **GroupKFold** (A, by player) and once with
  **StratifiedKFold** (B, random shots).
- With StratifiedKFold all three models score 91–94%; with GroupKFold they score 63–79%.
- The **random forest** is best on a new player and loses the least between the two
  schemes. KNN is best on a known player but worst on a new one.
- Every mistake involves the free throw; layups and three-pointers are never confused
  with each other.
- Accel intensity features dominate.

**GroupKFold vs. StratifiedKFold at a glance:**

| | A. GroupKFold | B. StratifiedKFold |
| --- | --- | --- |
| How the test set is chosen | One whole player is held out | A random 20% of shots, same shot-type mix |
| Outer folds | 3 (one per player) | 5 (`shuffle=True`, `random_state=42`) |
| GridSearch inner split | `GroupKFold(2)` on the 2 training players | `StratifiedKFold(5)` |
| Question it answers | Does it work on a **new player**? | Does it work on a **player already seen**? |
| Decision tree test acc | 0.76 | 0.91 |
| KNN test acc | 0.63 | **0.94** |
| Random forest test acc | **0.79** | 0.92 |

StratifiedKFold scores higher because every player appears in both training and test,
so the model has already learned each person's shooting strength. GroupKFold is the
honest number for someone new; the difference between the two is how much a model
relies on having seen the player.

**Summary** (`summary.md`; mean ± std over outer folds; A = 3 folds, one per player;
B = 5 folds; F1 = macro F1):

| Model | Scheme | Train acc | Train F1 | Val acc | Val F1 | **Test acc** | **Test F1** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision tree | A (new player) | 0.975 ± 0.010 | 0.975 ± 0.010 | 0.732 ± 0.069 | 0.694 ± 0.089 | **0.758 ± 0.104** | **0.739 ± 0.113** |
| Decision tree | B (player seen) | 0.962 ± 0.015 | 0.961 ± 0.015 | 0.922 ± 0.026 | 0.920 ± 0.027 | **0.912 ± 0.059** | **0.908 ± 0.065** |
| KNN | A (new player) | 0.978 ± 0.031 | 0.978 ± 0.031 | 0.796 ± 0.087 | 0.782 ± 0.095 | **0.632 ± 0.152** | **0.607 ± 0.182** |
| KNN | B (player seen) | 0.992 ± 0.016 | 0.992 ± 0.016 | 0.960 ± 0.011 | 0.960 ± 0.011 | **0.944 ± 0.060** | **0.942 ± 0.063** |
| Random forest | A (new player) | 0.989 ± 0.015 | 0.989 ± 0.016 | 0.827 ± 0.076 | 0.810 ± 0.094 | **0.792 ± 0.086** | **0.780 ± 0.090** |
| Random forest | B (player seen) | 0.992 ± 0.012 | 0.992 ± 0.012 | 0.952 ± 0.007 | 0.951 ± 0.008 | **0.920 ± 0.062** | **0.916 ± 0.069** |

Test macro precision / recall are in `summary.md` (they track F1 within ±0.04, except
KNN under A: precision 0.73, recall 0.63).

- **Train is 96–99% everywhere; test is 91–94% under B and 61–79% under A.** All three
  models still overfit a little under B (5–7 points) and a lot under A (20–35 points).
- **Validation vs. test.** Under B, validation and test agree within 1–3 points, so the
  inner CV is a good guide. Under A it is not: validation only has two players to work
  with (train on Jayant, validate on Neal, or the other way round), and those two are
  more alike than either is to Aditya. The worst case is KNN in the Aditya fold:
  **validation F1 0.92, test F1 0.35**.

**Chosen hyperparameters** (most common over outer folds; all folds in `per_fold.csv`):

| Model | A (new player) | B (player seen) |
| --- | --- | --- |
| Decision tree | k=10 (2/3), max_depth=2 (3/3), min_samples_leaf=1 (2/3), gini (3/3) | k=10 (4/5), max_depth=2 (4/5), min_samples_leaf=8 (2/5), gini (4/5) |
| KNN | k=10 (2/3), n_neighbors=1 (2/3), uniform (3/3), p=1 (2/3) | k=all (4/5), n_neighbors=1 (3/5), uniform (4/5), p=1 (4/5) |
| Random forest | k=40 (2/3), 50 trees (3/3), max_depth=None (3/3), min_samples_leaf=1 (2/3) | k=all (4/5), 50 trees (5/5), max_depth=None (4/5), min_samples_leaf=1 (3/5) |

- Chosen `k` per fold: DT A 10, 10, all; DT B 10, 10, 10, 40, 10; KNN A 10, 10, 40;
  KNN B all, all, 10, all, all; RF A 40, 20, 40; RF B all, all, 10, all, all.
- **The tree wants few features and depth 2** (matches Stage 3: a couple of
  accel-intensity splits do almost all the work). **KNN and RF want all features under
  B but fewer under A**: when the test player is someone else, the extra (gyro, arm,
  shape) features stop helping.
- **KNN picks 1 neighbour** most of the time: under B the nearest window is usually
  another shot by the same player of the same type (`validation_curve_knn_k.png`: B falls
  from 0.98 at k=1 to 0.89 at k=15; A is flat around 0.64–0.71 with a huge spread).
- **50 trees is enough.** It is the first value in the grid and often tied, but in most
  folds it is the single best, and the RF validation curve is flat from 10 to 500 trees
  (A 0.78–0.80, B 0.92–0.94).
- `validation_curve_dt_depth.png`: depth 1 gives ~0.50–0.55 F1 (one split cannot separate
  three classes); from depth 2 on, test F1 is flat (A 0.80, B 0.92) while train F1 climbs
  to 1.0 under A, the Stage 3 overfitting picture again.

**Per-player test accuracy under A** (`per_player_accuracy.png`):

| Held-out player | Decision tree | KNN | Random forest |
| --- | --- | --- | --- |
| Aditya (64) | 0.703 | **0.422** | 0.672 |
| Jayant (31) | **0.903** | 0.774 | 0.871 |
| Neal (30) | 0.667 | 0.700 | **0.833** |

**A vs. B gap** (`group_vs_stratified.png`, test macro F1, B − A):

| Model | A | B | Gap |
| --- | --- | --- | --- |
| Decision tree | 0.739 | 0.908 | +0.17 |
| KNN | 0.607 | 0.942 | **+0.33** |
| Random forest | 0.780 | 0.916 | **+0.14** (smallest) |

**Which model is best?**
- **New player (A): random forest**, test F1 0.78 vs. 0.74 (tree) and 0.61 (KNN).
  - RF vs. tree (+0.04) is **within noise**: the std is ±0.09–0.11 with only 3 test
    players, and the tree actually wins 2 of the 3 folds (Aditya 0.68 vs 0.65 F1,
    Jayant 0.90 vs 0.86); RF wins clearly only on Neal (0.82 vs 0.64).
  - RF vs. KNN (+0.17) is larger and RF wins **all 3 folds**, but with 3 folds we cannot
    call even that statistically solid; most of it is the Aditya fold.
- **Player already seen (B): all three are close** (KNN 0.94, RF 0.92, tree 0.91, std
  ±0.06–0.07, same 5 folds). KNN has the best test F1 in 4 of 5 folds, but only 0.4–5
  points above the forest. Within noise.
- **Overall: random forest** is the safest choice: best (or tied) under A, within 3
  points of the best under B, and the **smallest A–B gap**. KNN is the most
  player-dependent: excellent when the player is known, worst on a new player. (Stage 5
  is meant to use the best model; RF matches the spec's expectation.)
- The tuned tree under A (0.758 test accuracy) is *lower* than Stage 3's untuned
  unlimited tree (0.807). Tuning with a 2-player inner CV picked settings (k=10,
  depth 2; k=all in the Neal fold) that suited the validation player but not the test
  player. This is the "validation under A is unreliable" problem above, not a bug: the
  untuned tree just happened to be a better fit for these 3 players.

**Confusion matrices** (pooled test predictions, `confusion_*.png`; per-player detail
from `test_predictions.csv`):
- **Layups and three-pointers are never confused with each other** by any model in
  either scheme. Every error involves the free throw in the middle, the same ordered
  "intensity scale" (layup < free throw < three) as in Stage 3.
- **A:** free throws are the hardest class for all models (54–59% correct; **37–44% are
  called layups**). Threes are called free throws 19% (RF), 28% (tree) and **56% (KNN)**
  of the time.
- **Aditya again** (the Stage 3 limitation; team decision: report it, no per-player
  normalisation): when he is the test player, 13–17 of his 21 free throws are called
  layups by every model, and KNN calls **20 of his 22 threes free throws**. His whole
  intensity scale is lower, so KNN (which compares raw distances to Jayant's and Neal's
  shots) shifts all his shots one class down. RF and the tree use thresholds and suffer
  less (7 and 5 threes wrong).
- **B:** free throws 83–88% correct, layups 93–98%, threes 95–98%; only a handful of
  free throw ↔ neighbour errors.

**Top features** (`rf_feature_importance.csv`, `feature_selection_frequency.csv`):

| Rank | RF importance, A | | RF importance, B | |
| --- | --- | --- | --- | --- |
| 1 | `accel_energy` | 0.109 | `accel_release_mean` | 0.114 |
| 2 | `accel_rms` | 0.100 | `accel_rms` | 0.112 |
| 3 | `accel_release_mean` | 0.088 | `accel_std` | 0.099 |
| 4 | `accel_area` | 0.069 | `accel_energy` | 0.095 |
| 5 | `accel_std` | 0.066 | `accel_area` | 0.058 |
| 6 | `accel_range` | 0.066 | `accel_mean` | 0.052 |
| 7 | `accel_max` | 0.052 | `accel_peak_height` | 0.047 |
| 8 | `accel_release_max` | 0.052 | `accel_release_max` | 0.046 |
| 9 | `accel_peak_height` | 0.051 | `accel_range` | 0.044 |
| 10 | `accel_mean` | 0.049 | `gyro_release_std` | 0.035 |

- **The top 10 is all accel intensity** (B: 9 of 10). The first non-accel feature is
  `gyro_release_std` (rank 12 under A, 10 under B). Accel features carry 90% (A) / 82%
  (B) of the forest's importance, gyro 9% / 12%, arm ~1% / 6%.
- **Selection frequency:** 7 features were kept by `SelectKBest` in **every** one of the
  24 tuned pipelines (3 models x 2 schemes x all folds): `accel_energy`, `accel_rms`,
  `accel_std`, `accel_range`, `accel_release_mean`, `accel_release_max`,
  `accel_peak_height`. The only non-accel features in the top 20 are gyro ones
  (`gyro_release_std`, `gyro_range`, `gyro_release_max`, `gyro_std`, `gyro_max_slope`),
  kept mostly because RF and KNN often chose `k=all`. (With `k=all` every feature counts
  as kept, which inflates those columns; the DT columns with `k=10` are the most
  informative.)
- **Agreement with Stage 3:** yes. Stage 3's permutation importance found only accel
  intensity mattered for a new player (`accel_release_mean`, `accel_rms` / `accel_energy`,
  `accel_area`), and the same group tops both rankings here. Under B the models also use
  a little gyro/arm information, as in Stage 3. And again this is exactly the feature
  group that depends on how hard a particular player shoots, which is why A stays well
  below B (Stage 3 limitation).

### Problems found

- **SelectKBest does not remove duplicate features.** Identical columns (`accel_max` =
  `accel_release_max` = `accel_peak_height`) and near-identical ones (`accel_rms` /
  `accel_energy`, `accel_area` / `accel_mean`) get the same (or almost the same) F-score,
  so they are kept together and use up several of the `k` slots. With `k=10` (on all
  125 windows) the kept set is 10 accel-intensity features correlated 0.75–1.00 with
  each other, about 5 groups: rms/energy, release mean/std, area/mean, mean slope, and
  range plus the three identical max columns. Results are still valid,
  but the Stage 3 team decision assumed SelectKBest "handles" near-duplicates; it only
  keeps them together, it does not deduplicate. Which of the three identical accel-max
  columns survives a `k` cut-off is arbitrary (e.g. `accel_max` kept in only 1 of 5 DT
  B folds, the other two copies in 5 of 5). Flagged for the team below.
- **Validation under A is optimistic and noisy** (two players in the inner CV): see
  Results. Nothing to fix without more players; reported.
- **sklearn 1.5 detail: macro scorers with text labels.** Our own `make_scorer(f1_score,
  average="macro", zero_division=0)` failed with "pos_label=1 is not a valid label";
  fixed with `pos_label=None` (ignored for macro averages). A test checks these scorers
  give exactly the same numbers as sklearn's built-in `f1_macro` etc.
- **`UndefinedMetricWarning` from weak settings.** A depth-1 tree can predict only two of
  the three classes on a validation fold, so precision for the third is 0/0. sklearn
  already sets that to 0 but warns once per fit (thousands of lines). Our scorers set
  `zero_division=0` explicitly: same numbers, no warnings.
- **f_classif warnings: none.** No feature is constant in any outer or inner training
  fold, so f_classif never divides by zero. The script checks this explicitly before each
  search (warnings from the parallel workers would otherwise only be printed).
- **A cosmetic numpy warning** ("invalid value encountered in cast", 1–3 lines per run)
  came from sklearn 1.5 building the `param_*` columns of `cv_results_` from an
  uninitialised buffer that it then fully masks. It does not affect any score; it is
  filtered by exact message and module around `GridSearchCV.fit`.
- **Ties** in GridSearchCV are common (see Decisions); the chosen setting is the first
  tied one in grid order, so "most common best parameters" partly reflect the grid order
  (e.g. `gini` before `entropy`, 50 trees before 100).

### Team decision

**Approved** by the team on 2026-12-17. The decisions for Stage 5 are:
1. Stage 5 model: **random forest**, approved by the team member on 2026-12-17.
   It has the best Stage 4 score under A and a smaller A–B gap than the other
   models. KNN has the highest score under B.
2. Duplicate features: retain identical columns and report that SelectKBest keeps
   them together, as agreed by the team.
3. Report KNN's Aditya fold (validation macro F1 0.92 → test macro F1 0.35) in the notebook as the clearest
   example of why the "new player" test matters.

---

## Stage 5: Sensor comparison, counting results and raw-recording inference

### Goal

Measure how much each signal contributes to shot-type classification, export the
final shot counts, and provide a command that takes a raw recording through detection
and classification with a held-out-player model.

### What was built and how to run

| File | Purpose |
| --- | --- |
| `ml/run_sensors.py` | Random forest nested CV for all seven signal subsets under both schemes |
| `ml/export_counting.py` | Final counter results compared with 10 attempts per recording |
| `ml/predict_recording.py` | Refit the selected forest for a held-out player and predict each event from raw sensor CSVs |
| `ml/run_all.py` | Rebuild the filtered data and run segmentation, features, tree exploration, model comparison, sensor comparison and counting export in order |
| `ml/tests/test_sensors.py` | Five tests covering signal selection, cross-signal features, feature-grid caps and prediction from raw data |

From the repository root with Python 3.11 and the dependencies in `requirements.txt`:

```sh
source .venv-ml/bin/activate
python ml/run_sensors.py --jobs 8
python ml/export_counting.py
python ml/predict_recording.py data/raw/neal_3-2026-12-11_21-53-05 --held-out-player neal --subset accel
python ml/run_all.py  # rebuild all experiment outputs
python -m unittest discover -s ml/tests
PYTHONPATH=src python -m unittest discover -s tests
```

Outputs in `ml/results/03_sensors/`: `sensor_comparison.csv` (all mean and standard
deviation metrics), `sensor_comparison.png` (comparison chart), `per_fold.csv`
(56 outer-fold scores and selected hyperparameters), and `test_predictions.csv`
(125 windows with predictions from every subset and scheme). Counting results are in
`ml/results/04_counting/counting_results.csv`.

### Decisions and why

- Use the Random Forest and full Stage 4 parameter grid. Each combination uses the
  same nested splits and scoring rule; feature selection is fit within each training
  fold. For a subset with fewer than 40 features, `all` is equivalent to the capped
  `k=40`, so the duplicate candidate is removed.
- Cross-signal features are available only when every signal they require is present.
  All subsets classify the same detected windows. The detector uses accelerometer,
  gyroscope and arm angle throughout this experiment.
- For the raw-recording demonstration, refit the forest on the two training players
  using the parameters chosen by inner CV for that outer fold. Raw sensor data is
  filtered in memory and passed through the existing counter, window and feature code.
  The recording's shot-type label is never an input to detection or prediction.
- Use Python 3.11.5 with the pinned sklearn 1.5.1 version used for Stage 4. The previous
  Python 3.14 environment could not install that version. The separate `.venv-ml`
  environment is ignored by Git. Rebuilding the 12 smoothed files restored gravity-derived
  arm angles; the regenerated windows and features matched the saved Stage 1 and 2 data.

### Results

Mean ± standard deviation across outer test folds, A (three held-out-player folds)
and B (five stratified window folds). All scores use the recording labels.

| Signal subset | Features | A accuracy | A macro F1 | B accuracy | B macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accel | 35 | **0.814 ± 0.102** | **0.802 ± 0.108** | **0.928 ± 0.030** | **0.927 ± 0.033** |
| Gyro | 34 | 0.517 ± 0.062 | 0.464 ± 0.069 | 0.832 ± 0.082 | 0.833 ± 0.079 |
| Arm angle | 35 | 0.403 ± 0.014 | 0.302 ± 0.025 | 0.904 ± 0.048 | 0.903 ± 0.049 |
| Accel + gyro | 72 | 0.792 ± 0.086 | 0.776 ± 0.090 | **0.928 ± 0.064** | 0.925 ± 0.071 |
| Accel + arm | 71 | 0.793 ± 0.108 | 0.776 ± 0.117 | 0.920 ± 0.036 | 0.916 ± 0.041 |
| Gyro + arm | 69 | 0.529 ± 0.098 | 0.468 ± 0.101 | 0.896 ± 0.054 | 0.896 ± 0.054 |
| All | 108 | 0.792 ± 0.086 | 0.780 ± 0.090 | 0.920 ± 0.062 | 0.916 ± 0.069 |

Accel has the highest mean test macro F1 under both schemes and the highest mean held-out
player accuracy. Its macro precision / recall are 0.832 / 0.813 under A and 0.938 / 0.928
under B. Accel-only per-player accuracies are 67.2% (Aditya), 90.3% (Jayant), and 86.7%
(Neal). The difference from all signals is small relative to the variation across players.
Arm angle by itself drops from 0.903 F1 under B to 0.302 under A, consistent with
player-specific motion patterns. The all-signal results and every outer-test prediction
match Stage 4's saved Random Forest results.

| Counting metric | Value |
| --- | ---: |
| Recordings | 12 |
| True attempts | 120 |
| Detected attempts | 125 |
| Total absolute error | 5 |
| Mean absolute error per recording | 0.417 attempts |
| Mean absolute percentage error | 4.17% |
| Exact counts | 8 of 12 recordings |

Four recordings overcount (three by one attempt and one by two). The counts are verified
against the existing counter and the team's 10-attempt labels.

**Raw-recording check.** All 12 raw recordings reproduced the corresponding 125
held-out-player predictions for each of the accel-only and all-signal forests, including
identical event counts. The accel-only model gets all 10 of Neal's three-pointers correct
with Neal held out; with Aditya held out it detects all 10 shots in his first free-throw
recording but classifies nine as layups. This is the player variation seen in Stage 4.
The mean per-player accuracy in the table weights the three players equally; pooling the
125 window predictions for accel gives 97/125 (77.6%).

**Verification.** All 54 ML tests and 34 preprocessing/counter tests passed. All 56 outer
fold metric rows were recomputed from the saved predictions, and the comparison chart was
visually checked. The individual pipeline stages and saved outputs were checked; the
full `run_all.py` sequence was not rerun as one command after Stage 5.

### Problems found

- Four adjacent window pairs overlap by 0.15–0.50 s. Three pairs straddle test folds
  under scheme B. Scheme A keeps all windows from a player in the same fold. B estimates
  performance when similar recording windows are available in training and may be optimistic.
- The five extra detections inherit their recording's shot label, and there are no
  timestamp-level annotations to identify those extras. The classification metrics
  measure agreement with recording labels on detected windows.
- The counter was tuned on these same recordings. Counting results therefore describe
  this collection, and independent sessions are needed to estimate performance on new data.
- Only three players are available. The subset ranking uses their outer-fold scores,
  so a new independent evaluation is needed to confirm the selected subset's performance.

### Team decision

Stage 5 implementation and verification were approved for the next stage by the team
member on December 17. Use accelerometer magnitude for the Random Forest classifier
because it has the highest average held-out-player F1 and uses 35 features. Keep the
established three-signal counting pipeline.

---

## Stage 6: Final notebook, documentation and submission preparation

### Goal

Present the completed Python pipeline and its findings in an executed notebook aligned
with the presentation rubric, document reproducibility, and make the final project
ready for packaging once the team finalizes the existing slide deck.

### What was built and how to run

| File | Purpose |
| --- | --- |
| `ml/shot_classification.ipynb` | Main deliverable, with saved plots, tables, discussion and raw-recording demo |
| `ml/README.md` | Setup, full pipeline commands, artifact descriptions, inference and submission instructions |
| `README.md`, `docs/development-process.md` | Current status and classification findings alongside the development history |
| `TEAM.md` | Team member list |
| `scripts/make_submission.py` | Validates the inputs and creates the submission ZIP with the requested directory structure when a final deck is exported |

```sh
source .venv-ml/bin/activate
jupyter notebook ml/shot_classification.ipynb
python scripts/make_submission.py --check
```

When the existing Google Slides deck is finalized, export it and run:

```sh
python scripts/make_submission.py --check --slides /path/to/final-slides.pdf
python scripts/make_submission.py --slides /path/to/final-slides.pdf
```

### Decisions and why

- The notebook reads the saved model and sensor results and produces lightweight plots
  and summaries. The expensive grid searches remain in Python scripts. It supports
  both the original repository layout and the extracted submission ZIP layout.
- Use grouped CV as the primary estimate of new-player performance and distinguish
  average per-fold scores from pooled metrics. The demo refits the accel-only forest
  using the saved inner-CV parameters of Neal's held-out fold. The training helper
  accepts explicit feature and parameter files for the submission layout.
- Include the raw and filtered data, the derived ML windows and features, the complete
  source code and tests, experiment outputs, the executed notebook, slides and docs.
  The ZIP builder uses a validated input manifest, excludes hidden files and bytecode,
  and checks ZIP integrity before replacing the destination when invoked to build it.
- The team requested retaining the existing Google Slides deck for later edits and
  explicitly asked to defer ZIP creation until the slide deck is ready. The `--check`
  mode verifies readiness without creating an archive. No data copies are retained.

### Results

- The notebook executed top to bottom with 14 code cells and 11 saved visualizations.
  Its sections cover the eight requirements in the spec, including original raw
  accel/gyro traces for all three classes and their filtered counterparts.
- Detection: 125 vs. 120 attempts, MAE 0.417, MAPE 4.17%, exact counts in 8/12 sessions.
- Classification: the all-feature Random Forest has the highest mean grouped F1
  (0.780) among the three tuned models. The accel-only RF leads the seven-subset
  comparison (81.4% mean grouped accuracy, 0.802 F1; 92.8% stratified accuracy,
  0.927 F1). Pooled grouped accuracy is 97/125 (77.6%) for accel-only RF.
- Inference example: Neal's ten three-pointers were detected and classified correctly
  while the forest was trained on the other two players.
- Verification: all 54 ML and 34 preprocessing/counter tests passed. The notebook
  was executed both in the repository and in a temporary simulation of the submission
  directory layout. The simulated layout linked the existing data and results and
  copied only the source code; it was removed afterward. The final saved notebook
  includes all executed outputs; all 11 plots were visually reviewed.
- The packaging dry run validated 242 input files before the future slide export.
  No submission archive was created. The end-to-end archive write will be checked
  when the team provides the finalized deck.

### Problems found

- Jupyter needs local kernel communication; the local kernel was permitted and the
  notebook executed successfully. The plotting modules use Matplotlib's noninteractive
  backend for batch plots, so the notebook explicitly enables the inline backend.
- The notebook documents recording-level labels, five extra detected windows,
  overlapping windows, small participant count, counter tuning on the same recordings,
  redundant features, player variation, and the need for independent evaluation.
- The final slide export is pending. The exact ZIP is intentionally deferred so that
  the final deck version is included.

### Team decision

The team approved proceeding from Stage 5 on December 17. Stage 6 notebook,
reproducibility documentation, team list and package builder are complete. The final
Google Slides edits, export and archive creation remain for the team to request.


### Follow-up: complete held-out raw-recording test (December 18)

`ml/evaluate_pipeline.py` runs the selected accel-only Random Forest against every
raw recording from a held-out player. For each split, the model is refit on the
other two players' features with their training-only inner-CV parameters. Test
sensor CSVs are read and processed through the entire pipeline before the recording
labels are used for scoring. No additional sensor datasets are saved.

```sh
python ml/evaluate_pipeline.py --held-out-player neal --show-events
python ml/evaluate_pipeline.py
```

The first command trains on Aditya and Jayant (95 detected training windows) and
holds out all three Neal sessions. It detects 30/30 attempts, with 26/30 matching
class labels (86.7%). All layups and three-pointers match, while six of ten free
throws match. The second command independently holds out each player. Across the
12 raw sessions it detects 125/120 attempts, with pooled classification agreement
97/125 (77.6%) and mean per-player agreement 81.4%. Predicted class totals are
53 layups, 33 free throws and 39 three-pointers (40 actual per class). Eight of
12 sessions match the total count and four match every class count. The output
includes individual event timestamps when `--show-events` is supplied, per-session
counts, aggregate class counts, count errors and the confusion matrix.

These splits evaluate classifier performance on players excluded from fitting.
The detector and accelerometer-only feature subset were selected using this
collection, and the recording labels provide weak event-level ground truth.
