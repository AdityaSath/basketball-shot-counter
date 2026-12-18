# Handoff: basketball shot counter + shot-type classifier (CS 328 final project)

You are a coding agent picking up this project for a team member. Read this file
fully, then follow **Step 1** (learn the codebase) before changing anything.

- **Repo:** `github.com:AdityaSath/basketball-shot-counter`
- **Branch to work on:** `counter-improvements`. All of the work below is on this branch;
  **do not merge into `main`** unless the team says so.
- **Course:** COMPSCI 328 Mobile Health Sensing & Analytics (UMass, Prof. Deepak Ganesan).
- **Team:** Neal Patel, Aditya Sathishkumar, Jayant Manem.
- **Deadline:** Canvas "Final Project", **Fri Dec 18, 2026, 11:59 PM ET**. Submit one zip:
  Jupyter notebook + scripts, dataset(s), slide deck, optional report, team list. Share
  the slides with dganesan@umass.edu.
- Last update of this handoff: 2026-12-17. Stages 1–5 are approved. Stage 6 notebook, documentation and submission builder
  are prepared on `counter-improvements`. The final slides and ZIP creation are pending at the team member’s request.

---

## 0. The project in one paragraph

A phone strapped to the shooter's bicep records Sensor Logger data
(accelerometer, gyroscope, gravity, orientation) at about 100 Hz. Three players each
took **10 shots** per recording of three types: **layup, free throw, three-pointer**.
That makes 12 recordings: Aditya has 6 (two phones), and Jayant and Neal have 3 each.
The pipeline is:

1. Filter the signals.
2. **Count shots** with a rule-based peak detector (no ML).
3. Cut a window around each counted shot.
4. Compute features.
5. **Classify the shot type** with scikit-learn.

**ML is used only for classification, never for detection** (team decision).

---

## Step 1: learn the codebase (do this first)

Read these files in this order:

| # | File | Why |
| --- | --- | --- |
| 1 | `README.md` | Project overview and data layout |
| 2 | `ml/SPEC.md` | **The plan** for the ML pipeline (stages 1–6), file list, outputs, submission zip |
| 3 | `ml/PROCESS.md` | **What was actually done**, stage by stage: decisions, results, problems, team decisions. Stages 1–6 are written |
| 4 | `docs/development-process.md` | Full history of the shot counter |
| 5 | `docs/counting.md` | The final counter's rules and settings |
| 6 | `src/basketball_shots/counting.py` | Counter code: `find_shot_peaks`, `confirm_shots`, `confirm_arm_raise`, `final_shots`, `count_recording` |
| 7 | `ml/common.py` | Shared ML paths and constants, `load_windows()`, `load_features()`, CV builders (`outer_folds`, `inner_splits`, `make_outer_cv`, `make_inner_cv`), `plot_confusion_matrix()` |
| 8 | `ml/segment_windows.py`, `ml/features.py`, `ml/run_decision_tree.py`, `ml/run_models.py` | Stages 1–4 |
| 9 | `ml/tests/*.py`, `tests/*.py` | What is guaranteed |
| 10 | `ml/results/02_models/summary.md`, `ml/results/03_sensors/sensor_comparison.csv` | Model and sensor results |

Then set up and check that everything runs:

```sh
git checkout counter-improvements && git pull
python3.11 -m venv .venv-ml && source .venv-ml/bin/activate
pip install -r requirements.txt            # scikit-learn 1.5.1 is pinned; code relies on it
python3 scripts/process_data.py            # builds data/smoothed/ (gitignored, so you must run this)
python3 ml/segment_windows.py              # Stage 1 -> ml/data/windows.csv/.npz
python3 ml/features.py                     # Stage 2 -> ml/data/features.csv
python3 -m unittest discover -s ml/tests   # expect 54 tests OK
PYTHONPATH=src python3 -m unittest discover -s tests   # expect 34 tests OK
```

`ml/data/` and `ml/results/` are committed, so you can read the results without
rerunning. `python3 ml/run_models.py` takes about 3–4 minutes.

---

## 2. Repository map

```
data/raw/<recording>/*.csv        Sensor Logger exports (12 recordings) + inventory.csv   [committed]
data/smoothed/<recording>.csv     filtered magnitudes + arm angle, 100 Hz                 [gitignored; run scripts/process_data.py]
data/labels/recording_labels.csv  recording_id, participant, shot_type, label_source      [ground truth]

src/basketball_shots/
  io.py              CSV loading, load_labels()
  preprocessing.py   magnitudes, 100 Hz resampling, Butterworth low-pass (accel 5 Hz, gyro 10 Hz),
                     edge flags, arm_angle_deg; smoothing experiments (median/moving avg/EMA)
  orientation.py     arm angle = angle of the gravity vector from the recording's median direction
  counting.py        THE SHOT COUNTER (final, do not change)
  dtw.py             DTW template matching (experiment only, not used by the final counter)

scripts/
  prepare_data.py          unzip + inventory the raw data
  process_data.py          raw -> data/smoothed/
  count_shots.py           counts per recording (with shot_type from the labels file)
  compare_counts.py        old per-type settings vs. the final shared settings
  plot_recordings.py       plots/<shot_type>/<recording>.png (rejected peaks marked with a black X)
  experiment_detection.py  arm/combined/DTW/smoothing experiments -> results/, plots_experiments/
  search_configs.py, search_smoothing.py   large configuration searches (showed over-fitting)
  make_submission.py       validate and package final deliverables when slides are exported

tests/                     34 counter/preprocessing tests
docs/                      counting.md, data-processing.md, detection-experiments.md, development-process.md
plots/, plots_experiments/, results/   counter plots and experiment tables

ml/
  SPEC.md, PROCESS.md      plan + running log (update PROCESS.md after every stage)
  common.py                shared helpers (see Step 1)
  segment_windows.py       Stage 1
  features.py              Stage 2
  run_decision_tree.py     Stage 3
  run_models.py            Stage 4
  run_sensors.py           Stage 5, seven signal subsets under both CV schemes
  export_counting.py       Stage 5, true vs. detected counts
  predict_recording.py     raw recording -> held-out model -> shot predictions and counts
  run_all.py               rebuild preprocessing and stages 1–5
  shot_classification.ipynb  executed final notebook
  README.md                reproduction and submission instructions
  tests/                   54 tests, including signal subsets and raw prediction
  data/                    windows.csv, windows.npz, features.csv, feature_list.md
  results/00_data/  01_decision_tree/  02_models/  03_sensors/  04_counting/
```

---

## 3. What was done, in detail

### 3.1 Preprocessing

- **Signals:** accel magnitude √(x²+y²+z²) and gyro magnitude, resampled to 100 Hz.
- **Filters:** 4th-order Butterworth low-pass, applied forward and backward with
  `sosfiltfilt`: accel 5 Hz, gyro 10 Hz.
- **Arm angle** (`arm_angle_deg`): the angle between the current gravity direction and
  the recording's median gravity direction, i.e. how high the arm is raised.
  - This doesn't depend on how the phone was strapped on.
  - It is added when `Gravity.csv` exists, which is true for every recording.
- The first and last 0.5 s of each recording are flagged as edges.

### 3.2 Shot counter (final; the team said keep it as is)

The counter is `counting.final_shots`. The same settings are used for every shot type.

1. **Accel peaks:** `find_peaks(height=12, distance=200, prominence=10, width=10)`.
2. **Gyro check:** gyro magnitude > 3 rad/s for **≥ 40 samples (0.4 s)** within ±100
   samples of the peak. This removes dribbles, which rotate the arm only briefly.
3. **Arm check:** the maximum arm angle within ±20 samples of the peak must be **≥ 60°**.
   Shots lift the arm 80–150°; dribbles don't.

Gyro peaks (`height=5, distance=200, prominence=5`) are reported separately but are
**not** used in the count.

**Result:** total error is **5** over 12 recordings, where the true count is 10 each
(120 shots, 125 detected). The overcounts are:

| Recording | Detected |
| --- | --- |
| Aditya threes | 12 |
| Aditya layups | 11 |
| Jayant threes | 11 |
| Aditya free throws, 17:01 recording (`2026-12-11_22-01-36`) | 11 |

These extra peaks look exactly like real shots on every measure.

**Experiments tried and rejected:**
- DTW shape check
- accel+gyro combined signal
- median / moving-average / EMA smoothing
- a search over 272,160 settings: it over-fit, scoring 14.24 error on held-out data vs. about 5–7 for the simple rule
- adaptive per-player thresholds: rejected because they don't generalise
- per-player tuning

Details are in `docs/detection-experiments.md` and `docs/development-process.md`.

### 3.3 Labels and players

`data/labels/recording_labels.csv` is the only source of labels; never parse
filenames. The two recordings named only by date (`2026-12-11_22-01-36` = free throw,
`2026-12-11_22-03-18` = three) were recorded by **Aditya** on a second phone.

| Player | Layup | Free throw | Three | Windows |
| --- | --- | --- | --- | --- |
| Aditya | 21 | 21 | 22 | 64 |
| Jayant | 10 | 10 | 11 | 31 |
| Neal | 10 | 10 | 10 | 30 |
| All | 41 | 41 | 43 | **125** |

### 3.4 ML Stage 1: segmentation (approved)

- One window per counted shot: **−1.5 s to +1.0 s** around the peak, which is 250 samples
  with the peak at index 150.
- One window per detected peak. Four pairs of adjacent windows share 0.15–0.50 s
  of samples. Three pairs cross outer folds under stratified CV; grouping by
  player keeps all four together. This was verified at Stage 5.
- Signals kept: accel magnitude, gyro magnitude and arm angle.
  - Raw x/y/z axes are **not** used, because they mainly record how each player strapped
    the phone, which would let a model identify the player.
- Label = the recording's shot type. Group = the player.
- The 5 extra detections keep their recording's label (we can't tell which ones they
  are). `recording_detected_count` records how many shots the counter found.

### 3.5 ML Stage 2: features (approved)

- **108 features** per window, in groups:
  - statistics
  - shape
  - phases: pre (−1.5 to −0.2 s), release (±0.2 s), post (+0.2 to +1.0 s)
  - frequency
  - shot-specific
  - cross-signal
- `accel_time_to_max` is always 0 and was dropped.
- Near-duplicate features are **kept**: `accel_max` = `accel_release_max` =
  `accel_peak_height`, rms ≈ energy, area ≈ mean.
- **Never** used as features: player, recording, time in the recording, shot index.
- Full list: `ml/data/feature_list.md`.

### 3.6 Cross-validation: two schemes, used everywhere

| | A. "group" = GroupKFold | B. "stratified" = StratifiedKFold |
| --- | --- | --- |
| Outer split (test) | `GroupKFold(3)` by player: test = one whole player | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Inner split (GridSearchCV validation) | `GroupKFold(2)` on the 2 training players | same StratifiedKFold(5) |
| Question | Does it work on a **new player**? | Does it work on a **player already seen**? |

Use `common.outer_folds(...)` and `common.inner_splits(...)`; do not rebuild these
splits yourself.

Other rules:
- `SelectKBest(f_classif)` sits **inside** every pipeline, with
  k ∈ {10, 20, 40, "all"} tuned by GridSearchCV.
- `StandardScaler` is used only for KNN.
- GridSearchCV picks the best setting by macro F1.
- **No sample weighting** (team decision), even though Aditya has twice as many
  windows.

### 3.7 ML Stage 3: decision-tree exploration (approved; professor's request)

- Setup: an unlimited-depth tree on all 108 features.
- Overfitting: **100% train** vs. **test 0.807 (A) / 0.896 (B)**.
- The trees are tiny: depth 3–4, 5–7 leaves.
- Only accel-intensity features matter.
- Aditya's softer free throws get called layups when he is the test player. The team
  decided to **report this as a limitation**, with no per-player normalisation.

### 3.8 ML Stage 4: model comparison (approved)

Nested GridSearchCV for decision tree, KNN and random forest under both schemes. Test
accuracy:

| Model | A: new player | B: player seen | F1 gap (B − A) |
| --- | --- | --- | --- |
| Decision tree | 0.76 | 0.91 | +0.17 |
| KNN | 0.63 | **0.94** | +0.33 |
| Random forest | **0.79** | 0.92 | **+0.14** |

- Layup vs. three is never confused; every error involves the free throw.
- The top features are all accel intensity, which carries 82–90% of the forest's importance.
- **Validation under A is unreliable.** In the fold where Aditya is held out, KNN scored
  0.92 on validation but 0.35 on test.

**Team decisions:**
1. **Duplicate features:** keep them and state as a limitation that SelectKBest keeps
   identical columns together.
2. **The KNN/Aditya example** (0.92 on validation → 0.35 on test) goes in the notebook
   and the slides.
3. **Stage 5 model: Random Forest, approved by the team member on December 17.**

---

## 4. What is left

The team works **stage by stage**:
1. Implement one stage.
2. Run the tests and look at the plots.
3. Summarise the results simply, with tables, for the team member.
4. Add a section to `ml/PROCESS.md` with these headings: Goal / What was built and how
   to run / Decisions and why / Results / Problems found / Team decision.
5. **Wait for approval before starting the next stage.**

### Stage 5: which sensors work best + counting export (approved)

The seven signal subsets were evaluated using the approved Random Forest, the Stage 4
nested CV splits and the same detected windows. Mean test accuracy and macro F1:

| Subset | A accuracy | A F1 | B accuracy | B F1 |
| --- | ---: | ---: | ---: | ---: |
| Accel | **0.814** | **0.802** | **0.928** | **0.927** |
| Gyro | 0.517 | 0.464 | 0.832 | 0.833 |
| Arm angle | 0.403 | 0.302 | 0.904 | 0.903 |
| Accel + gyro | 0.792 | 0.776 | **0.928** | 0.925 |
| Accel + arm | 0.793 | 0.776 | 0.920 | 0.916 |
| Gyro + arm | 0.529 | 0.468 | 0.896 | 0.896 |
| All | 0.792 | 0.780 | 0.920 | 0.916 |

- `ml/results/03_sensors/` contains the summary CSV, chart, all 56 outer-fold rows
  with tuned parameters, and predictions for all seven subsets under both schemes.
  Accel magnitude alone (35 features) leads both macro-F1 rankings. Recommend it for
  classification, subject to team review. The detector uses all three signals.
- `ml/results/04_counting/counting_results.csv`: 125 detected vs. 120 actual,
  total absolute error 5, MAE 0.417 shots/recording, MAPE 4.17%, exact counts 8/12.
- `ml/predict_recording.py` uses the original detector and a held-out-player forest.
  Example: `python ml/predict_recording.py data/raw/neal_3-2026-12-11_21-53-05 --held-out-player neal --subset accel`.
  All 12 raw recordings reproduced the saved grouped predictions for accel-only and
  all-signal subsets. Neal's example yields ten three-pointers.
- `ml/run_all.py` rebuilds preprocessing and stages 1–5 in order. Its stages and
  outputs were checked individually; the full sequence was not rerun as one command.
- All 54 ML tests and 34 counter/preprocessing tests passed. The detailed Stage 5
  record, including limitations and setup, is in `ml/PROCESS.md`.

**Team decision:** approved to proceed on December 17. Use accel-only Random Forest
for classification and the established three-signal detector.

### Stage 6: notebook + submission (ready for final slide export)

Completed:

- `ml/shot_classification.ipynb`: executed with saved tables and figures. Covers all
  eight spec sections, including raw/filtered signals per class, segmentation, count
  error, features, nested-CV comparison, confusion matrices, sensor ablation, and a
  raw Neal-three-pointer demonstration with the accel-only held-out-player forest.
- `ml/README.md`, `README.md`, `TEAM.md`, `docs/development-process.md` and
  `ml/PROCESS.md`: updated project findings and reproducibility instructions.
- `scripts/make_submission.py`: validates inputs and builds the spec's archive layout
  after a final exported PDF/PPTX is provided. `--check` verifies the manifest without
  writing a ZIP. All 88 tests pass.

Run from the repository root using `.venv-ml`:

```sh
python scripts/make_submission.py --check
```

**Remaining team actions:** finalize the existing [Google Slides deck](https://docs.google.com/presentation/d/14nL3RrXBtsDo-uFeOsnZ_QkCXkslHRI0i1jaWfAt1_U/edit?usp=sharing),
export it as a PDF or PPTX, then run:

```sh
python scripts/make_submission.py --check --slides /path/to/final-slides.pdf
python scripts/make_submission.py --slides /path/to/final-slides.pdf
```

The final archive will be `submission/cs328_final_project.zip` with `notebook/`,
`code/`, `data/`, `results/`, `slides/`, and `docs/`, plus a root README with
instructions. On December 17 the team member explicitly requested that the ZIP
remain uncreated until the slides are ready. Review the slides and submit the ZIP
on Canvas and share the deck with the professor when the team is ready.

### Slides (not code, but due with the submission)

The presentation is 8 minutes plus 2 minutes of Q&A. Rubric (Piazza @204):

| Part | Cover |
| --- | --- |
| Problem and pipeline | What we built, end to end |
| Data collection | Participants, instances per participant, window size and overlap, raw signals per class |
| Technical | Sensors, features, model, splits, GridSearch |
| Results | Confusion matrix, accuracy / precision / recall, counting results, best model, features and sensors |
| Conclusions | What we learned |

Use the existing slide deck; the team will edit it later. The notebook is the source
for final numbers and visuals. Suggested timing and evidence:

| Time | Evidence |
| --- | --- |
| 0:00–0:30 | Problem and pipeline: phone on dominant bicep, detect → segment → classify → count by type |
| 0:30–2:00 | 3 players, 12 sessions, 120 attempts; notebook raw/filtered plots, 5 Hz accel and 10 Hz gyro; 2.5 s windows |
| 2:00–4:00 | 108 features, nested grouped/stratified CV, feature selection and three tuned models |
| 4:00–7:00 | 125 vs. 120 attempts, MAE 0.417, MAPE 4.17%; `ml/results/02_models/group_vs_stratified.png`, `rf_feature_importance.png`, `ml/results/03_sensors/sensor_comparison.png`; notebook's accel-only RF confusion matrix and precision/recall |
| 7:00–8:00 | Accel-only RF 81.4% new-player accuracy and 0.802 F1; Aditya's softer free throws, 3 players, unannotated extras, and need for independent data |
| 8:00–10:00 | Q&A; notebook and `ml/PROCESS.md` have metrics, thresholds and hyperparameters |


---

## 5. Rules and team preferences

- **Do not change the shot counter** (`counting.py` settings). It is final.
- **No ML for detection; no sample weighting; no per-player normalisation or adaptive
  thresholds.** All of these were team decisions.
- Labels come only from `data/labels/recording_labels.csv`.
- Fit feature selection and scaling **inside** pipelines, on training folds only.
- Use `random_state=42` everywhere; runs must be reproducible.
- **Commit or push only when the team member asks.** Stay on `counter-improvements`;
  don't merge into main.
- **Communication style:** simple explanations, lots of tables. Write a spec or plan
  before larger changes and get approval first. Keep the team member in the loop at
  each stage.
- Document every stage in `ml/PROCESS.md`, because that makes the submission easier.
