# CS 328 basketball shot counter — final project audit

December 17, 2026 · `counter-improvements`, base commit `c8f5084` with Stage 6 working-tree changes.

The delivered Python pipeline works on the 12 collected recordings, and its saved
classifier and detector metrics are reproducible. The audit found and corrected an incorrect decision-tree summary in the notebook. The most urgent remaining results gap is the end-to-end count-by-shot-type analysis. The scientific
limitations are material to the interpretation of the results, especially the small
collection, tuning the detector on the evaluated recordings, and within-recording
random splits. This audit records review findings and recommended fixes.

## 1. Findings to address

| Priority | Finding | Evidence / recommended action |
| --- | --- | --- |
| **Fixed during audit** | **Incorrect decision-tree summary table in the notebook** | Notebook code cell 8 averages `metrics.csv` by scheme even though the CSV already contains `mean` and `std` rows. It previously displayed train/test accuracy of 0.800/0.661 (grouped) and 0.857/0.774 (stratified). The corrected cell selects `tree[tree.fold == "mean"]`, and the notebook was re-executed. Its verified unlimited-tree means are 1.000/0.807 and 1.000/0.896. The saved fold results were accurate. |
| Before presentation | **Overall count error obscures shot-type count error** | The existing counting CSV assesses total attempts, without using predicted types. The held-out accel RF predicts 53 layups, 33 free throws, and 39 threes versus 40 of each. Only 4/12 sessions have all three counts exactly right. Added a runnable raw-recording evaluation in `ml/evaluate_pipeline.py`; the resulting per-recording and per-class counts reproduce Section 3. Incorporate them into the notebook and slides. |
| Before presentation | **Evaluation scope and wording** | The primary result is 81.4% mean accuracy over three held-out players; pooled accuracy is 97/125 (77.6%). The 92.8% result uses random windows from the same recordings. All 125 stratified test windows have their recording represented in training, and three overlapping pairs split across folds. The classifier model/subset ranking uses these outer folds, while the detector was tuned against the same sessions. An additional recording-grouped CV comparison could estimate performance on separate sessions without sharing raw samples. Present these as cross-validated dataset results and use an independent collection for a final generalization estimate. |
| Before presentation | **Final presentation needs checking and final figures** | The notebook supplies each rubric element, but the existing Google Slides deck could not be opened in the available browser or web tool. The deck is pending the team's changes. Use real raw traces from the notebook, show an accel-only pooled confusion matrix, pair total error with class-count results, and explain the held-out-player limitation. |
| Before submission | **Dry-run manifest misses notebook-critical inputs** | A temporary manifest with `ml/results/03_sensors/per_fold.csv` omitted still passed `project_files()` (241 inputs). The demo requires this file. Extend the required list to every result CSV and image used by the notebook; verify the final exported archive once the team supplies the slide file. All files are present in the current workspace. |
| Before submission | **Historical counter experiment split no longer reproduces** | `results/detection_experiments.csv` identifies the two date-only sessions as `unknown`, while the current label file identifies them as Aditya. `experiment_detection.load_data()` now puts all 12 in development and none in `new`; re-running the historical script therefore changes `dev_error` and makes `new_2_error` an empty-set zero. An in-memory recreation of the historical 10-development/2-unattributed split reproduced all ten saved experiment error summaries, 5,000 configuration-search rows and all 62 smoothing-search rows exactly. Preserve that membership in a fixed manifest or explicitly mark those outputs as historical. Final detector/ML outputs use the current labels. |
| Before submission | **Classifier default and final inference mode** | `ml/predict_recording.py` now defaults to the selected `accel` subset (fixed December 18) and requires `--held-out-player` to be one of the three existing participants. All seven subsets work in evaluation mode. If supporting a new unlabeled recording directly, add a clearly distinct all-data-trained inference mode using grouped-CV-selected parameters. Keep the held-out demo for evaluation. |
| Before submission | **Conflicting count documentation and stale visual label** | `docs/counting.md` still includes an old 126-shot table and unlabeled sessions. `docs/data-processing.md` describes raw-axis use for magnitudes without clearly explaining the gravity-direction calculation. `scripts/count_shots.py` and `scripts/compare_counts.py` still describe 10 as unverified despite team confirmation of recording-level counts. The Stage 1 `raw_signals_by_class.png` is made from filtered windows; its title says “Raw (smoothed).” Update current descriptions and label original results as historical. The notebook contains genuine original-sample raw plots. |
| Future validation | **No event annotations, mixed-shot or background-only sessions** | All 12 `Annotation.csv` files are empty. The five-attempt net overcount cannot establish which detections are extra or whether missed and false detections cancel. Recording-level shot-type labels are inherited by every detected peak. Collect independently annotated shots, mixed sequences, dribble-only/no-shot recordings and new players. The 2-second peak spacing also limits close-together attempts. |
| Future validation | **Gravity-derived arm angle varies with coordinate basis** | The rest direction uses component-wise medians in `src/basketball_shots/orientation.py`. Rotating the gravity coordinate basis 32 times per recording changed computed angles by as much as 11.21°, although the final count stayed the same on every tested recording. Describe it as a relative arm-angle estimate and consider a rotation-equivariant baseline in a future counter revision. |
| Documentation / extension | **Gyro activity counts cumulative samples** | `gyro_active_samples()` counts all samples above 3 rad/s in the ±1 s window. A synthetic test with 40 nonconsecutive active samples still passed `confirm_shots()`. Describe the rule as at least 0.4 s total time above threshold within the window. The literal detector settings are otherwise implemented correctly. |
| Documentation / extension | **True count is hard-coded** | `ml/export_counting.py` assumes all recordings contain 10 attempts. This is correct for the current collection, but future sessions with different targets must carry a verified `true_count` in the recording-label manifest. |
| Low | **Filter figure provenance** | The ignored presentation example's raw-source SHA matches; the old smoothed CSV SHA is stale because the schema changed. Recomputing the plotted 4–13 s peaks gives exactly 41.3425 raw and 24.5553 filtered, so its underlying illustrated acceleration values remain valid. |

## 2. Verified pipeline and data

- 12 recording directories, 12 unique class/participant labels, 12 filtered CSVs,
  and 36 accelerometer/gyroscope/gravity source hashes verified against the manifest.
  All 12 annotations are empty; exact attempt counts come from the team's collection
  confirmation. There are 689.62 seconds (about 11.5 minutes) of synchronized data.
- True attempts per participant: Aditya 60 (two sessions per class), Jayant 30,
  Neal 30. The three classes have 40 real attempts each. Detected windows: 64, 31,
  30 per participant; 41 layup, 41 free throw, 43 three-pointer.
- Preprocessing computes magnitudes before interpolation and filtering; it validates
  source timing and aligns accel/gyro to 100 Hz. Fourth-order Butterworth low-pass
  parameters are 5 Hz and 10 Hz; both use forward/backward offline filtering.
  Gravity coverage matches the shared span of the current data. A fresh run produces
  byte-identical smoothed CSVs.
- Detector uses `find_peaks` with the literal thresholds and sustained-activity/arm
  confirmation. The counter is independent of shot-type labels. CLI counts reconcile
  with Stage 5 counting export: 125 detected attempts, MAE 0.4167, MAPE 4.17%, exact
  totals in 8/12 sessions. Independent accel-only peak count absolute error = 7,
  gyro-only = 9, combined confirmation = 5.
- Segmentation yields `(125, 3, 250)` windows, 1.5 seconds before through 0.99 seconds
  after each detected peak. No current window requires padding. Four neighboring pairs
  share 0.15–0.50 s. Rebuilt arrays and features match saved artifacts within about
  1e-11; labels and window IDs match exactly.
- The 108 features are finite and exclude player, recording ID, timestamps and labels
  from model inputs. There are 35 accel, 34 gyro, 35 arm and 4 cross-signal features.
  Some features are identical or highly correlated. Feature selection is fit within
  each training fold, and KNN scaling is inside the pipeline.
- All 24 Stage 4 and 56 Stage 5 outer-test fold metric rows independently reconcile
  with the saved predictions. The 24 Stage 4 selected hyperparameter combinations
  are rank 1 by inner macro F1 and match the saved inner-validation scores. Grouped
  inner and outer folds have no player overlap; each event is tested exactly once.
  The depth and validation curves are diagnostic sweeps on outer folds (some fixed
  choices are the modal settings across folds); use nested-CV fold results for
  performance reporting and treat those curves as exploratory.
- For all seven signal subsets, running the raw-recording prediction function on all
  12 sessions reproduced every one of the 125 grouped predictions, including event
  timestamps and counts. The selected accel-only model is correctly exercised by the
  explicit `--subset accel` example. A synthetic raw no-motion recording returns
  zero detected shots, and a missing Gravity.csv triggers an explicit error.
- All 88 tests pass (54 ML, 34 preprocessing/counter); dependency checks report no
  broken requirements. All 50 saved PNG files opened and passed integrity checks.
  The executed notebook contains 14 code cells with saved outputs, including 11
  figures. No error outputs; the summary aggregation error described above has been corrected and the notebook rerun successfully.
- **Full pipeline reproduction:** `ml/run_all.py` completed every stage in a
  temporary isolated workspace. All 25 regenerated ML result CSVs match the saved
  results when fit/score timings are excluded. The full artifact list matches, and
  all 23 regenerated ML figures passed integrity checks. The temp workspace was
  removed after verification.
- Submission `--check` validates 242 current input files, with the final slide
  export pending. Stage 6 previously verified the notebook in the original and
  simulated archive layouts. The final slide export and archive creation are deferred.

## 3. Classification and count-by-type audit

### Classification scores

For the approved RF with accel-only features:

| Metric | Grouped mean over three players | Stratified mean over five folds |
| --- | ---: | ---: |
| Accuracy | 81.39% ± 10.15 percentage points | 92.80% ± 2.99 points |
| Macro precision | 0.832 | 0.938 |
| Macro recall | 0.813 | 0.928 |
| Macro F1 | 0.802 ± 0.108 | 0.927 ± 0.033 |

The pooled grouped confusion matrix and per-class metrics are different from the
mean per-player metrics because Aditya contributes 64 windows and the other players
31 and 30. Pooled 97/125 accuracy is 77.6%, with macro precision 0.779, macro recall 0.775 and macro F1 0.769.

| Recording label (row) | Predicted layup | Predicted free throw | Predicted three | Recall |
| --- | ---: | ---: | ---: | ---: |
| Layup (41 detected windows) | 38 | 3 | 0 | 92.7% |
| Free throw (41 detected windows) | 15 | 23 | 3 | 56.1% |
| Three-pointer (43 detected windows) | 0 | 7 | 36 | 83.7% |

Mean outer-fold score ranks accel above all signals (0.802 vs. 0.780 macro F1),
with a small difference relative to variation across players (±0.108 and ±0.090).
Random Forest leads the three tuned all-feature models; the accel-only RF is the
best evaluated subset. The untuned exploratory tree has 0.794 grouped F1, so RF's
advantage is modest. The available folds provide insufficient evidence to establish statistical superiority or optimality across untested model/sensor combinations. An alternative selection within each outer fold using existing inner
scores selects all signals for Aditya, accel for Jayant, and accel+arm for Neal;
its aggregate accuracy is 81.39% and macro F1 0.8025. This exploratory
recalculation uses the same dataset and still needs independent validation.

### End-to-end counting by predicted class

For each recording, the true class count is 10 for its labeled class and 0 for the
other two. Grouped predictions from the accel-only RF supply the pipeline's predicted
counts. This is distinct from counting all types together.

| Recording | True class | Predicted layups | Predicted free throws | Predicted threes |
| --- | --- | ---: | ---: | ---: |
| Aditya 17:01 | Free throw | 4 | 6 | 1 |
| Aditya 17:03 | Three-pointer | 0 | 4 | 6 |
| Aditya layups | Layup | 11 | 0 | 0 |
| Aditya free throws | Free throw | 9 | 1 | 0 |
| Aditya layups p2 | Layup | 10 | 0 | 0 |
| Aditya threes | Three-pointer | 0 | 3 | 9 |
| Jayant threes | Three-pointer | 0 | 0 | 11 |
| Jayant free throws | Free throw | 0 | 10 | 0 |
| Jayant layups | Layup | 7 | 3 | 0 |
| Neal threes | Three-pointer | 0 | 0 | 10 |
| Neal free throws | Free throw | 2 | 6 | 2 |
| Neal layups | Layup | 10 | 0 | 0 |
| **Predicted totals** | | **53** | **33** | **39** |
| **True totals** | | **40** | **40** | **40** |

- Summed absolute class-count differences across the 36 recording/class cells: 55
  (19 layup, 27 free throw, 9 three-pointer). Mean absolute error per class per recording:
  55/36 = 1.528. A wrong class creates a count deficit in one class and surplus in another,
  so this metric captures count deviations by class, including both sides of a substitution.
- Exact counts of all three classes: 4/12 recordings. Exact total counts: 8/12.
- The pooled diagnosis supports the free-throw interpretation: the classifier often
  confuses softer free throws with layups. Aditya's first free-throw recording has
  the correct total of ten, but nine are classified as layups.

Sources: `ml/results/03_sensors/test_predictions.csv`, `per_fold.csv`,
`sensor_comparison.csv`, `ml/results/04_counting/counting_results.csv` and the
recording labels. These figures can be generated from existing results, without
running new fitting or changing the detector.

## 4. Presentation rubric mapping

The supplied rubric specifies a ten-minute slot (eight minutes of presentation,
two for Q&A). It does not prescribe a numerical point breakdown, so the statuses
below assess evidence readiness and remaining work. The actual Google Slides deck
could not be inspected; this assessment concerns the available project material.

| Rubric item and time | Evidence in project | Assessment / action |
| --- | --- | --- |
| Problem overview & pipeline — 0:30 | Notebook introduction, source modules, raw demo | **Covered.** State shot-attempt detection, classification and counts by type; diagram sensor → detector → window → feature → RF → counts. |
| Data collection & processing — 1:30 | Label manifest, inventory, notebook raw and filtered time series, windows and overlap | **Covered.** Show 3 players, 12 sessions, 60/30/30 true attempts; 100 Hz, 5/10 Hz filters and 2.5 s window. Clarify raw traces are original-sample magnitudes and release is estimated by the acceleration peak. |
| Technical implementation — 2:00 | Detector settings, feature catalog, decision-tree exploration, nested GridSearchCV, reproducible scripts | **Covered.** Explain sensor fusion for detection and acceleration-only final classifier; show time/frequency features, grouped held-outs, inner validation and grids. The Stage 3 table has been corrected. |
| Results & analysis — 3:00 | Count export, model and sensor results, confusion matrices, per-class reports, feature importance, per-player charts | **Strong evidence; add class-count evaluation.** Present mean 81.4% new-player accuracy and 0.802 macro F1, pooled confusion matrix with 56.1% FT recall, 92.8% same-recording stratified accuracy with proper caveat, 0.42 count MAE and predicted per-type totals. Discuss RF vs. KNN/DT, accel features and sensor comparison. |
| Conclusions — 1:00 | Notebook findings and process log limitations | **Covered.** Utility of accel intensity, difficulty of free throws and player variation, limits of three players/one day, independent event annotations and new mixed sessions. |
| Q&A — 2:00 | Code, per-fold metrics, hyperparameters, count/feature documentation | **Prepared evidence.** Have explanations of grouping, overlapping windows, peak thresholds, total vs. class counts, why a phone arm angle helps counting, how release peaks are approximated, and why there is no event-level detection precision/recall. |

Overall: the implementation covers all required topics and has strong technical depth
for the project. Results presentation needs per-type count evaluation and careful qualification of the validation strategy. The corrected notebook table is ready. The final
slides, actual archive packaging, and submission remain pending. The final slide export and ZIP creation are deferred at the team member’s request.

## 5. Closeout checklist

1. The notebook cell 8 correction and execution are complete. Add the end-to-end
   class-count table and explain the distinction between grouped mean and pooled scores.
2. Finalize slide content using the rubric timing above; use the notebook's true raw
   traces and updated results. Review the slide deck and rehearse the eight-minute talk.
3. Update old count descriptions and isolate historical experiment membership for
   reproducibility. Strengthen the submission input checks and verify the team's full
   names in `TEAM.md`.
4. The inference command now defaults to accel; review the optional general new-recording mode.
   Preserve the held-out-player demonstration for reporting evaluation metrics.
5. When the final slide export is available, run `scripts/make_submission.py --check`
   with `--slides` and create and inspect the requested archive. Stage 6 changes and
   this audit are in the working tree, so coordinate the final commit with the team.
6. For future experiments, capture independent mixed-shot and background-only
   sessions with exact shot timestamps, then validate the counter and classifier on
   additional players and report event-level precision/recall with aggregate counts.
