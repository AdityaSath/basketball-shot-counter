# Basketball shot classification and counting

CS 328 final project: detect individual shot attempts in phone inertial recordings,
classify each as `layup`, `free_throw`, or `three_pointer`, and count attempts by type.
The phone was strapped to the side of the participant's dominant-arm bicep.
This project counts attempts; made/missed baskets require separate ground truth.

## Current status

The complete Python pipeline reads raw phone sensors, filters and synchronizes their
magnitudes, detects shot attempts, segments shot windows, extracts features, and
classifies each event. Three participants collected 12 sessions of 10 attempts each.
The rule-based counter detects 125 attempts; Random Forest using accelerometer
magnitude features has the highest mean held-out-player classification score.

| Result | Value |
| --- | ---: |
| True / detected attempts | 120 / 125 |
| Mean absolute count error per session | 0.417 attempts |
| Mean absolute percentage count error | 4.17% |
| Best all-feature model, held-out-player macro F1 | Random Forest, 0.780 |
| Accel-only Random Forest, mean held-out-player accuracy / F1 | 81.4% / 0.802 |
| Accel-only Random Forest, mean stratified accuracy / F1 | 92.8% / 0.927 |

Classification scores compare predicted shot types with recording-level labels on
125 detected windows. There are three players, and the detector was tuned using
these same sessions. See the [ML process log](ml/PROCESS.md) for the full evaluation
and limitations.

### Run the project

Use Python 3.11 and the pinned dependencies:

```sh
python3.11 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r requirements.txt
python scripts/process_data.py
jupyter notebook ml/shot_classification.ipynb
```

- [Executed notebook](ml/shot_classification.ipynb) — main technical deliverable.
- [ML guide](ml/README.md) — commands, model results, raw-recording inference and final submission preparation.
- [Data processing](docs/data-processing.md) — preprocessing and filtering.
- [Counting](docs/counting.md) and [development history](docs/development-process.md) — detection settings and experimentation.
- [Team](TEAM.md).

A single command rebuilds the experiments: `python ml/run_all.py`. To run the
raw-recording demonstration using a held-out-player classifier:

```sh
python ml/predict_recording.py data/raw/neal_3-2026-12-11_21-53-05 --held-out-player neal
```

The selected filters are fourth-order low-pass Butterworth designs at 5 Hz for
acceleration and 10 Hz for gyroscope, applied forward and backward. The signals
are accelerometer magnitude, gyroscope magnitude, and gravity-derived arm angle.
The detector uses all three signals; the selected classifier uses acceleration-derived
features from each 2.5-second window. Raw and smoothed recordings are retained along
with derived windows, features, and evaluation outputs.

### Final submission

The notebook, code, data, results and documentation are prepared. The existing Google
Slides deck is pending the team's final edits and export. Check the project inputs
without creating an archive:

```sh
python scripts/make_submission.py --check
```

When the slides are finalized, run `python scripts/make_submission.py --slides /path/to/final-slides.pdf`
to create `submission/cs328_final_project.zip`. See the [ML guide](ml/README.md).

## Prepared data

Run from this repository (Python 3.9+; no packages required for preparation):

```sh
python3 scripts/prepare_data.py
# Or specify a different directory containing the ZIP archives:
python3 scripts/prepare_data.py --data-dir /path/to/data
```

The default data directory is this repository's `data/` directory:

```text
basketball-shot-counter/
  data/
    raw/<archive-stem>/*.csv       Extracted streams, one directory per recording
    raw/inventory.csv              Recording and timing inventory
    smoothed/<archive-stem>.csv    Filtered magnitudes, arm angle, time, edge flag
    smoothed/manifest.json         Settings, source hashes, and timing QA
  README.md
  scripts/prepare_data.py
```

Preparation checks ZIP content integrity and refuses to overwrite an extracted
file whose content has changed. ZIPs are removed after successful extraction and
inventory writing to avoid retaining duplicate raw data. Running it with no new
ZIPs leaves existing recordings alone. `raw/inventory.csv` is updated;
store human corrections in a separate manifest during implementation.

Collection inventory (initial observations from December 13, updated after team labeling):

| Item | Observed value |
| --- | --- |
| Recording archives / extracted files | 12 / 96 |
| Participants | Aditya, Jayant, Neal |
| Labeled recordings per class | 4 layup, 4 free throw, 4 three-pointer |
| Duration | 34–92 seconds per recording; approximately 11.5 minutes total |
| Main streams | `Accelerometer.csv`, `Gyroscope.csv` |
| Additional streams | Gravity, Orientation, AccelerometerUncalibrated, GyroscopeUncalibrated |
| Sensor columns | `time,seconds_elapsed,z,y,x`; explicitly select axes by name |
| Median accel/gyro sampling rate | Approximately 100 Hz |
| Initial timestamp checks | No nonincreasing timestamps or gaps greater than 3× median interval in accel/gyro |
| Annotation files | All 12 are empty |
| Device metadata | 10 recordings: iPhone 16 Pro Max; 2 recordings: iPhone 18 Pro |

The team confirmed 10 attempts per session. Both timestamp-only recordings were
identified and labeled in `data/labels/recording_labels.csv`. The 12 sessions
produce 120 actual attempts; event timestamps are unavailable. These recording-level
labels are the source of the supervised classification labels.

## Original planning notes (December 13, 2026)

The following records the original project plan. The implemented methods, chosen
parameters and actual results are documented in the current ML guide and process log above.

### Thirty-minute planning session

| Minutes | Decision / deliverable |
| --- | --- |
| 0–5 | Confirm participants, phone placement/orientation, handedness, counts, and whether pauses/dribbling/walking occur in each recording. |
| 5–10 | Choose the test protocol and freeze a recording/participant split manifest. |
| 10–17 | Inspect development signals; agree on event annotation and initial filtering/windowing settings. |
| 17–23 | Fix the baseline models, small tuning grids, and sensor/feature comparisons. |
| 23–28 | Fix classification and counting metrics and required presentation figures. |
| 28–30 | Assign implementation work and define the minimum deliverable for tomorrow. |

### Pipeline to implement in Python

```text
Recording manifest + raw sensor CSVs
  → validate axes and compute raw accelerometer/gyro magnitudes
  → synchronize and resample the two magnitude signals
  → filter / smooth magnitudes
  → detect candidate shot events and extract windows
  → compute time/frequency features
  → classify each candidate and reject background
  → merge duplicate detections
  → timestamped events + counts by shot type
```

#### 1. Manifest and ground truth

Create `annotations/recordings.csv` with `recording_id`, `participant_id`,
`shot_type`, `label_verified`, `true_shot_count`, `sensor_location`, `handedness`,
`device`, and `notes`. Preserve unknown values as missing, not zero. Filename
hints are starting points for human confirmation, not verified labels.

Create `annotations/events.csv` with `recording_id`, `event_id`, `start_s`,
`anchor_s`, `end_s`, `shot_type`, and annotation confidence. Define one consistent
anchor, such as the principal shooting-arm motion peak. Use videos/collection
notes if available; otherwise review signal plots and record uncertain events.
Annotate background intervals too: resting, walking, dribbling, and retrieval.
Do not label every window in a layup recording as a layup.

Keep evaluation annotations independent of detector outputs; reference labels
must not simply confirm the peaks selected by the proposed detector. Test labels
may be prepared independently, but test signals and labels must not guide tuning.

#### 2. Honest train/validation/test split

Freeze the split before exploring class-specific signal patterns or fitting any
data-dependent transformations. Basic extraction and timestamp QA are already done.

Preferred primary question: **does the system work on a new player?** If the three
inferred participants are confirmed and each has all classes, reserve one entire
participant for final testing. Choose that participant before comparing results.
Use the other two participants for development, with leave-one-participant-out
cross-validation (two folds). This is a small, noisy estimate; report each fold.
All recordings from a participant, including the extra layup file, stay together.

Alternative question: **does it work on another recording from a known player?**
Use whole-recording holdouts with class coverage and group-aware validation. This
measures a different form of generalization and needs enough independent files;
the present collection appears to have only one recording for most player/class
pairs. Do not promise ordinary stratified five-fold CV with this dataset.

Never split overlapping windows or shots from one recording randomly between
train and test. Fit scaling, imputation, feature selection, and any learned
detector thresholds inside training folds. Choose preprocessing and detector
settings on development folds too. Refit the selected approach on all development
data, freeze it, and evaluate the final holdout once. If we later tune against
those results, that holdout becomes development data and a new test set is needed.

#### 3. Load, synchronize, and filter

- Use pandas/NumPy; validate numeric axes, missing/nonfinite values, duplicates,
  recording gaps, and signal clipping. Use `seconds_elapsed` for alignment; avoid
  converting large nanosecond timestamps to imprecise floating-point values.
- Confirm units and whether `Accelerometer.csv` already excludes gravity using
  app documentation and stationary development segments. The exported values and
  separate Gravity stream suggest this possibility; do not subtract gravity twice.
- Compute accelerometer and gyro magnitudes from original x/y/z samples first.
  Align these scalar signals on their shared time span and resample to a common
  100 Hz grid. Interpolate only short gaps;
  flag or split long gaps. Use anti-alias filtering before any downsampling.
- Use the selected fourth-order Butterworth low-pass filter at 5 Hz for acceleration;
  use the selected fourth-order 10 Hz Butterworth low-pass for gyroscope.
- For offline analysis, use second-order sections and `sosfiltfilt`; document that
  this uses future samples. A live streaming demo needs a causal filter and an
  explicit latency budget. Filter within each recording, never across files.
- Export only `accel_magnitude` and `gyro_magnitude`, plus time and the edge flag.
  All later segmentation, feature engineering, classification, and counting use
  these two scalar signals. Raw x/y/z are used only to calculate magnitudes.

#### 4. Segment individual shots and reject background

Two useful experiments answer different questions:

1. **Known-shot classification:** extract windows around independently annotated
   shot anchors to compare classifiers without detector errors. Report this as
   classification given an annotated shot, not end-to-end accuracy.
2. **Full-recording detection and classification:** detect candidate motion events
   from acceleration/gyro magnitude or energy, classify/reject them, merge
   duplicates, and count. This is the actual deployment pipeline.

Start with a 2-second event window (1 second before and after the anchor); compare
1.5 and 3 seconds on development data if the motion is truncated. At 100 Hz these
are 150, 200, and 300 samples. Preserve the same event ID for every derived window.
Do not assume shots are evenly spaced or divide each file into ten equal parts.

For candidate detection, start with smoothed motion energy, peak prominence, and
an approximately 1-second minimum event separation, then validate against the
annotated events. One shot may produce several peaks, especially during layups.
Never set the detector to return exactly the known count for a file.

Also demonstrate course-style sliding segmentation: 2-second windows, 50% overlap
(1-second hop), with shot/background labels based on annotations. Merge consecutive
positive windows into events before counting. Compare this approach with the
event-centered detector only if the baseline is complete.

Background rejection is required to avoid counting dribbles or retrieval motions
as shots. Prefer a shot/background stage followed by the three-class classifier,
or a four-class classifier if background labels are sufficient. A confidence
threshold alone needs validation and is not evidence of reliable rejection.
Only retain an event if its complete window is available, or document a consistent
boundary-padding policy; account for excluded edge events when reporting results.

#### 5. Features and classifiers

For each of the two magnitude channels, start with mean, standard deviation, RMS,
min/max, range, and interquartile range. Add peak prominence/count and magnitude
derivative RMS if useful; calculate derivatives using the actual time step.
No per-axis features or axis correlations are used. The derivative of acceleration
magnitude is a scalar-change feature, not the full vector jerk magnitude.

For a frequency-feature extension, demean and taper windows before computing
dominant frequency and band energies, initially 0.5–3, 3–8, and 8–15 Hz. Compare
time-only against time-plus-frequency features. The selected acceleration cutoff
is 5 Hz, so the higher bands will be attenuated; use compatible passbands and avoid interpreting attenuated energy as
an independent signal advantage. Normalize spectral quantities consistently.

| Model | Initial search | Notes |
| --- | --- | --- |
| DummyClassifier | Most-frequent baseline | Establish a meaningful reference score. |
| KNN | `n_neighbors`: 3, 5, 7; `weights`: uniform, distance | StandardScaler inside the CV pipeline; cap k at fold training size. |
| Decision tree | `max_depth`: 3, 5, None; `min_samples_leaf`: 2, 5 | Interpretable course baseline. |
| Random forest | 200 trees; `max_depth`: 5, None; `min_samples_leaf`: 1, 3 | Capture nonlinear feature combinations; fixed random seed. |

Use scikit-learn Pipelines and GridSearchCV with the explicit group-aware fold
indices. Rank configurations by development macro-F1; include accuracy and
per-class recall. Keep the detector fixed for classifier comparisons. Use small
grids because independent recordings and participants, not the number of windows,
limit the strength of the evidence. Apply class weighting only if development
results justify it. Hyperparameter tuning is the relevant adaptation step here;
tree/KNN models do not require pretrained-model fine-tuning.

A pretrained time-series encoder or small 1D CNN is a stretch experiment after
the full baseline works. Verify sensor compatibility, licensing, installation,
and input requirements before selecting one. Compare frozen embeddings first;
fine-tuning on this small collection risks overfitting. It is optional for the
rubric and should not delay evaluated counting results.

#### 6. Evaluation and experiments

Report classification and detection separately, then report the combined system.

| Question | Metrics / evidence |
| --- | --- |
| Given a true shot, which class? | Accuracy, macro-F1, per-class precision/recall/F1/support; confusion matrix with counts and row percentages. |
| Did the system find each shot once? | Event precision/recall/F1 using one-to-one matching of predicted/reference anchors within a predeclared tolerance, initially ±0.5 s. Unmatched predictions are false positives; unmatched references are misses. |
| Did it find the right shot type? | Class-aware event precision/recall/F1; a wrong class creates a false positive for the predicted class and a miss for the true class. |
| Are counts correct? | Per-recording and per-class predicted versus true counts; signed error, absolute error, count MAE, and exact-count recording rate. |
| Which sensors/features help? | Development ablations: accel only, gyro only, both; time-only versus time+frequency; raw versus selected smoothing. |

Define MAE as the mean of `abs(predicted_count - true_count)` across recordings;
report class-specific MAE separately. Aggregate counts can hide canceling misses
and duplicates, so include event matching. Annotated event times are necessary
for event precision/recall; if only exact counts are available, report count error
and explicitly leave event metrics unavailable.

Run the dummy baseline and three classifiers with both sensors first. Then compare
the selected model's sensor and feature variants on the same development folds.
Predeclare any final test comparisons before unsealing the holdout; do not select
the winning sensor subset or feature set from test scores. Use permutation
importance on development validation data for interpretation if time permits.

Export `model_comparison.csv`, `classification_report.csv`, `event_metrics.csv`,
`counts_by_recording.csv`, plots, split manifest, model, and configuration to
`artifacts/`. Save software versions, seeds, data hashes, feature names, thresholds,
and the definition of each reported metric. Small participant counts limit claims
about performance on new people, even if shot-level accuracy is high.

### Implementation order and finish criteria

Loading and preprocessing are implemented; the remaining modules are planned:

```text
src/basketball_shots/
  io.py             # CSV loading and validation (implemented)
  preprocessing.py  # Reading, synchronization, resampling, selected filters (implemented)
  counting.py       # Class-specific magnitude-based find_peaks routines (implemented)
  segmentation.py   # Candidate detection, event/sliding windows, deduplication
  features.py       # Time/frequency features
  train.py          # Group-aware CV, small grids, model export
  evaluate.py       # Classification, event matching, count metrics
  predict.py        # Full recording → events and counts; no class from filename
scripts/
  prepare_data.py   # Implemented
  process_data.py   # Implemented: raw CSVs → smoothed CSVs and processing manifest
  count_shots.py    # Implemented: print accel/gyro counts for every session
  plot_recording.py # Planned annotation and QA plots
configs/
  baseline.yaml
annotations/
  recordings.csv
  events.csv
  splits.csv
```

Use NumPy, pandas, SciPy, scikit-learn, matplotlib, PyYAML, and joblib for the
baseline. Pin the versions actually used when the environment is established.
Notebooks may explore data and assemble figures; reusable processing and inference
belong in Python modules so training and prediction share the same transforms.

Priority sequence for the presentation tomorrow:

1. Verify labels/counts, annotate events/background, choose and freeze the split.
2. Plot development signals; implement synchronized loading and one filter.
3. Build annotated-shot windows, simple time features, and the three classifiers.
4. Implement event detection/rejection, deduplication, and full-recording counting.
5. Freeze the selected pipeline; evaluate the holdout once and export evidence.
6. Assemble slides and a reproducible demo using a held-out CSV.

Stretch work: extra windows/filter settings, frequency features, sensor ablations,
feature importance, and a pretrained encoder. Prioritize the ablations over a
complex model if time is short, since the rubric explicitly asks about sensors
and features. No numeric accuracy target is promised before evaluation.

The minimum complete result is one command that reads an unlabeled recording's
sensor streams and outputs event timestamps, predicted types, and total/per-type
counts, plus held-out classification/counting results and a documented split.
Prediction must not use the filename's class or the known number of shots.
Meaningful implementation checks should cover timestamp alignment, no group
overlap across splits, one-to-one event matching, and duplicate-count prevention.

## Eight-minute presentation mapped to the rubric

| Time | Rubric section | Evidence to prepare |
| --- | --- | --- |
| 0:00–0:30 | Problem overview & pipeline | Task definition, bicep phone placement, pipeline diagram. |
| 0:30–2:00 | Data collection & processing | Verified participants and shots per participant/class; comparable raw traces for three classes; filtered overlay and window/event illustration. |
| 2:00–4:00 | Technical implementation | Sensor channels, key features, group split diagram, model grids and selection protocol. |
| 4:00–7:00 | Results & analysis | CV model comparison; held-out confusion matrix and precision/recall; true/predicted counts; sensor/feature comparisons if completed; one error case. |
| 7:00–8:00 | Conclusions | Main findings supported by results; segmentation challenges; small dataset and phone placement limitations; next experiment. |
| 8:00–10:00 | Q&A | Backup slide with parameters, class supports, and event/count definitions. |

Answer likely questions with evidence: why grouping prevents leakage, why a shot
can create multiple peaks, how background is handled, how attempts differ from
made baskets, and why new-player performance may differ from within-player results.

## Method references

- [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html): keep dependent observations in the same split.
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): learn preprocessing only from training data and use pipelines.
- [SciPy sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html): offline forward-backward filtering with second-order sections.
