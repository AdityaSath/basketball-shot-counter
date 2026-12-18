# How the shot counter was developed

This document records the full process behind the shot counter: what we tried,
what we measured, what we kept, and why. Detailed method notes live in the linked
docs; this is the story that connects them.

- [Data processing](data-processing.md): reading, aligning and smoothing the sensors
- [Counting](counting.md): the current counter and its settings
- [Detection experiments](detection-experiments.md): arm angle, DTW, combined signal, smoothing

## 1. Goal and setup

Detect each basketball shot in phone sensor recordings, classify it as a **layup**,
**free throw** or **three-pointer**, and count shots by type.

- Phone strapped to the side of the shooting-arm bicep, recording with Sensor Logger
  at about 100 Hz (accelerometer, gyroscope, gravity, orientation).
- Pipeline order: **detect a shot first, then classify it.** This is also what a
  real-time version needs: you cannot know the shot type before finding the shot.
- Rule for every decision: **it must generalize to a new player.** No per-player or
  per-recording tuning.

## 2. Data

12 recordings from 3 players (Aditya, Jayant, Neal), about 10 shots each.

| Shot type | Recordings |
| --- | --- |
| Layup | Aditya, Aditya (part 2), Jayant, Neal |
| Free throw | Aditya, Jayant, Neal, 17:01 recording |
| Three-pointer | Aditya, Jayant, Neal, 17:03 recording |

Two recordings (`2026-12-11_22-01-36`, `2026-12-11_22-03-18`) had no name. We
identified them from the phone's recording list: filenames are in UTC, five hours
ahead of the phone's 17:01 and 17:03, and the lengths match (58.1 s and 78 s). The
17:01 one is free throws and the 17:03 one is three-pointers. Their player is still
unknown. All labels are in `data/labels/recording_labels.csv`.

**Known gaps in the data**

- No exact shot counts or shot times were recorded ("about 10" is reported, not verified).
- Players dribbled between shots, and we did not note when, so dribbles and shots
  cannot be separated with certainty from notes alone.
- The `Annotation.csv` files are empty.

## 3. Preprocessing

1. Compute the magnitude `sqrt(x² + y² + z²)` of the accelerometer and gyroscope at
   each original sample (so phone orientation does not matter).
2. Align both on a shared 100 Hz time grid.
3. Smooth with a 4th-order Butterworth low-pass filter: **5 Hz** for the
   accelerometer, **10 Hz** for the gyroscope.
4. Flag the first and last 0.5 s (filter edge effects) so counting ignores them.
5. **Added later (Step 7):** arm angle from the gravity vector.

Output: one CSV per recording in `data/smoothed/`.

### Average magnitudes by shot type

Computed on the smoothed data, edges excluded. "At shots" = value at the
moments the counter marked as shots.

| Shot type | Accel avg | Gyro avg | Accel at shots | Gyro at shots |
| --- | --- | --- | --- | --- |
| Free throw | 3.01 | 1.54 | 28.79 | 4.66 |
| Layup | 3.19 | 1.88 | 18.90 | 3.17 |
| Three-pointer | 4.07 | 1.63 | 35.71 | 7.42 |

Whole-recording averages barely differ (they are dominated by pauses), but values
**at the shot** clearly separate the types: three-pointers are the hardest arm
motion, layups the softest. Players differ about as much as shot types do (Jayant's
three-pointers reach 43, Aditya's 31), which is why testing on a held-out player matters.

## 4. Version 1: a separate counter for each shot type

The first counter used SciPy `find_peaks` with **different hand-picked settings per
shot type** (higher thresholds and longer gaps for set shots), chosen from the
filename. Results: counts of 10 to 13 per recording.

**Problem:** it needs the shot type before counting, but the type should come from
the classifier, which runs after detection. It cannot work in real time.

## 5. Looking at the data

We plotted every recording with the counted peaks marked. Findings:

- Accelerometer shot spikes are tall, sharp and clearly separated. The accelerometer
  is the reliable sensor.
- The gyroscope is noisier and caused most of the extra counts.
- Some "overcounts" look real: Aditya's layups and three-pointers show 12 clean,
  evenly spaced spikes. The real count may be 12, not 10.
- Clusters of small spikes around each shot are dribbles and the gather before
  the shot.

## 6. Version 2: one shared counter and a gyro-duration check

### 6a. One setting for all shot types

We measured every spike in all recordings:

- Real shot spikes: height 13-53; **width 0.14-0.26 s** (very consistent).
- Other spikes: up to height 27 (mostly right next to shots); width varies a lot.
- Layups can be as close as **2.2 s** apart.

We then swept 1,920 combinations of height, prominence, minimum gap, width and
`wlen` for each sensor.

| Setting | Accel | Gyro | Why |
| --- | --- | --- | --- |
| Height | 12 | 5 | Just below the weakest real layup |
| Minimum gap | 2 s | 2 s | Shorter double-counts; longer drops real layups |
| Prominence | 10 | 5 | Spike must stand out from its surroundings |
| Width | 0.1 s | none | Safe margin under real shot widths; gyro width >= 0.12 s erased Jayant's shots |

Result: about as accurate as version 1 (total distance from 10: accel 5 → 6), with
no shot type needed. One new error: a small spike in Jayant's free throws at ~8 s.

### 6b. Using the gyroscope to confirm shots

- **"Both sensors must spike together" did nothing.** Every accelerometer spike,
  including the false one, had a gyroscope spike within 0.5 s.
- **How long the arm rotates did work.** Shooting and dribbling move the arm
  differently: a shot is a sustained rotation, a flick is brief. Time the gyro stays
  above 3 in the ±1 s around the spike:

| | Gyro active time |
| --- | --- |
| All 105 real-looking shots | 0.36-1.30 s |
| Jayant's false spike | 0.15 s |

Rule: keep an accelerometer peak only if the gyro is active for **at least 0.3 s**
around it. This removed the false spike and gave the best result so far (total
distance from 10 = 5). It became the default counter.

## 7. Version 3 experiments

Four ideas were tested against the version 2 counter. Any threshold set from data
was checked with **leave-one-player-out**: pick it using two players, score it on
the third. That number shows whether an idea generalizes to a new player.

| Idea | Result |
| --- | --- |
| **Arm angle** (from gravity): a shot raises the arm, dribbling does not | **Works.** Shots: arm raised 80-150°. Dribbles and retrieval: 10-60°. Any cutoff from 50° to 70° gives the best result. Ties the version 2 counter and is an independent check. |
| **Combined signal** (`accel/25 + gyro/8`) | **Worse.** Layups are weak in both sensors, so the sum misses them (Aditya layups p2: 6 instead of 10). |
| **DTW shape matching** against an average shot shape | **Does not help.** Shot shape differs by player, and the false spike's shape matches the template better than many real shots. |
| **Smoothing:** median, moving average, EMA vs. Butterworth | **Keep Butterworth.** Moving average and EMA are close. EMA works only without the width rule (its peaks are narrower), and it is the only real-time option. Median flattens layup peaks and loses shots. |

| Variant | Error (10 recordings) | Held-out player | 2 new recordings |
| --- | --- | --- | --- |
| Accel + gyro duration + arm angle | 5 | 5 | 1 |
| Version 2 (accel + gyro duration) | 5 | 5 | 1 |
| Moving average / EMA smoothing | 5 | 6 | 1 |
| DTW | 6 | 7 | 1 |
| Median smoothing | 7 | 12 | 1 |
| Combined signal | 8 | 16 | 1 |

The two screenshot-labeled recordings were never used for tuning. Version 1's
per-type settings counted 9 and 9 on them; the shared counter counts 11 and 10.
The 17:01 recording shows 11 clean spikes, each with the arm above 100°, so it
probably really has 11 shots.

A bug was found during testing: the DTW window skipped the peak sample itself when
downsampling. Fixing it improved DTW's held-out error from 14 to 7 (still not useful).

**Recommendation:** make accel peaks + gyro duration + arm angle (60°) the default.

## 8. Large searches and the final choice

**The team confirmed that every recording had exactly 10 shots.** From here, 10 is
ground truth, not just a target, so the goal became minimizing |count - 10|.

**Full configuration search** (`scripts/search_configs.py`, `results/config_search.csv`):
every combination of smoothing (Butterworth / EMA / moving average), height,
prominence, minimum gap, width, gyro level, gyro minimum time and arm-angle cutoff,
272,160 configurations in total.

| | Total error (12 recordings) | Held-out player |
| --- | --- | --- |
| Version 2 counter (gyro 0.3 s, no arm) | 6 | ~5-7 |
| **Lowest-error configuration** | **5** | - |
| Picking freely among all 272,160 | - | 14.24 |

- No configuration gets below 5; 604 tie at 5.
- Choosing freely from that many options generalizes badly (held-out error 14.24):
  the search fits two players and fails on the third. So among the 604 ties we took
  the one **closest to the existing counter** (one setting changed), not an arbitrary one.

**Smoothing search** (`scripts/search_smoothing.py`, `results/smoothing_search.csv`):
each smoother's own settings, with the detector re-tuned for each.

| Method | Best setting | Held-out error |
| --- | --- | --- |
| EMA | accel alpha 0.5 | 6.06 |
| Moving average | accel 9 samples | 6.09 |
| Butterworth | accel 6 Hz | 6.45 |
| Butterworth (current) | 5 Hz / 10 Hz | 7.0 |
| Median | accel 7 samples | 8.50 |

Differences are about one shot over ten recordings, within noise for 3 players, and
the gyro smoothing setting made no difference. Real time is not a priority, so
Butterworth was kept (it is also part of the lowest-error configuration).

**Final counter (now the default in `count_recording`):**

| Step | Rule |
| --- | --- |
| Smoothing | Butterworth, accel 5 Hz, gyro 10 Hz |
| Find spikes | accel `find_peaks`: height 12, prominence 10, gap 2 s, width 0.1 s |
| Gyro check | gyro above 3 for at least **0.4 s** (was 0.3 s) within ±1 s |
| Arm check | arm raised at least **60°** within ±0.2 s |

Changing 0.3 s to 0.4 s removed the weakest spike at the start of Aditya's layups
(0.36 s of rotation, smallest spike in the recording).

**Remaining error (5).** Aditya threes 12, Aditya layups 11, Jayant threes 11 and the
17:01 free throws 11. Every extra spike looks exactly like a real shot on every
measure (spike size, gyro rotation time, arm raise of 85-120°, shape). If the true
count is 10, these were probably full shooting motions that were not counted as shots
(a warm-up shot, a pump fake, a retake). In the 17:01 recording the last three spikes
are only 2.3-2.7 s apart, faster than normal free throws (~4-5 s). Removing them would
need information the sensors do not have, such as video or annotations.

## 9. Count history per recording

True count: 10 in every recording.

| Recording | V1 accel (per type) | V2 accel only | V2 confirmed | V3 + arm angle | **Final** |
| --- | --- | --- | --- | --- | --- |
| Aditya layups | 12 | 12 | 12 | 12 | **11** |
| Aditya layups p2 | 10 | 10 | 10 | 10 | 10 |
| Aditya free throws | 10 | 10 | 10 | 10 | 10 |
| Aditya threes | 12 | 12 | 12 | 12 | 12 |
| Jayant layups | 10 | 10 | 10 | 10 | 10 |
| Jayant free throws | 10 | 11 | 10 | 10 | 10 |
| Jayant threes | 11 | 11 | 11 | 11 | 11 |
| Neal layups | 10 | 10 | 10 | 10 | 10 |
| Neal free throws | 10 | 10 | 10 | 10 | 10 |
| Neal threes | 10 | 10 | 10 | 10 | 10 |
| 17:01 (free throws) | 9 | 11 | 11 | 11 | 11 |
| 17:03 (threes) | 9 | 10 | 10 | 10 | 10 |
| **Total error** | **7** | **7** | **6** | **6** | **5** |

## 10. Lessons

1. **Look at the plots before tuning.** Several "errors" turned out to be likely real shots.
2. **Detection and classification must be separate** for real time and for honest evaluation.
3. **The accelerometer finds shots; the gyroscope and arm angle confirm them.**
   Checks that measure different things (rotation time, arm raise) beat combining
   or reshaping one signal.
4. **Height alone cannot separate shots from other motion** across players: layups
   (~13-15) are as small as some non-shot spikes.
5. **Without ground truth, every number is provisional.** Once the team confirmed
   10 shots per recording, the target became the truth.
6. **Searching more configurations does not mean better.** 272,160 options fit the
   training players and generalized 3x worse than the simple counter.

## 11. Open items

1. Record shot times (Sensor Logger's annotation button, or video) so the extra
   shooting motions can be identified.
2. Record dribble-only and shots-only sessions to test the gyro and arm checks on many
   real dribbles. The current evidence against false spikes rests on one example.
3. Find out what the extra motions were in Aditya threes, Aditya layups, Jayant
   threes and the 17:01 recording (warm-up shot? pump fake? retake?).
4. Resolved: the two iPhone 18 Pro recordings belong to Aditya and have verified shot-type labels.
5. Completed: the shot-type classifier is described in the classification section below.

## 12. Reproduce everything

```sh
.venv/bin/python scripts/process_data.py           # smoothed data + arm angle
.venv/bin/python scripts/count_shots.py            # current counts
.venv/bin/python scripts/compare_counts.py         # version 1 vs. version 2
.venv/bin/python scripts/experiment_detection.py   # version 3 experiments, results/, plots_experiments/
.venv/bin/python scripts/search_configs.py         # 272,160-configuration search
.venv/bin/python scripts/search_smoothing.py       # smoothing settings search
.venv/bin/python scripts/plot_recordings.py        # plots/<shot_type>/
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

| Folder | Contents |
| --- | --- |
| `plots/<shot_type>/` | Final counter: accel and gyro, counted and rejected peaks |
| `plots_experiments/<shot_type>/` | Recommended variant, with an arm-angle panel |
| `plots_experiments/*.png` | Arm angle histogram, DTW template, smoothing comparison |
| `results/` | Summary and per-recording counts for every variant |


## 13. Classification

The final ML pipeline is documented in [ml/PROCESS.md](../ml/PROCESS.md), with the
[executed notebook](../ml/shot_classification.ipynb) presenting all experimental results.
Stage 5 sensor comparisons were approved for inclusion in the final project on December 17.

- **Segmentation:** 125 confirmed peaks yield windows of 250 samples (1.5 s before
  and 1 s after the peak) from the three signals sampled at 100 Hz. The recording labels
  give 41 layup, 41 free-throw and 43 three-pointer windows; the true count is 40 per class.
- **Feature engineering:** 108 statistics, shape, phase, frequency, shot-specific and
  cross-signal features. `SelectKBest(f_classif)` is fit inside training-fold pipelines;
  `StandardScaler` is used for KNN. Identical acceleration maxima and related energy/RMS
  measurements are retained and can be selected together.
- **Evaluation:** grouped nested CV holds out an entire player in each of three outer
  folds, with the other two players serving as the inner training/validation groups.
  The second experiment uses five-fold stratified windows for both levels. Scores are
  outer-fold means. Random Forest has the highest grouped macro F1 among the tuned
  full-feature classifiers. KNN has the highest stratified score and the largest drop
  on new players.

| Model (108 features) | Held-out-player accuracy | Held-out-player macro F1 | Stratified accuracy | Stratified macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Decision tree | 75.8% | 0.739 | 91.2% | 0.908 |
| KNN | 63.2% | 0.607 | 94.4% | 0.942 |
| Random Forest | 79.2% | 0.780 | 92.0% | 0.916 |

**Sensor comparison.** Acceleration alone (35 features) achieved the highest mean
held-out-player accuracy (81.4%) and macro F1 (0.802). Stratified accuracy was 92.8%
and macro F1 0.927. The other signals remain part of the established detection pipeline.
Acceleration intensity is the most influential feature family. The differences between
acceleration alone and all signals are small relative to variation over the three players.

**Counting.** The final rule-based detector gives 125 attempts versus 120 actual,
absolute error 5, MAE 0.417 attempts per session, MAPE 4.17% and exact counts in 8/12
recordings. These are recording-level metrics because shot timestamps are unavailable.

**Raw-recording inference.** The held-out-player prediction script refits the RF
using inner-CV parameters from the relevant fold, then filters a raw recording,
finds and confirms peaks, extracts the windows, and outputs timestamps, class
predictions and counts. Decisions and performance are fully recorded in the process log.

**Limitations.** The counter was tuned on these same sessions; the five extra
windows inherit their recording's shot type. Three of four overlapping neighboring
window pairs cross outer folds under stratified CV. Player-grouped evaluation keeps
all same-player samples together. Only three players and one collection day limit
new-player evaluation; the subset ranking needs an independent evaluation. Aditya's
softer free throws account for a large proportion of the classification errors.

Reproduce the ML stages and tests using the [ML guide](../ml/README.md).
