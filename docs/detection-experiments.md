# Peak-detection experiments

```sh
.venv/bin/python scripts/process_data.py           # adds arm_angle_deg to data/smoothed/
.venv/bin/python scripts/experiment_detection.py   # runs everything below (~10 s)
```

Outputs: `results/detection_summary.csv`, `results/detection_experiments.csv`
(count per recording per variant), and `plots_experiments/`.

These experiments ran with the earlier 0.3 s gyro rule (pinned in the script so the
results reproduce). Outcome: the arm-angle check (60 deg) was adopted into the default
counter, together with a 0.4 s gyro rule; see
[development process](development-process.md), section 8.

## What was tested

| Idea | How it works | File |
| --- | --- | --- |
| Arm angle | Phone is on the upper arm, so the gravity direction shows where the arm points. Angle = degrees between the current gravity direction and the recording's usual (median) direction. A shot raises the arm; dribbling does not. Measuring from the usual direction means it works however the phone was strapped. | `orientation.py`, `confirm_arm_raise` |
| Combined signal | `accel/25 + gyro/8` (fixed typical shot heights), then `find_peaks`. A shot is strong in both (~2); single-sensor noise stays ~1. | `detect_combined` |
| DTW shape | Average shot shape (template) from other players' shots; each candidate window (+-0.75 s, divided by its own peak) is compared with DTW, which allows slight speed differences. | `dtw.py`, `confirm_shape_dtw` |
| Smoothing | Median (accel 15 / gyro 7 samples), moving average (9 / 5), EMA (alpha 0.3 / 0.5) vs. Butterworth (5 / 10 Hz). Height, prominence and width re-tuned for each. | `preprocessing.py` |

## How it was scored

There are no verified shot counts yet, so the target is the reported **10 shots
per recording** (not ground truth).

- **Dev error**: sum of |count - 10| over the 10 recordings with a known player.
- **Held-out-player error**: any threshold a variant tunes is picked on two players
  and scored on the third, for each of the three players. This is the number that
  says whether it **generalizes to a new player**.
- **New-2 error**: the two recordings labeled from the phone screenshot
  (17:01 free throw, 17:03 three-pointer). Never used for tuning; player unknown.

Ties between settings pick the middle option of the grid, to avoid grid edges.

## Results

| Variant | Dev error | Exactly 10 | Held-out-player error | New-2 error | Settings |
| --- | --- | --- | --- | --- | --- |
| **accel + gyro duration + arm angle** | 5 | 7/10 | **5** | 1 | min angle 60 deg |
| baseline (accel + gyro duration) | 5 | 7/10 | **5** | 1 | fixed |
| accel + arm angle | 5 | 7/10 | **5** | 1 | min angle 60 deg |
| smoothing: Butterworth (re-tuned) | 5 | 7/10 | 5 | 1 | height 12, prom 8, no width |
| smoothing: moving average | 5 | 7/10 | 6 | 1 | height 10, prom 12, width 5 |
| smoothing: EMA | 5 | 7/10 | 6 | 1 | height 14, prom 10, no width |
| accel + DTW shape | 6 | 6/10 | 7 | 1 | max DTW 0.2 |
| smoothing: median | 7 | 6/10 | 12 | 1 | height 10, prom 10, no width |
| combined accel+gyro signal | 8 | 6/10 | 16 | 1 | height 1.0, prom 0.8 |
| combined signal + arm angle | 8 | 6/10 | 18 | 1 | + min angle 40 deg |

The remaining dev error of 5 is the same in every top variant: Aditya layups 12,
Aditya threes 12, Jayant threes 11. In the plots these are clean, real-looking shot
spikes with the arm raised, so they are probably true counts; confirm them. The 17:01
free-throw recording counts 11 with every variant, and every one of those spikes has
the arm above 100 deg, so it probably really has 11 shots.

## Findings

**Arm angle: best new check.** At the moment of each counted shot the arm is 80-150
deg above its usual position; dribbles and ball retrieval sit around 10-60 deg
(`plots_experiments/arm_angle_shots_vs_other.png`). Any cutoff from 50 to 70 deg gives
the same best result; 80 starts dropping Jayant's real shots (his raise is the
smallest, ~80-85 deg). On its own it does the same job as the gyro-duration check
(both remove the Jayant free-throw bump), and the two checks are independent, so
using both makes the counter harder to fool. In the histogram, many grey "other
spikes" at 80-110 deg are the smaller wiggles of the same shot (wind-up and
follow-through), which the 2 s minimum gap already merges into one count.

**Smoothing: Butterworth stays.** Moving average and EMA are nearly as good once
re-tuned (held-out 6 vs. 5). EMA needed the width rule removed: it smooths less, so
peaks are narrower (~9 samples) and the width-10 rule rejected real shots. EMA is
the only causal (live-capable) option and works, which matters for real time.
Median flattens the top of short, sharp layup peaks
(`plots_experiments/smoothing_comparison.png`) and drops real layups.

**DTW: does not help with accelerometer shape alone.** Shot shape differs by player
(Neal's shots are up to 0.14 from a template built on the others, Aditya's at most
0.08), and the Jayant false bump scores 0.05, closer to the template than many real
shots (`plots_experiments/dtw_template.png`). What makes that bump "not a shot" is
not its acceleration shape. DTW on the arm-angle curve may work better.

**Combined signal: worse.** Layups are weak in both sensors, so the sum misses them
(Aditya layups p2: 6 instead of 10). Separate detection plus confirmation checks
works better than adding the signals.

## Recommendation

Make **accel peaks + gyro duration + arm angle (60 deg)** the default. It ties the
current counter on these recordings and adds an independent "arm raised" check, which
should matter most for new players and recordings with heavy dribbling. Then:

1. Record dribble-only sessions to test both checks on many real dribbles (the
   current evidence rests on one false spike).
2. Confirm true counts for Aditya layups/threes, Jayant threes and the 17:01 recording.
3. Use arm angle as a classifier feature too: it differs by shot type.

## Plots

`plots_experiments/<shot_type>/<recording>.png`: accel, gyro and arm angle for the
recommended variant (red = counted, black X = rejected, dashed = 60 deg cutoff).
`plots/<shot_type>/` keeps the current counter's plots for comparison.
