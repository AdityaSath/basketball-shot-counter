# Counting shot candidates with find_peaks

From the repository directory:

```sh
.venv/bin/python scripts/count_shots.py          # counts per recording
.venv/bin/python scripts/compare_counts.py       # old per-type settings vs. new shared settings
.venv/bin/python scripts/plot_recordings.py      # one PNG per recording in plots/
```

`count_shots.py` reads `data/smoothed/*.csv` and prints `accel_count` and
`gyro_count` for every recording, including unlabeled ones. It writes nothing.

## One routine for every shot type

Detection only answers "is this a shot?". The shot type (layup, free throw,
three-pointer) is the classifier's job afterwards, so detection cannot depend
on it. This is also what a real-time pipeline needs: find the shot, then classify.
All settings are literal values in `find_shot_peaks()` in
`src/basketball_shots/counting.py`:

| Sensor | Height | Distance (samples) | Prominence | Width (samples) |
| --- | --- | --- | --- | --- |
| Accel | 12 | 200 (2.0 s) | 10 | 10 (0.1 s) |
| Gyro | 5 | 200 (2.0 s) | 5 | none |

- **Height:** minimum spike size. Accel 12 sits just below the weakest real layup (~12.8).
- **Distance:** minimum gap between two shots. 2 s, because consecutive layups
  were as close as ~2.2 s. It also merges dribbles/gather steps into the shot
  that follows, keeping the tallest spike.
- **Prominence:** how far the spike stands above its surroundings.
- **Width:** half-height width. Every accel shot spike measured 14-26 samples
  wide, so width 10 rejects narrow blips with margin. Gyro gets no width rule:
  some players' gyro shot spikes are only ~10 samples wide, and width >= 12
  removed real shots (e.g. Jayant's free throws dropped to 0).

## Main count: gyro-duration and arm-angle checks

`count_recording()` returns `shots`: accel peaks kept only if (1) the gyro
magnitude stays above 3 for at least **0.4 s** within +-1 s of the peak
(`confirm_shots()`), and (2) the arm is raised at least **60 deg** above its usual
position within +-0.2 s (`confirm_arm_raise()`, when `arm_angle_deg` is present).
Both are applied by `final_shots()`; constants are at the top of `counting.py`.
These values give the lowest error against the true 10 shots per recording; see
[development process](development-process.md), section 8. The original 0.3 s gyro
rule is described below for history. Shooting rotates
the arm for a sustained stretch; dribbles, gathers and flicks are brief.

| Measured around each accel peak | Gyro active time (> 3) |
| --- | --- |
| 105 real-looking shots | 0.36-1.30 s (median 0.87 s) |
| Jayant free-throw bump at ~8 s | 0.15 s |

A plain "is there any gyro spike within 0.5 s?" rule was tried first and changed
nothing: every accel peak, including the false bump, had one. Caveat: the 0.3 s
cutoff is based on a single known false positive; dribble-only recordings are
needed to confirm it generalizes.

## How the values were chosen

A grid sweep over height, prominence, distance (150-225), width (none, 6-14)
and wlen (none, 100-300) - 1920 combinations per sensor - on the 10
filename-labeled recordings. Each combination was scored against the reported
~10 shots per recording and against a visual read of the plots (Aditya layups
12, Aditya threes 12, Jayant threes 11). These references are **not verified
ground truth**.

- Accel: 234 combinations tie for best, so it is not sensitive to fine tuning.
  Width and wlen made no difference on this data.
- Gyro: the single best combination used width 10, right next to the width-12
  cliff, so the slightly worse but more robust no-width setting was kept.
- Distances below 200 double-count shots; above 200 drop real layups.

## Results (before = old per-type settings routed by filename)

| Recording | Accel before | Accel after | Gyro before | Gyro after | Confirmed shots |
| --- | --- | --- | --- | --- | --- |
| Aditya layups | 12 | 12 | 13 | 11 | 12 |
| Aditya free throws | 10 | 10 | 10 | 10 | 10 |
| Aditya layups p2 | 10 | 10 | 10 | 10 | 10 |
| Aditya threes | 12 | 12 | 12 | 13 | 12 |
| Jayant threes | 11 | 11 | 11 | 12 | 11 |
| Jayant free throws | 10 | 11 | 11 | 10 | 10 |
| Jayant layups | 10 | 10 | 10 | 10 | 10 |
| Neal threes | 10 | 10 | 10 | 10 | 10 |
| Neal free throws | 10 | 10 | 10 | 11 | 10 |
| Neal layups | 10 | 10 | 11 | 11 | 10 |
| Unlabeled 22-01-36 | N/A | 11 | N/A | 11 | 11 |
| Unlabeled 22-03-18 | N/A | 10 | N/A | 10 | 10 |

The accel-only extra in Jayant's free throws (a 16-high bump at ~8 s) is
removed by the gyro-duration check. The remaining differences from 10 (Aditya
layups/threes 12, Jayant threes 11) look like real, clean shot spikes in the
plots; confirm the true counts before treating them as errors.

## Limits

These are hand-checked heuristics, not validated settings. Record true shot
counts (or annotate shot times) before claiming accuracy, and keep a held-out
player for final evaluation.

## Usage notes

```sh
.venv/bin/python scripts/count_shots.py --recording neal_3-2026-12-11_21-53-05 --show-peaks
```

`--recording` may be repeated; `--include-edges` counts the flagged edge samples.
`count_recording(path)` and `detect_peaks(frame, column)` return sample indices,
timestamps, heights and prominences, which can anchor classifier windows.

Tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`

Uses [SciPy find_peaks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html).
