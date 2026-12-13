# Reading and cleaning sensor recordings

This stage produces comparable preprocessing variants for subsequent shot
segmentation. It does not identify shot events, assign labels, or fit a model.
Both unlabeled recordings can be processed without guessing their classes.

The team selected **5 Hz low-pass Butterworth for accelerometer data**, using a
fourth-order design and offline forward/backward application. The gyro choice is
still under review; its 10 Hz Butterworth export remains a comparison candidate.

## Running it

The project virtual environment is already set up. From the repository directory:

```sh
.venv/bin/python scripts/process_data.py
```

To recreate the environment on another machine with a compatible Python version:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/process_data.py
```

An example for one recording and one smoother (the unsmoothed baseline is always
included):

```sh
.venv/bin/python scripts/process_data.py \
  --recording Aditya_Layups_10-2026-12-11_21-40-21 \
  --methods butterworth --accel-cutoff 5 --gyro-cutoff 10 \
  --output-dir data/processed_example \
  --report-dir artifacts/preprocessing_example
```

Available controls include `--sample-rate`, `--accel-cutoff`, `--gyro-cutoff`
(`--cutoff` is an alias for the gyro cutoff), `--average-window`,
`--median-window`, `--savgol-window`, `--max-gap`, `--plot-start`,
`--plot-duration`, and `--no-plots`. Window arguments use seconds. Default plots
show a detail from 5 to 15 seconds after the common sensor start; this is a fixed
time interval, not a selection of known shots.

Generated variants/reports are replaced on reruns at the same destination. Use
separate output/report directories for different experiments so their settings
and reports stay together. Raw input directories are protected from output writes.

## What the loader does

1. Read `Accelerometer.csv` and `Gyroscope.csv` for each recording. Select `x`,
   `y`, and `z` by name because the files list axes in `z,y,x` order.
2. Use `seconds_elapsed` as the clock and preserve its original origin. Do not
   convert large epoch timestamp integers to floating point.
3. Reject missing/nonfinite values, duplicate or decreasing timestamps, fewer
   than 32 samples, and gaps larger than 50 ms. These errors require review or
   explicit splitting; they are not silently repaired. Smaller gaps/jitter are
   regularized by interpolation and reported through timing statistics.
4. Restrict output to the overlap of the two sensors and interpolate each axis
   onto a common 100 Hz grid. Output length may differ from the input lengths.
5. Before downsampling, regularize the source timing and apply a fixed sixth-order
   anti-alias low-pass filter at 45% of the target rate. This is distinct from the
   experimental smoother. Report whether it was applied for each stream.
6. Apply each experimental filter independently to the six axes, then calculate
   accelerometer and gyroscope magnitudes from those filtered axes.

Original units are retained. Neither physical units nor gravity-removal semantics
have been confirmed from the app. A separate Gravity stream exists and initial
stationary-looking acceleration values are small; subtracting gravity without
confirmation could corrupt the signals. Gravity, Orientation, and uncalibrated
streams remain available as original exports but are not used in this first stage.

## Methods to compare

At 100 Hz, all local windows are rounded to an odd sample count (minimum three).
These are alternative variants, not filters stacked on top of each other.

| Output name | Default settings | Purpose and tradeoff |
| --- | --- | --- |
| `none` | Alignment/resampling only, plus anti-alias filtering if downsampling | Reference for measuring how much each smoother changes the data. It is not a copy of the original irregular samples. |
| `moving_average` | Centered 11-sample window, approximately 110 ms | Simple course baseline. Reduces rapid fluctuations but can flatten short peaks. |
| `median` | Centered 5-sample window, approximately 50 ms | Candidate for isolated spikes. Can also remove genuine brief impacts and distort shapes. |
| `savgol` | 11 samples, degree-three local polynomial | Candidate when retaining local peak shape is valuable. Can retain more rapid fluctuations or overshoot. |
| `butterworth` | Fourth-order low-pass: 5 Hz accel selected; 10 Hz gyro candidate; second-order sections, forward/backward application | Accel setting selected by the team. Attenuates rapid components, including potentially useful shot motion. |

The implementation uses SciPy's [Savitzky–Golay filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html),
[median filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html),
[Butterworth design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html),
and [forward-backward filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html).
Forward/backward filtering squares the single-pass magnitude response: each
design cutoff has approximately −6 dB overall gain, rather than the single-pass
−3 dB. It avoids a directional phase delay but uses future samples. Centered
moving/median windows and Savitzky–Golay filtering also use future samples here.
These exports support offline analysis; a streaming implementation needs a
separately evaluated causal filter and explicit latency.

High-pass or band-pass filtering is deferred until gravity/drift is understood;
it could remove useful slow posture changes. A notch filter should only be added
if spectral inspection reveals a persistent interference frequency. Kalman or
sensor-fusion filtering needs a motion/measurement model and is unnecessary for
this first controlled comparison.

## Output files

```text
data/processed/
  none/<recording-id>.csv
  moving_average/<recording-id>.csv
  median/<recording-id>.csv
  savgol/<recording-id>.csv
  butterworth/<recording-id>.csv
artifacts/preprocessing/
  quality_report.json
  filter_comparison.csv
  <recording-id>.png
```

Each CSV contains:

```text
seconds_elapsed,
accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z,
accel_magnitude,gyro_magnitude,edge_affected
```

`edge_affected` flags the first/last 0.5 seconds for review. It is a conservative
review convention, not a mathematical guarantee that every filter transient ends
there. Avoid using edge windows for shot modeling without checking their context.
Filtering is performed separately per recording, never across file boundaries.

`quality_report.json` records configuration, package versions, source SHA-256
hashes, sampling intervals, axis statistics, shared spans, trimming, and
anti-alias decisions. `filter_comparison.csv` gives per-recording, per-method,
per-sensor diagnostics on the interior samples:

- **RMS change:** size of the difference from the aligned unsmoothed axes.
- **Roughness ratio:** RMS adjacent-sample difference after/before filtering.
- **Peak magnitude ratio:** largest interior magnitude after/before filtering.
  This is a global peak diagnostic, not preservation of every annotated shot.
- **Power fraction above 15 Hz:** proportion of summed axis Welch spectral power
  above a fixed diagnostic threshold; not an estimate of the noise fraction.

Less roughness or high-frequency power does not establish better shot detection.
Actual motion may occupy those frequencies. Select the filter/window/cutoff using
annotated development shots, detection recall, duplicate counts, and classifier
performance. Freeze the participant split before using signal comparisons to
tune these choices. The 5 Hz accelerometer setting is a team decision; the
remaining variants are candidates, not validated winners. No class labels are used during preprocessing.

To view original gyroscope samples for the three named shot classes:

```sh
.venv/bin/python scripts/plot_raw_gyroscope.py
```

This reads `Gyroscope.csv` directly and creates one magnitude graph per class
for the full recording and a motion close-up under
`artifacts/preprocessing/raw_gyroscope/`. It performs no filtering, resampling,
or interpolation. Magnitude is calculated directly from the exported x/y/z
samples. Graphs share a magnitude scale; close-ups are not verified shot windows.

## Verification

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Synthetic checks cover reversed input-axis order, invalid data, asynchronous
sensor alignment, constant-axis preservation without mixing axes, correct
magnitudes, low-frequency preservation/high-frequency attenuation, and anti-alias
behavior when downsampling. Processing the actual recordings is an additional
integration check; it does not measure shot classification accuracy.
