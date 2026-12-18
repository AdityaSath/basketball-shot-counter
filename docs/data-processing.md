# Data reading and filtering

The selected offline filters are **fourth-order Butterworth low-pass**, with a
**5 Hz accelerometer cutoff** and **10 Hz gyroscope cutoff**.
The main signal channels are **`accel_magnitude` and `gyro_magnitude`**.
Magnitudes are calculated from the original axes before any resampling or
smoothing. When `Gravity.csv` is present, an **`arm_angle_deg`** column is added:
degrees between the current gravity direction and the recording's median direction,
i.e. how far the upper arm is raised (see `src/basketball_shots/orientation.py`).
Time and the edge flag are metadata, not model features.
Median, moving-average and EMA smoothers are also available for comparison; see
[detection experiments](detection-experiments.md).

Run from the repository directory:

```sh
.venv-ml/bin/python scripts/process_data.py
```

For another dataset or output directory:

```sh
.venv-ml/bin/python scripts/process_data.py --data-dir /path/to/data
.venv-ml/bin/python scripts/process_data.py --output-dir /path/to/smoothed
```

The command reads every recording under `data/raw/` and creates exactly one
smoothed CSV per recording. Rerunning
replaces the matching smoothed CSVs and processing manifest; raw inputs are never
modified. Unlabeled recordings are processed without assigning shot types.

## Files and reusable functions

- `scripts/process_data.py`: main command; processes all recordings and saves CSVs.
- `src/basketball_shots/io.py`: reads axes by name and validates sensor CSVs.
- `src/basketball_shots/preprocessing.py`: synchronization and selected filters;
  `read_and_filter_recording(directory)` returns a smoothed pandas DataFrame and
  timing information for use by later segmentation/training code.
- `scripts/prepare_data.py`: optional extraction step for new ZIP recordings.
  Reads ZIPs at the data root, verifies existing extracted content, and updates
  `raw/inventory.csv`. ZIPs are removed only after extraction and inventory writing
  succeed. The extracted CSVs are the retained raw data; no archive copies remain.

```text
data/
  raw/
    inventory.csv
    <recording-id>/Accelerometer.csv
    <recording-id>/Gyroscope.csv
    <recording-id>/<other original exports>.csv
  smoothed/
    <recording-id>.csv
    manifest.json
```

Only raw and smoothed sensor data are retained. Exploratory filter variants,
comparison plots, and their plotting scripts have been removed.

## Processing steps

1. Read `seconds_elapsed`, `x`, `y`, and `z` explicitly by name; source columns
   list axes in `z,y,x` order. Large epoch timestamps are not converted to floats.
2. Reject missing/nonfinite values, duplicate/decreasing timestamps, fewer than
   32 input samples, or gaps larger than 50 ms. All selected inputs are validated
   and filtered before output files are changed.
3. Calculate `sqrt(x*x + y*y + z*z)` at each original sample, separately for the
   accelerometer and gyroscope. Raw axes are used only for this calculation.
4. Find the shared accelerometer/gyro time span and interpolate the **magnitudes**
   onto a **100 Hz grid**, keeping the original elapsed-time origin. Trim
   nonoverlapping ends. Anti-alias filtering, when needed before downsampling,
   also operates on the scalar magnitudes.
5. Apply **5 Hz acceleration / 10 Hz gyro Butterworth filters to the magnitudes**
   over the entire recording. Use SciPy second-order sections with
   forward/backward filtering (`sosfiltfilt`). No median or moving-average stage
   is stacked on top.
6. Flag the first and last 0.5 seconds with `edge_affected` for review, then save
   the magnitude channels, derived arm angle (when available), and timing metadata. Filtering a magnitude
   differs from taking the magnitude of filtered axes; this pipeline uses the
   former throughout.

Each smoothed CSV contains:

```text
seconds_elapsed,accel_magnitude,gyro_magnitude,edge_affected,arm_angle_deg
```

`manifest.json` records the selected settings, package versions, source hashes,
sample counts, timing statistics, stream trimming, and anti-alias decisions.
Its `model_input_columns` lists the two magnitude channels and `arm_angle_deg`
when available. The manifest includes the source hash of `Gravity.csv` when the
arm angle is derived. The classifier uses features derived from these three signals.
The edge flag is a review convention, not a guarantee about transient duration.

These are offline filters that use future samples. Order 4 describes the
single-pass design; forward/backward application doubles the effective order and
squares its magnitude response. Source units are preserved. Gravity subtraction
is deferred until the app's export semantics are confirmed. The additional raw
Gravity, Orientation, and uncalibrated streams remain intact.

## Setup and verification

The current virtual environment is already configured. To recreate it with a
compatible Python version (the pinned ML environment was tested with Python 3.11.5):

```sh
python3.11 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements.txt
PYTHONPATH=src .venv-ml/bin/python -m unittest discover -s tests -v
```

Checks cover input validation, reversed axis order, asynchronous alignment,
constant-signal preservation, low-pass response, independent sensor cutoffs,
anti-aliasing, and reading/filtering a complete recording without changing inputs.
A rotating-vector regression check verifies magnitude is computed before either
resampling or filtering; the exported schema excludes individual axes.
