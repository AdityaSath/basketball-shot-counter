# Counting shot candidates with find_peaks

From the repository directory:

```sh
.venv/bin/python scripts/count_shots.py
```

The script reads the existing `data/smoothed/*.csv` files and prints one row per
collection session, including shot type, type source, duration, `accel_count`, and
`gyro_count`. The two sensors are counted independently using the routine for the
supplied shot type. It does not write output files or copy data.

For the current collection-session report, `data/raw/inventory.csv` provides
`class_hint` values inferred from filenames. These are development hints, not
classifier predictions. An explicit `--shot-type` overrides the hints. The two
unlabeled sessions show `N/A` counts until a type is supplied; there is no silent
fallback to another class's detector.

Only `accel_magnitude` and `gyro_magnitude` enter peak detection. Distance is
an integer literal written directly in `find_peaks`.
There is no automatic distance or threshold calculation. Leading/trailing edge
regions are cropped unless `--include-edges` is specified. Timestamps validate
the expected 100 Hz grid and identify peak times.

## Initial settings

| Shot type | Sensor | Height | Distance (samples) | Prominence |
| --- | --- | --- | --- | --- |
| Layup | Accel | 5 | 200 | 5 |
| Layup | Gyro | 3 | 200 | 1.5 |
| Free throw | Accel | 8 | 300 | 6 |
| Free throw | Gyro | 3 | 300 | 2 |
| Three-pointer | Accel | 10 | 350 | 8 |
| Three-pointer | Gyro | 4 | 350 | 2.5 |

Height is the minimum magnitude at a peak. Prominence describes how much a peak
stands above its surrounding baseline. Distance prevents counting several nearby
maxima as separate attempts. Magnitude thresholds use the sensor's unchanged
export units; accel and gyro thresholds are separate and not interchangeable.
At 100 Hz, distances of 200/300/350 samples represent 2/3/3.5 seconds. These are
initial hand-chosen candidates: allow closer layup attempts, and demand stronger,
more separated peaks for set shots. They have not been optimized or validated.
All three routines use SciPy's same `find_peaks` algorithm with different literal
parameters. Edit the calls directly in `src/basketball_shots/counting.py`:

```python
# Inside find_layup_peaks(), accelerometer branch:
find_peaks(values, height=5, distance=200, prominence=5)
# Inside find_free_throw_peaks(), accelerometer branch:
find_peaks(values, height=8, distance=300, prominence=6)
# Inside find_three_pointer_peaks(), accelerometer branch:
find_peaks(values, height=10, distance=350, prominence=8)
```

There is no settings object or parameter calculation. The call path is
`scripts/count_shots.py: main()` → `count_recording()` → `detect_peaks()` →
the selected `find_*_peaks()` routine → `scipy.signal.find_peaks()`.

These are class-specific initial heuristics, not fitted or validated optimal settings.
Each accepted peak is one estimated shot; dribbling/retrieval and multiple peaks
within a shot can cause errors, and the distance setting can suppress closely
spaced true shots. Within each type, every session uses the same parameters;
there is no tuning to a filename's expected shot count.
Compare predictions with independently verified event annotations before claiming
counting accuracy or tuning settings. Reserve held-out recordings for evaluation.

For a different input directory:

```sh
.venv/bin/python scripts/count_shots.py --input-dir data/smoothed
```

For one session with individual peak timestamps:

```sh
.venv/bin/python scripts/count_shots.py \
  --recording aditya_free_throws_10_-2026-12-11_21-41-43 \
  --show-peaks
```

To manually supply a type, including for an unlabeled session:

```sh
.venv/bin/python scripts/count_shots.py \
  --recording 2026-12-11_22-01-36 --shot-type layup
```

This command explicitly assumes layup; it does not establish that recording's
true label. Use `--label-file /path/to/labels.csv` for another
`recording_id,class_hint` lookup file without changing any sensor CSVs.

`--recording` may be repeated. `--show-peaks` prints accepted timestamps alongside
the count table for inspecting which motion events were counted.

Reusable detection is in `src/basketball_shots/counting.py`:
`count_recording(path, shot_type)` returns separate accel/gyro readings with sample indices,
timestamps, heights, prominences, and counts. Those indices can later anchor shot
windows for classification using the same magnitude channels.

When classification is implemented, pass its predicted label (`layup`,
`free_throw`, or `three_pointer`) as `shot_type`. The core counting API never
reads labels from filenames. For an in-memory classified activity segment:

```python
accel_reading = detect_peaks(segment, "accel_magnitude", predicted_shot_type)
gyro_reading = detect_peaks(segment, "gyro_magnitude", predicted_shot_type)
```

Count nonoverlapping activity segments or deduplicate timestamps across overlapping
windows. A true-label-routed count evaluates counting conditional on a supplied
class; end-to-end evaluation must use classifier predictions and include their
errors. Parameter tuning still belongs only on development data.

Tests cover known synthetic event counts, independent sensor results, minimum
spacing, edge rejection, background suppression, class-specific dispatch, unknown
class rejection, and invalid inputs:

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The implementation uses [SciPy find_peaks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html).
