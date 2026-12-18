# Basketball shot counting and classification — ML pipeline

The [executed notebook](shot_classification.ipynb) is the main technical deliverable.
See the [process log](PROCESS.md) for the decisions, results and experimental limitations,
and the [specification](SPEC.md) for the approved stages.

## Setup

Run commands from the repository root. The results were reproduced with Python 3.11.5
and scikit-learn 1.5.1.

```sh
python3.11 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r requirements.txt
python scripts/process_data.py
```

The final filtered recordings are generated in `data/smoothed/` (ignored by Git).
Raw recordings and the verified recording labels are in `data/raw/` and `data/labels/`.

## Explore the results

```sh
jupyter notebook ml/shot_classification.ipynb
```

The notebook reads the saved feature datasets and results, includes raw and filtered
signals, illustrates peak-centered segmentation and detection, and presents count
error, model metrics, feature and sensor comparisons. It also demonstrates predicting
shot types directly from a raw held-out-player recording. It can be run top to bottom
without re-running the expensive GridSearchCV experiments.

## Reproduce the experiments

```sh
python ml/run_all.py
```

Or run the stages individually:

| Command | Outputs |
| --- | --- |
| `python scripts/process_data.py` | 12 filtered 100 Hz recordings with accel magnitude, gyro magnitude, arm angle and timing metadata |
| `python ml/segment_windows.py` | `ml/data/windows.csv`, `windows.npz`, `results/00_data/` |
| `python ml/features.py` | `ml/data/features.csv`, `feature_list.md`, `results/00_data/feature_sanity.csv` |
| `python ml/run_decision_tree.py` | `results/01_decision_tree/` — initial tree, learning/depth curves, confusion matrices, feature importance |
| `python ml/run_models.py` | `results/02_models/` — nested CV metrics and fold predictions, grid-search results, feature importance |
| `python ml/run_sensors.py --jobs 8` | `results/03_sensors/` — 7 sensor subsets under both CV schemes, per-fold hyperparameters and predictions |
| `python ml/export_counting.py` | `results/04_counting/counting_results.csv` — true and detected counts per session |

Paths starting with `results/` in the table are relative to `ml/`. Full model and
sensor grid searches may take several minutes each; `--jobs` controls parallel work
for the sensor study. The saved results can be inspected immediately.

## Predict and count from raw data

Example with Neal held out and the selected 35-feature accelerometer-only Random Forest:

```sh
python ml/predict_recording.py data/raw/neal_3-2026-12-11_21-53-05 --held-out-player neal
```

This trains the forest on the other two players using the corresponding fold's inner-CV
choices and reads the raw phone CSVs. It prints predicted shot types at detected peak
times, the total detected attempts, and predicted counts by type. This example produces
10 three-pointers. It requires the accelerometer, gyroscope and Gravity CSVs for
counting, while the classifier defaults to acceleration-derived features. To use all features,
pass `--subset all`. The script checks known recording IDs against the held-out player.

## Test the complete pipeline on held-out raw recordings

From the repository root with `.venv-ml` active:

```sh
python ml/evaluate_pipeline.py --held-out-player neal --show-events
```

This fits the accelerometer-only Random Forest on Aditya and Jayant's feature
windows using the saved training-only inner-CV settings. It processes all three
of Neal's **raw** sessions through filtering, detection, segmentation, feature
extraction, and classification. The recording labels are used to score the
predicted events and counts afterward. Replace `neal` with `aditya` or `jayant`
to test a different player, or run `python ml/evaluate_pipeline.py` to rotate
through all three held-out players and report pooled results. `--show-events`
prints timestamps and individual class predictions. The report includes per-session
and per-class counts, count errors, classification agreement, and a confusion
matrix. The command uses the existing dataset and Stage 5 parameters. The detector
and sensor subset were selected on this collection, so these are cross-validated
estimates; individual shot times are unavailable for event-level scoring.

## Tests

```sh
python -m unittest discover -s ml/tests
PYTHONPATH=src python -m unittest discover -s tests
```

Expected: 54 ML tests and 34 preprocessing/counter tests.

## Final submission

The existing [Google Slides deck](https://docs.google.com/presentation/d/14nL3RrXBtsDo-uFeOsnZ_QkCXkslHRI0i1jaWfAt1_U/edit?usp=sharing)
will be finalized by the team. Export it as a PDF or PPTX when ready.

Check the submission inputs now without creating a ZIP:

```sh
python scripts/make_submission.py --check
```

After the deck is finalized, optionally check it too and then build the ZIP:

```sh
python scripts/make_submission.py --check --slides /path/to/final-slides.pdf
python scripts/make_submission.py --slides /path/to/final-slides.pdf
```

The output is `submission/cs328_final_project.zip`. It includes the executed notebook,
source code and tests, raw/smoothed/ML data, saved experiment results, plots, slides,
project documentation and team list. Its included README explains how to open the
notebook and reconstruct the repository layout for full reproduction. The archive
is excluded from Git.
