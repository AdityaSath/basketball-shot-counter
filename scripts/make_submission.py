"""Prepare the CS 328 submission from the completed project and exported slides."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "submission" / "cs328_final_project.zip"

SUBMISSION_README = """# CS 328 basketball shot counter and classifier

Start with `notebook/shot_classification.ipynb`, which contains executed results.
The slide deck is in `slides/`, the team list is in `docs/TEAM.md`, and the full
experimental history is in `docs/ml/PROCESS.md`.

## Run the notebook

From the extracted submission directory, use Python 3.11:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
jupyter notebook notebook/shot_classification.ipynb
```

The notebook locates the data, results and code in this ZIP layout automatically.
The notebook includes a raw-recording demonstration and reads precomputed model results.

## Rebuild the experiments

To run the project scripts with their original repository-relative paths, arrange
these folders from the extracted submission root. These commands move the data and
results into the repository layout without creating another data copy.

```sh
mv code/src code/scripts code/ml code/tests code/requirements.txt .
mv data/ml ml/data
mv results/ml ml/results
mv results/plots results/plots_experiments .
mv notebook/shot_classification.ipynb ml/
mv docs/ml/*.md ml/
python ml/run_all.py
python -m unittest discover -s ml/tests
PYTHONPATH=src python -m unittest discover -s tests
```

See `ml/README.md` after moving the files for more commands and output descriptions.
The original project documentation is included under `docs/`.
"""


def project_files(root: Path) -> dict[str, Path]:
    """Map submission paths to existing files without creating any data copies."""
    files = {}

    def add(source: Path, destination: str):
        if not source.is_file() or (source.stat().st_size == 0 and source.suffix != ".csv"):
            raise FileNotFoundError(f"Missing or empty submission input: {source}")
        if destination in files:
            raise ValueError(f"Duplicate submission path: {destination}")
        files[destination] = source

    def add_tree(source: str, destination: str, suffixes=None):
        directory = root / source
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing submission directory: {directory}")
        count = len(files)
        for file in sorted(directory.rglob("*")):
            if not file.is_file():
                continue
            relative = file.relative_to(directory)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            if file.suffix in {".pyc", ".pyo"} or (suffixes and file.suffix not in suffixes):
                continue
            add(file, f"{destination}/{relative.as_posix()}")
        if len(files) == count:
            raise ValueError(f"No submission files in {directory}")

    notebook = root / "ml/shot_classification.ipynb"
    add(notebook, "notebook/shot_classification.ipynb")
    with notebook.open(encoding="utf-8") as stream:
        cells = json.load(stream)["cells"]
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    if not code_cells or any(cell["execution_count"] is None or
                             any(output["output_type"] == "error" for output in cell["outputs"])
                             for cell in code_cells):
        raise ValueError("Execute the notebook successfully before packaging it")

    for directory in ("src", "scripts", "tests"):
        add_tree(directory, f"code/{directory}", {".py"})
    for file in sorted((root / "ml").glob("*.py")):
        add(file, f"code/ml/{file.name}")
    add_tree("ml/tests", "code/ml/tests", {".py"})
    add(root / "requirements.txt", "code/requirements.txt")

    for directory in ("raw", "smoothed", "labels"):
        add_tree(f"data/{directory}", f"data/{directory}")
    add_tree("ml/data", "data/ml")
    add_tree("ml/results", "results/ml")
    for directory in ("plots", "plots_experiments", "results"):
        destination = "results/counter" if directory == "results" else f"results/{directory}"
        add_tree(directory, destination)

    add(root / "README.md", "docs/README.md")
    add(root / "TEAM.md", "docs/TEAM.md")
    add_tree("docs", "docs/docs")
    for filename in ("README.md", "SPEC.md", "PROCESS.md"):
        add(root / "ml" / filename, f"docs/ml/{filename}")

    required = (
        "data/ml/windows.csv", "data/ml/windows.npz", "data/ml/features.csv", "data/ml/feature_list.md",
        "data/labels/recording_labels.csv", "data/smoothed/manifest.json",
        "results/ml/00_data/dataset_summary.csv", "results/ml/01_decision_tree/metrics.csv",
        "results/ml/02_models/summary.csv", "results/ml/03_sensors/sensor_comparison.csv",
        "results/ml/03_sensors/sensor_comparison.png", "results/ml/04_counting/counting_results.csv",
    )
    # Each labeled session needs its three input sensor streams and filtered CSV.
    with (root / "data/labels/recording_labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        labels = list(csv.DictReader(stream))
    if not labels:
        raise ValueError("The recording label file is empty")
    expected = set(required)
    for label in labels:
        recording_id = label["recording_id"]
        for sensor in ("Accelerometer.csv", "Gyroscope.csv", "Gravity.csv"):
            expected.add(f"data/raw/{recording_id}/{sensor}")
        expected.add(f"data/smoothed/{recording_id}.csv")
    missing = expected - files.keys()
    if missing:
        raise FileNotFoundError(f"Missing required submission files: {sorted(missing)}")
    return files


def add_slides(files: dict[str, Path], slides: Path):
    slides = slides.resolve()
    if not slides.is_file() or slides.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty slide deck: {slides}")
    if slides.suffix.lower() not in {".pdf", ".pptx"}:
        raise ValueError("Export the Google Slides deck as a PDF or PPTX first")
    files[f"slides/{slides.name}"] = slides


def build_zip(files: dict[str, Path], output: Path):
    """Write and check the archive before replacing its destination."""
    output = output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("Output must end in .zip")
    if output in {path.resolve() for path in files.values()}:
        raise ValueError("Output cannot replace a submission input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("README.md", SUBMISSION_README)
            for destination, source in sorted(files.items()):
                archive.write(source, destination)
        with ZipFile(temp_path) as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise ValueError(f"Archive validation failed for {bad_file}")
            if set(archive.namelist()) != {"README.md", *files}:
                raise ValueError("Archive contents differ from the file manifest")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Created {output} ({output.stat().st_size / 1024**2:.1f} MiB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slides", type=Path, help="Final exported Google Slides PDF or PPTX")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Validate inputs without writing a ZIP")
    args = parser.parse_args()
    if args.slides is None and not args.check:
        parser.error("Pass --slides with the final exported deck, or use --check")
    files = project_files(ROOT)
    if args.slides is not None:
        add_slides(files, args.slides)
    print(f"Validated {len(files)} input files ({sum(p.stat().st_size for p in files.values()) / 1024**2:.1f} MiB uncompressed)")
    for section in sorted({name.split("/", 1)[0] for name in files}):
        print(f"  {section}/: {sum(name.startswith(section + '/') for name in files)} files")
    if args.check:
        if args.slides is None:
            print("Final slide export pending.")
        print("Dry run complete; no ZIP created.")
        return
    build_zip(files, args.output)


if __name__ == "__main__":
    main()
