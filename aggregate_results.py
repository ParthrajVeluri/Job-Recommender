"""Average retrieval metrics across the five saved experiment runs."""

from pathlib import Path
import pandas as pd


RESULTS_DIR = Path(__file__).resolve().parent / "dataset" / "saved_results"
EXPECTED_RUNS = 5
INPUT_FILE = "retrieval_experiment_results.csv"
OUTPUT_FILE = "averaged_retrieval_metrics.csv"
GROUP_COLUMNS = ["method", "resume_file"]
NON_METRIC_COLUMNS = {"relevant_pairs_in_set", "jobs_evaluated", "k"}

def main() -> None:
    run_dirs = sorted(path for path in RESULTS_DIR.glob("run_*") if path.is_dir())
    if len(run_dirs) != EXPECTED_RUNS:
        raise ValueError(
            f"Expected {EXPECTED_RUNS} run directories in {RESULTS_DIR}, "
            f"found {len(run_dirs)}."
        )

    frames = []
    expected_columns = None
    for run_dir in run_dirs:
        input_path = run_dir / INPUT_FILE
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing results file: {input_path}")

        frame = pd.read_csv(input_path)
        if expected_columns is None:
            expected_columns = frame.columns.tolist()
        elif frame.columns.tolist() != expected_columns:
            raise ValueError(f"Inconsistent columns in {input_path}")
        frame["run"] = run_dir.name
        frames.append(frame)

    results = pd.concat(frames, ignore_index=True)
    missing_columns = set(GROUP_COLUMNS) - set(results.columns)
    if missing_columns:
        raise ValueError(f"Missing grouping columns: {sorted(missing_columns)}")
    if results.duplicated(["run", *GROUP_COLUMNS]).any():
        raise ValueError("A run contains duplicate method/resume metric rows.")

    group_sizes = results.groupby(GROUP_COLUMNS, dropna=False).size()
    if not group_sizes.eq(EXPECTED_RUNS).all():
        raise ValueError("Every method/resume metric must be present in all five runs.")

    metric_columns = [
        column
        for column in results.select_dtypes(include="number").columns
        if column not in NON_METRIC_COLUMNS
    ]
    if not metric_columns:
        raise ValueError("No numeric metric columns were found.")

    averages = (
        results.groupby(GROUP_COLUMNS, as_index=False, dropna=False)[metric_columns]
        .mean()
        .sort_values(GROUP_COLUMNS)
        .reset_index(drop=True)
    )
    output_path = RESULTS_DIR / OUTPUT_FILE
    averages.to_csv(output_path, index=False)
    print(f"Saved mean metrics: {output_path}")


if __name__ == "__main__":
    main()
