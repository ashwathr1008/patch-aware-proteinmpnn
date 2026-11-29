"""Verify local-head result tables without Torch, checkpoints, or full datasets."""
import argparse
import json
from pathlib import Path

from evaluate_results import HERE, analyze, output_tables, read_csv, read_json
from local_metrics import require_close


def compare(actual, expected, label="summary"):
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            raise ValueError("Summary keys differ: " + label)
        for key, value in actual.items():
            compare(value, expected[key], label + "." + key)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError("Summary list length differs: " + label)
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{label}[{index}]")
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require_close(actual, expected, label)
    elif actual != expected:
        raise ValueError("Summary value differs: " + label)


def verify(directory=HERE):
    report, parents, families = analyze(directory)
    compare(report, read_json(directory / "results_summary.json"))
    for name, rows, fields in output_tables(report, parents, families):
        expected = [{key: "" if row.get(key) is None else str(row[key]) for key in fields} for row in rows]
        if read_csv(directory / name) != expected:
            raise ValueError("Derived result table differs: " + name)
    return dict(status="published_local_head_results_verified", primary_fits=report["primary_fits"],
        test_pairs=report["test_count"], test_parents=report["test_parents"],
        test_hssp_families=report["test_hssp_families"], test_components=report["test_components"],
        selected_architectures=report["selected_architectures"],
        primary_ranking_contrast=report["contrasts"][0],
        requirements="Published tables and Python standard library only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory.resolve()), indent=2))


if __name__ == "__main__":
    main()
