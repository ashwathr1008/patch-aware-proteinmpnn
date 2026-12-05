"""Verify the full-cohort local extension with Python's standard library."""
import argparse
import json
from pathlib import Path

from full_evaluate import HERE, analyze, read_csv, read_json, tables
from local_metrics import require_close


def compare(actual, expected, label="summary"):
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            raise ValueError("Summary keys differ: " + label)
        for key, value in actual.items():
            compare(value, expected[key], label + "." + key)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError("Summary length differs: " + label)
        for a, b in zip(actual, expected):
            compare(a, b, label)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require_close(actual, expected, label)
    elif actual != expected:
        raise ValueError("Summary differs: " + label)


def verify(directory=HERE):
    report, parents, families = analyze(directory)
    compare(report, read_json(directory / "results_summary.json"))
    for name, rows, fields in tables(report, parents, families):
        expected = [{key: "" if row.get(key) is None else str(row[key]) for key in fields} for row in rows]
        if read_csv(directory / name) != expected:
            raise ValueError("Derived table differs: " + name)
    return dict(status="published_full_cohort_results_verified", fits=12, reused_fits=6, new_fits=6,
        test_pairs=report["test_count"], selected_architecture=report["selected_architecture"],
        mae_means={key: row["aggregate"]["mae"]["mean"] for key, row in report["models"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    print(json.dumps(verify(parser.parse_args().directory.resolve()), indent=2))
