"""Verify corrected ThermoMPNN metrics without model/runtime dependencies."""
import json

from bench_common import HERE, read_csv, read_json, require_close
from evaluate_thermo import analyze, tables


def compare(actual, expected, label="summary"):
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            raise ValueError("Report keys differ: " + label)
        for key, value in actual.items():
            compare(value, expected[key], label + "." + key)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError("Report length differs: " + label)
        for a, b in zip(actual, expected):
            compare(a, b, label)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require_close(actual, expected, label)
    elif actual != expected:
        raise ValueError("Report value differs: " + label)


def verify():
    report, parents, families = analyze()
    compare(report, read_json(HERE / "results_summary.json"))
    for name, rows, fields in tables(report, parents, families):
        expected = [{field: "" if row.get(field) is None else str(row[field]) for field in fields} for row in rows]
        if read_csv(HERE / name) != expected:
            raise ValueError("Derived benchmark table differs: " + name)
    return dict(status="published_corrected_thermompnn_results_verified", cohorts={key: value["complete_case_pairs"] for key, value in report["cohorts"].items()},
                primary_contrast=[row for row in report["contrasts"] if row["primary"]],
                parity_passed=report["legacy_parity"]["tolerance_passed"],
                overlap_status=report["overlap_audit"].get("status", "see_audit_evidence"))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
