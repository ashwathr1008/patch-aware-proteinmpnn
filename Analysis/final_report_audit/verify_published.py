"""Verify source/output hashes and reproduce the saved-prediction audits on CPU.

Uses only the Python standard library and the repository's local_metrics helper.
Writes regenerated results to a temporary directory, never to published files.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def science(result):
    return {key: value for key, value in result.items()
            if key not in {"sources", "script_sha256"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    bundle = Path(__file__).resolve().parent
    manifest = read_json(bundle / "manifest.json")
    checked = 0
    for category in ("source_sha256", "published_file_sha256"):
        for relative, expected in manifest[category].items():
            path = (repo / relative).resolve()
            require(path.is_relative_to(repo), "Manifest path escapes repository: " + relative)
            require(path.is_file(), "Missing published input/output: " + relative)
            require(sha256(path) == expected, "SHA-256 mismatch: " + relative)
            checked += 1
    csv_names = ("all_heads_vs_frozen.csv", "regression_vs_zero.csv")
    for name in csv_names:
        require(sha256(bundle / name) == manifest["historical_numerical_validation"]["exact_csv_sha256"][name],
                "Published CSV differs from historical audit: " + name)
    with tempfile.TemporaryDirectory(prefix="proteinmpnn-report-audit-") as temporary:
        temporary = Path(temporary)
        for script in ("compare_frozen.py", "compare_regression_zero.py", "check_evaluation_parity.py"):
            process = subprocess.run(
                [sys.executable, "-B", str(bundle / script), "--repo-root", str(repo),
                 "--output", str(temporary)], capture_output=True, text=True, timeout=120)
            require(process.returncode == 0,
                    script + " failed:\n" + process.stdout + process.stderr)
        for name in csv_names:
            require((temporary / name).read_bytes() == (bundle / name).read_bytes(),
                    "Regenerated CSV mismatch: " + name)
        for name in ("all_heads_vs_frozen.json", "regression_vs_zero.json", "evaluation_parity.json"):
            require(science(read_json(temporary / name)) == science(read_json(bundle / name)),
                    "Regenerated scientific JSON mismatch: " + name)
    print(json.dumps({"status": "passed", "hash_entries_checked": checked,
                      "csv_files_reproduced_byte_for_byte": list(csv_names),
                      "scientific_json_outputs_reproduced": 3,
                      "learned_vs_frozen_configurations": 12,
                      "regression_vs_zero_configurations": 4,
                      "evaluation_parity_checks": 13,
                      "training_or_model_inference": False,
                      "canonical_or_published_files_modified": False,
                      "figure_regeneration": "Optional, not part of this standard-library verifier."}, indent=2))


if __name__ == "__main__":
    main()
