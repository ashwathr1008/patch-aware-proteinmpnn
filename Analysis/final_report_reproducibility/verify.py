"""Verify published inference-repeat evidence without PyTorch, a GPU, or downloads."""
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    bundle = Path(__file__).resolve().parent
    repo = bundle.parents[1]
    manifest = read_json(bundle / "manifest.json")
    for relative, expected in manifest["file_sha256"].items():
        path = (bundle / relative).resolve()
        require(path.is_relative_to(bundle), "Manifest path escapes bundle")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "File hash mismatch: " + relative)
    inputs = read_json(bundle / "inputs/manifest.json")
    for relative, expected in inputs["canonical_source_sha256"].items():
        require(hashlib.sha256((repo / relative).read_bytes()).hexdigest() == expected,
                "Canonical source hash mismatch: " + relative)
    sys.path.insert(0, str(repo / "Analysis/local_heads"))
    from local_metrics import score, preference, validate_truth
    evidence = bundle / "evidence/fresh_gpu_20261205"
    result = read_json(evidence / "repeat.json")
    started = read_json(evidence / "started.json")
    require(result["tolerances"] == started["tolerances"] == inputs["predeclared_acceptance"], "Thresholds changed")
    require(result["replay_script_sha256"] == hashlib.sha256((evidence / "executed_replay.py").read_bytes()).hexdigest(),
            "Executed script hash mismatch")
    require(hashlib.sha256(gzip.decompress((evidence / "predictions.csv.gz").read_bytes())).hexdigest() == result["predictions_sha256"],
            "Decompressed original prediction bytes differ")
    truth = validate_truth([r for r in read_csv(repo / "Analysis/local_heads/heldout_pairs.csv") if r["split"] == "test"])
    published, repeated = defaultdict(dict), defaultdict(dict)
    for row in read_csv(repo / "Analysis/local_heads/heldout_predictions.csv"):
        if row["split"] == "test":
            published[row["run_id"]][row["pair_id"]] = float(row["canonical_score"])
    for row in read_csv(evidence / "predictions.csv.gz"):
        pid, run = row["pair_id"], row["run_id"]
        require(pid not in repeated[run], "Duplicate repeated prediction")
        require(float(row["published_canonical_score"]) == published[run][pid], "Reference score changed")
        repeated[run][pid] = float(row["canonical_score"])
        require(float(row["difference"]) == repeated[run][pid] - published[run][pid], "Difference mismatch")
    comparisons = {r["run_id"]: r for r in result["comparison"]}
    require(set(repeated) == set(published) == set(comparisons) and len(repeated) == 25, "Run coverage mismatch")
    failures = []
    for run, actual in repeated.items():
        require(set(actual) == set(published[run]) == set(truth), "Pair coverage mismatch")
        expected, saved = published[run], comparisons[run]
        regression = "/regression/" in run
        am = score(truth, actual, regression=regression)[0]
        em = score(truth, expected, regression=regression)[0]
        require(am == saved["repeated_metrics"] and em == saved["published_metrics"], "Metric reconstruction mismatch")
        differences = [abs(actual[pid] - expected[pid]) for pid in truth]
        close = all(math.isclose(actual[pid], expected[pid], rel_tol=1e-5, abs_tol=1e-5) for pid in truth)
        changed = sum(preference(actual[pid], 1e-8) != preference(expected[pid], 1e-8) for pid in truth)
        metric_close = all((am[k] == v if v is None or not isinstance(v, (int, float)) else
                            abs(am[k] - v) <= (0 if "accuracy" in k else 1e-6)) for k, v in em.items())
        require(max(differences) == saved["maximum_absolute_prediction_difference"] and
                statistics.mean(differences) == saved["mean_absolute_prediction_difference"], "Score error summary mismatch")
        require(close == saved["predictions_within_tolerance"] and changed == saved["changed_preferences"] and
                metric_close == saved["metrics_within_tolerance"], "Acceptance summary mismatch")
        passed = close and changed == 0 and metric_close
        require(passed == saved["passed"], "Per-run status mismatch")
        if not passed:
            failures.append(run)
    require(set(failures) == set(result["failed_runs"]), "Strict failure list mismatch")
    require(result["status"] == ("failed" if failures else "passed"), "Strict status mismatch")
    diagnostic = read_json(bundle / "evidence/recorded_cache_gpu_20261205/diagnostic.json")
    require(diagnostic["script_sha256"] == hashlib.sha256((bundle / "diagnose_recorded_cache.py").read_bytes()).hexdigest(),
            "Recorded-cache diagnostic source mismatch")
    require(diagnostic["cache_metadata_sha256"] == hashlib.sha256((bundle / "evidence/recorded_cache_gpu_20261205/cache_metadata.json").read_bytes()).hexdigest(),
            "Recorded cache metadata hash mismatch")
    require(diagnostic["tolerances"] == inputs["predeclared_acceptance"] and diagnostic["cache_open_mode"] == "ro",
            "Diagnostic thresholds or cache mode differs")
    require({r["run_id"] for r in diagnostic["comparisons"]} == set(comparisons), "Diagnostic coverage differs")
    require(diagnostic["status"] == "exactly_reproduced" and all(
        r["pairs"] == 885 and r["maximum_absolute_prediction_difference"] == 0 and
        r["predictions_exactly_equal"] and r["metrics_exactly_equal"] and r["changed_preferences"] == 0
        for r in diagnostic["comparisons"]), "Recorded diagnostic result is inconsistent")
    print(json.dumps(dict(status="published_repeat_evidence_verified", new_inference_performed=False,
                          test_pairs=len(truth), configurations=len(repeated), prediction_rows=25 * len(truth),
                          recorded_fresh_inference_strict_status=result["status"],
                          score_and_metric_checks_passed=25-len(failures),
                          metric_checks_passed=sum(x["metrics_within_tolerance"] for x in comparisons.values()),
                          total_changed_preferences=sum(x["changed_preferences"] for x in comparisons.values()),
                          recorded_cache_diagnostic_status=diagnostic["status"],
                          maximum_absolute_score_difference=max(x["maximum_absolute_prediction_difference"] for x in comparisons.values())), indent=2))


if __name__ == "__main__":
    main()
