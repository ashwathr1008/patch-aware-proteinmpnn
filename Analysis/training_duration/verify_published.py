"""Verify a portable validation-only training-duration publication using stdlib."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

REGISTRY = [(model, seed) for model in ("swap", "mixed") for seed in (137, 271, 409)]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(left, right):
    if not math.isfinite(left) or not math.isfinite(right) or not math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Numerical summary differs: {left} != {right}")


def derive_run(model, seed, history, prefix, predictions, original_predictions, complete):
    if [r["epoch"] for r in history] != list(range(1, 31)) or len(prefix) != 9 or history[:9] != prefix:
        raise ValueError("Exact original history prefix or fixed thirty epochs differ")
    if complete["epochs_run"] != 30 or complete["tests_scored"] or not complete["original_prefix_unchanged"]:
        raise ValueError("Run completion/test-isolation evidence differs")
    if complete["model"] != model or complete["seed"] != seed or complete["original_updates"] != 5697 or complete["total_updates"] != 18990:
        raise ValueError("Run identity or optimizer update counts differ")
    if any(not math.isfinite(r[k]) for r in history for k in ("train_mse", "validation_mae")):
        raise ValueError("Nonfinite history")
    best = min(history, key=lambda r: r["validation_mae"])
    old_best = min(prefix, key=lambda r: r["validation_mae"])
    if best["epoch"] != complete["best_epoch"]:
        raise ValueError("Selected epoch does not minimize validation MAE")
    close(best["validation_mae"], complete["best_validation_mae"])
    truth = {p["pair_id"]: p for p in original_predictions["predictions"]}
    rows = predictions["predictions"]
    if len(rows) != 1500 or len(truth) != 1500 or {p["pair_id"] for p in rows} != set(truth):
        raise ValueError("Validation coverage differs")
    for p in rows:
        if any(p[k] != truth[p["pair_id"]][k] for k in ("parent_id", "target", "is_swap")) or not math.isfinite(p["prediction"]):
            raise ValueError("Validation identity/target/prediction differs")
    for data, expected in ((predictions, best["validation_mae"]), (original_predictions, old_best["validation_mae"])):
        mae = statistics.mean(abs(p["prediction"] - p["target"]) for p in data["predictions"])
        close(mae, expected)
        close(mae, data["all"]["mae"])
    if best["epoch"] <= 9 and predictions != original_predictions:
        raise ValueError("Retained original checkpoint must preserve original validation predictions")
    added_best = min(history[9:], key=lambda r: r["validation_mae"])
    return dict(model=model, seed=seed, validation_count=len(rows), original_best_epoch=old_best["epoch"],
        original_best_mae=old_best["validation_mae"], continued_best_epoch=best["epoch"],
        selected_checkpoint_changed=best["epoch"] > 9,
        continued_best_mae=best["validation_mae"], best_mae_change=best["validation_mae"] - old_best["validation_mae"],
        added_best_epoch=added_best["epoch"], added_best_mae=added_best["validation_mae"],
        epoch30_mae=history[-1]["validation_mae"], epoch9_train_mse=prefix[-1]["train_mse"],
        epoch30_train_mse=history[-1]["train_mse"],
        added_epochs_beating_original=sum(r["validation_mae"] < old_best["validation_mae"] for r in history[9:]),
        original_updates=5697, additional_updates=13293, total_updates=18990)


def derive_report(bundle):
    rows = []
    for model, seed in REGISTRY:
        path = bundle / "runs" / model / f"seed-{seed}"
        rows.append(derive_run(model, seed, *(read(path / name) for name in
            ("history.json", "original_history.json", "validation_metrics.json", "original_validation_metrics.json", "complete.json"))))
    aggregate = {}
    for model in ("swap", "mixed"):
        group = [r for r in rows if r["model"] == model]
        aggregate[model] = dict(seeds=len(group), improved_seeds=sum(r["best_mae_change"] < 0 for r in group),
            **{k: statistics.mean(r[k] for r in group) for k in
               ("original_best_mae", "continued_best_mae", "best_mae_change", "added_best_mae", "epoch30_mae")})
    return dict(schema_version=1, validation_only=True, tests_scored=False, runs=rows, means_by_condition=aggregate,
        interpretation="Exploratory validation selection over a fixed thirty-epoch window. Prior test results were already inspected; no new test inference or confirmatory test claim.")


def summary_csv(report):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(report["runs"][0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["runs"])
    return stream.getvalue()


def verify(bundle):
    bundle = Path(bundle)
    manifest = read(bundle / "manifest.json")
    if not manifest["validation_only"] or manifest["tests_scored"]:
        raise ValueError("Publication scope differs")
    for relative, expected in manifest["files"].items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or digest(path) != expected:
            raise ValueError("Published file changed: " + relative)
    signature = read(bundle / "signature.json")
    if digest(bundle / "protocol.json") != signature["protocol_sha256"]:
        raise ValueError("Published protocol differs from training signature")
    registry = {f"{model}/seed-{seed}" for model, seed in REGISTRY}
    if set(manifest["source_runs"]) != registry:
        raise ValueError("All six original conditions/seeds are required")
    for key in sorted(registry):
        path = bundle / "runs" / key
        complete = read(path / "complete.json")
        evidence = manifest["source_runs"][key]
        if complete != evidence["completion"] or not evidence["original_state_validated"] or not evidence["continuation_optimizer_and_selected_state_validated"]:
            raise ValueError("Published completion/source validation evidence differs")
        if evidence["selected_tensor_state_changed"] != (complete["best_epoch"] > 9):
            raise ValueError("Selected epoch and learned tensor state change evidence disagree")
        for filename, expected in evidence["public_evidence_sha256"].items():
            if digest(path / filename) != expected:
                raise ValueError("Published normalized history/validation evidence differs")
        config = read(path / "config.json")
        if any(config[k] != complete[k] for k in ("model", "seed", "best_epoch", "best_validation_mae", "epochs_run")):
            raise ValueError("Published configuration/selection differs")
        if config["early_stopping_enabled"] or config["test_used_for_selection"] or config["maximum_epochs"] != 30:
            raise ValueError("Published fixed-duration/test policy differs")
    report = derive_report(bundle)
    if read(bundle / "report.json") != report or (bundle / "summary.csv").read_text(encoding="utf-8") != summary_csv(report):
        raise ValueError("Derived report/CSV differs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).parent / "published")
    args = parser.parse_args()
    report = verify(args.bundle)
    print(json.dumps(dict(verified=True, fits=len(report["runs"]), **report["means_by_condition"]), indent=2))


if __name__ == "__main__":
    main()
