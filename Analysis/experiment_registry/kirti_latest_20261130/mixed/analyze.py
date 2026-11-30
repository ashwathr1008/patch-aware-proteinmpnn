"""Recompute the 24 published mixed-pool fits; no training or inference.

Standard-library implementation. The common pilot truth supplies independently
published corrected components. Existing local_metrics implements the unchanged
pair -> parent -> HSSP-family estimand and whole-component paired bootstrap.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "Analysis/local_heads"))
import local_metrics as m

COMMIT = "a846b4c5b0c6c111878afd35f88524e9a0a34a4a"
SEEDS = [137, 271, 409]
HEADS = ["whole_chain_mean", "local_mean"]
ARMS = ["mixed-full", "mixed-small", "reg-full", "reg-small"]
BASE = Path("Analysis/three_heads_rerun/mixed_cohort")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_rows(rows, truth, seeds=SEEDS, heads=HEADS):
    """Convert native variant-minus-reference scores, checking every identity."""
    predictions = {(head, seed): {} for head in heads for seed in seeds}
    frozen, count = {}, 0
    for row in rows:
        key = (row["head"], int(row["seed"]))
        pid = row["contrast_id"]
        if key not in predictions or pid not in truth or pid in predictions[key]:
            raise ValueError("Unknown or duplicate fit/pair")
        expected = truth[pid]
        if int(row["fold"]) != 0 or row["domain"] != expected["parent_id"] or row["family"] != expected["hssp_family"]:
            raise ValueError("Fold/domain/family mismatch")
        if -m.finite(row["d"]) != expected["target"]:
            raise ValueError("Native target orientation/value mismatch")
        if "restores_wild_type" in expected and row["restores_wild_type"].lower() != str(expected["restores_wild_type"]).lower():
            raise ValueError("Restoration metadata mismatch")
        q, f = -m.finite(row["q_learned"]), -m.finite(row["q_frozen"])
        predictions[key][pid] = q
        if pid in frozen and frozen[pid] != f:
            raise ValueError("Frozen score differs between fits")
        frozen[pid] = f
        count += 1
    if any(p.keys() != truth.keys() for p in predictions.values()) or frozen.keys() != truth.keys():
        raise ValueError("Missing prediction coverage")
    return predictions, frozen, count


def ensemble(predictions):
    if not predictions or any(p.keys() != predictions[0].keys() for p in predictions):
        raise ValueError("Ensemble coverage differs")
    return {pid: statistics.mean(p[pid] for p in predictions) for pid in predictions[0]}


def check_source_metric(actual, reported, label):
    for our, source in [("parent_then_family_accuracy", "family_macro_accuracy"),
                        ("pair_weighted_accuracy_diagnostic", "flat_accuracy")]:
        m.require_close(actual[our], reported[source], label + ":" + source)
    m.require_close(actual["median_within_parent_spearman"], reported["per_domain_spearman"]["median"], label + ":rho")
    if actual["spearman_eligible_parents"] != reported["per_domain_spearman"]["domains"]:
        raise ValueError("Source Spearman eligibility differs")


def analyze(sources, truth_path, draws=10000):
    manifest = read_json(sources / "manifest.json")
    if manifest["source_commit"] != COMMIT:
        raise ValueError("Wrong source commit")
    registry = {r["source_path"]: r for r in manifest["files"]}
    used = [BASE / "extraction_run_record.json"]
    for arm in ARMS:
        used.extend([BASE / arm / "summary.json", BASE / arm / "predictions.csv.gz"])
    for rel in used:
        if sha(sources / rel) != registry[rel.as_posix()]["sha256"]:
            raise ValueError("Source SHA256 mismatch: " + str(rel))
    with truth_path.open(newline="", encoding="utf-8") as handle:
        truth = m.validate_truth(r for r in csv.DictReader(handle) if r["split"] == "test")
    if (len(truth), len({r["parent_id"] for r in truth.values()}), len({r["hssp_family"] for r in truth.values()}),
        len({r["component"] for r in truth.values()})) != (885, 20, 8, 8):
        raise ValueError("Unexpected common test cohort")
    extraction = read_json(sources / BASE / "extraction_run_record.json")
    if extraction["split_counts"] != {"train": 111900, "validation": 952, "test": 885}:
        raise ValueError("Unexpected extraction split counts")
    models, all_predictions, per_seed, per_parent, per_family, fits = {}, {}, [], [], [], []
    frozen = None
    row_count = 0
    zero = dict.fromkeys(truth, 0.)
    zero_metrics = m.score(truth, zero, True)[0]
    for arm in ARMS:
        report = read_json(sources / BASE / arm / "summary.json")
        with gzip.open(sources / BASE / arm / "predictions.csv.gz", "rt", newline="", encoding="utf-8") as handle:
            predictions, arm_frozen, count = canonical_rows(csv.DictReader(handle), truth)
        row_count += count
        if frozen is not None and frozen != arm_frozen:
            raise ValueError("Frozen baseline differs between arms")
        frozen = arm_frozen
        regression = arm.startswith("reg-")
        expected_train = 111900 if arm.endswith("full") else 26408
        config = report["config"]
        if [int(v) for v in config["seeds"].split(",")] != SEEDS or config["heads"].split(",") != HEADS:
            raise ValueError("Unexpected prespecified fit set")
        if config.get("objective", "ranking") != ("regression" if regression else "ranking"):
            raise ValueError("Objective mismatch")
        runs = {(r["head"], r["seed"]): r for r in report["runs"]}
        if len(report["runs"]) != 6 or runs.keys() != predictions.keys():
            raise ValueError("Incomplete or duplicate source fit records")
        for head in HEADS:
            label = arm + "/" + head
            seed_metrics = []
            by_seed = {seed: predictions[head, seed] for seed in SEEDS}
            all_predictions[label] = by_seed
            for seed in SEEDS:
                metric, parents, families = m.score(truth, by_seed[seed], regression)
                run = runs[head, seed]
                if run["fold"] != 0 or run["train"] != expected_train or run["test"] != len(truth) or run["test_families"] != 8:
                    raise ValueError("Source run cohort mismatch")
                if run["parameters"] != 15360 or run["steps_per_epoch"] != 400 or not 1 <= run["selected_epoch"] <= run["epochs_run"] <= config["epochs"]:
                    raise ValueError("Invalid recorded fit duration/architecture")
                m.require_close(metric["parent_then_family_accuracy"], run["test_family_macro_accuracy"], label + ":seed accuracy")
                if regression:
                    m.require_close(metric["mae"], run["test_mae"], label + ":seed MAE")
                    m.require_close(zero_metrics["mae"], run["test_zero_predictor_mae"], "zero MAE")
                seed_metrics.append(metric)
                per_seed.append(dict(arm=arm, head=head, seed=seed, **metric))
                per_parent.extend(dict(arm=arm, head=head, seed=seed, **r) for r in parents)
                per_family.extend(dict(arm=arm, head=head, seed=seed, **r) for r in families)
                fits.append(dict(arm=arm, **run))
            ensemble_metric = m.score(truth, ensemble(list(by_seed.values())), regression)[0]
            check_source_metric(ensemble_metric, report["heads"][head], label)
            models[label] = dict(objective="regression" if regression else "ranking", training_pairs=expected_train,
                                 mean_seed=m.aggregate_seed_metrics(seed_metrics), source_ensemble=ensemble_metric)
        check_source_metric(m.score(truth, frozen)[0], report["frozen"], arm + ":frozen")
    all_predictions["frozen"] = {seed: frozen for seed in SEEDS}
    all_predictions["zero"] = {seed: zero for seed in SEEDS}
    contrasts = []

    def compare(left, right, metric, category):
        result = m.paired_bootstrap(truth, all_predictions[left], all_predictions[right], SEEDS, metric, draws, 137)
        contrasts.append(dict(category=category, left=left, right=right, **result))

    # All requested contrasts, declared irrespective of their observed direction.
    for prefix in ["mixed", "reg"]:
        for head in HEADS:
            for metric in (["accuracy", "mae"] if prefix == "reg" else ["accuracy"]):
                compare(prefix + "-full/" + head, prefix + "-small/" + head, metric, "full_minus_small")
    for arm in ARMS:
        for metric in (["accuracy", "mae"] if arm.startswith("reg-") else ["accuracy"]):
            compare(arm + "/local_mean", arm + "/whole_chain_mean", metric, "local_minus_whole")
        for head in HEADS:
            compare(arm + "/" + head, "frozen", "accuracy", "learned_minus_matching_frozen")
            if arm.startswith("reg-"):
                compare(arm + "/" + head, "zero", "mae", "regression_minus_zero")
    protocol = read_json(HERE / "protocol.json")
    provenance = dict(source_commit=COMMIT, input_files=[dict(path=rel.as_posix(), sha256=sha(sources / rel)) for rel in used],
                      common_truth=dict(path="Analysis/local_heads/heldout_pairs.csv", sha256=sha(truth_path)),
                      metric_helper=dict(path="Analysis/local_heads/local_metrics.py", sha256=sha(Path(m.__file__))),
                      analysis_sha256=sha(Path(__file__)), protocol_sha256=sha(HERE / "protocol.json"))
    summary = dict(schema_version=1, status="recomputed_from_all_published_test_predictions",
                   provenance=provenance, protocol=protocol,
                   coverage=dict(prediction_rows=row_count, fits=len(fits), configurations=len(models), seeds=SEEDS,
                                 test_pairs=len(truth), parents=20, hssp_families=8, corrected_components=8,
                                 zero_target_pairs=sum(r["target"] == 0 for r in truth.values()),
                                 pair_id_sha256=hashlib.sha256(("\n".join(sorted(truth)) + "\n").encode()).hexdigest()),
                   source_parity=dict(all_24_seed_accuracy=True, all_12_regression_seed_mae=True,
                                      all_8_head_ensemble_accuracy_and_spearman=True, all_4_frozen=True,
                                      exact_pilot_ids_and_targets_after_sign_conversion=True),
                   models=models, frozen=m.score(truth, frozen)[0], zero=zero_metrics, contrasts=contrasts,
                   fit_records=fits,
                   evidence_limit="Prediction and summary records verified; checkpoint binaries, full validation histories and realized feature tensors are not certified by these files.")
    return summary, per_seed, per_parent, per_family


def csv_bytes(rows):
    rows = [{k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode()


def artifacts(results):
    summary, seeds, parents, families = results
    metrics = []
    for label, model in summary["models"].items():
        row = dict(model=label, objective=model["objective"], training_pairs=model["training_pairs"])
        for metric, values in model["mean_seed"].items():
            row[metric + "_mean"] = values["mean"]
            row[metric + "_sd"] = values["sd"]
        metrics.append(row)
    return {"summary.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode(),
            "metrics.csv": csv_bytes(metrics), "per_seed.csv": csv_bytes(seeds),
            "per_parent.csv": csv_bytes(parents), "per_family.csv": csv_bytes(families),
            "contrasts.csv": csv_bytes(summary["contrasts"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=HERE.parent / "sources")
    parser.add_argument("--truth", type=Path, default=ROOT / "Analysis/local_heads/heldout_pairs.csv")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = artifacts(analyze(args.sources, args.truth))
    for name, data in outputs.items():
        path = HERE / name
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError("Published artifact differs: " + name)
    print(json.dumps(dict(status="verified" if args.check else "written", fits=24, predictions=21240,
                          pairs=885, components=8, contrasts=24, artifacts=len(outputs))))


if __name__ == "__main__":
    main()
