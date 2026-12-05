"""Independently score completed family-retraining predictions, using only stdlib.

No prediction file is opened until training_complete.json, test_results.json,
and all prespecified run completions pass their signature/checkpoint gates.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEASURES = ("mae", "rmse", "parent_macro_mae", "family_macro_mae", "sign_accuracy")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite target or prediction")
    return value


def test_manifest(raw):
    parents = {p["parent_id"]: p for p in raw["parents"]}
    if len(parents) != len(raw["parents"]):
        raise ValueError("Duplicate manifest parent")
    group_splits = {}
    for parent in parents.values():
        group, split = parent["homology_group"], parent["split"]
        if group_splits.setdefault(group, split) != split:
            raise ValueError("Manifest component crosses partitions")
    units, convention = raw["units"], raw["sign_convention"]
    if units not in ("kcal/mol", "kJ/mol") or convention not in (
            "positive_destabilizing", "positive_stabilizing"):
        raise ValueError("Unsupported target units/sign")
    scale = (1 if convention == "positive_destabilizing" else -1) / (4.184 if units == "kJ/mol" else 1)
    result, all_ids = {}, set()
    for pair in raw["pairs"]:
        pid = pair["pair_id"]
        if pid in all_ids:
            raise ValueError("Duplicate manifest pair ID")
        all_ids.add(pid)
        parent = parents[pair["parent_id"]]
        if parent["split"] != "test":
            continue
        a, b = pair["reference_sequence"], pair["variant_sequence"]
        if a == b or Counter(a) != Counter(b):
            raise ValueError("Common test must contain composition-preserving changes")
        result[pid] = dict(pair_id=pid, parent_id=pair["parent_id"],
                           component=parent["homology_group"], target=finite(pair["ddg"]) * scale,
                           reference_sequence=a, variant_sequence=b)
    if not result:
        raise ValueError("Empty common test")
    return result


def validate_predictions(rows, truth):
    result = {}
    for row in rows:
        pid = row["pair_id"]
        if pid not in truth or pid in result:
            raise ValueError("Unknown or duplicate prediction pair ID")
        expected = truth[pid]
        if row["parent_id"] != expected["parent_id"] or row.get("is_swap") is not True:
            raise ValueError("Prediction parent/type differs from manifest")
        if not math.isclose(finite(row["target"]), expected["target"], rel_tol=0, abs_tol=1e-9):
            raise ValueError("Prediction target differs from manifest")
        result[pid] = finite(row["prediction"])
    if result.keys() != truth.keys():
        raise ValueError("Prediction coverage differs from common test")
    return result


def basic_metrics(ids, truth, predictions):
    errors = [predictions[pid] - truth[pid]["target"] for pid in ids]
    eligible = [pid for pid in ids if truth[pid]["target"] != 0]
    credit = sum(1.0 if predictions[pid] * truth[pid]["target"] > 0
                 else 0.5 if predictions[pid] == 0 else 0.0 for pid in eligible)
    return dict(count=len(ids), mae=statistics.mean(abs(e) for e in errors),
                rmse=math.sqrt(statistics.mean(e * e for e in errors)),
                sign_accuracy=credit / len(eligible) if eligible else None,
                nonzero_target_count=len(eligible))


def score(truth, predictions):
    by_parent, by_family = defaultdict(list), defaultdict(list)
    for pid, row in truth.items():
        by_parent[row["parent_id"]].append(pid)
        by_family[row["component"]].append(pid)
    parent_rows = [dict(parent_id=parent, component=truth[ids[0]]["component"],
                        **basic_metrics(ids, truth, predictions))
                   for parent, ids in sorted(by_parent.items())]
    family_rows = [dict(component=family, **basic_metrics(ids, truth, predictions))
                   for family, ids in sorted(by_family.items())]
    overall = basic_metrics(list(truth), truth, predictions)
    overall.update(parents=len(by_parent), families=len(by_family),
                   parent_macro_mae=statistics.mean(row["mae"] for row in parent_rows),
                   family_macro_mae=statistics.mean(row["mae"] for row in family_rows))
    return overall, parent_rows, family_rows


def percentile(sorted_values, proportion):
    index = (len(sorted_values) - 1) * proportion
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def component_bootstrap(truth, predictions, seeds, draws=5000, seed=137):
    """Resample whole components using paired errors averaged across fixed seeds."""
    groups = defaultdict(list)
    for pid, row in truth.items():
        error = {name: statistics.mean(abs(predictions[name][s][pid] - row["target"])
                                       for s in seeds) for name in ("swap", "mixed")}
        groups[row["component"]].append(error["swap"] - error["mixed"])
    if len(groups) < 2 or draws < 100:
        raise ValueError("Bootstrap requires >=2 components and >=100 draws")
    totals = [(sum(values), len(values)) for _, values in sorted(groups.items())]
    rng, sampled_values = random.Random(seed), []
    for _ in range(draws):
        selected = rng.choices(totals, k=len(totals))
        sampled_values.append(sum(total for total, _ in selected) / sum(n for _, n in selected))
    sampled_values.sort()
    return dict(contrast="swap_minus_mixed", metric="pair_weighted_mae_kcal_mol",
                difference=sum(total for total, _ in totals) / sum(n for _, n in totals),
                interval_95_percentile=[percentile(sampled_values, 0.025), percentile(sampled_values, 0.975)],
                draws=draws, bootstrap_seed=seed, resampling_unit="corrected_union_component",
                components=len(groups), pairs=len(truth), prespecified_training_seeds=seeds,
                method="Average each pair's absolute error across prespecified seeds, then bootstrap paired component blocks.",
                interpretation="Sampling interval conditional on these trained seeds; not the full uncertainty over training randomness.")


def completion_gate(run):
    for filename in ("training_complete.json", "test_results.json"):
        if not (run / filename).is_file():
            raise ValueError(f"Refusing to inspect test outcomes before {filename} exists")
    training, test = read_json(run / "training_complete.json"), read_json(run / "test_results.json")
    signature = training["signature"]
    if test["signature"] != signature:
        raise ValueError("Training/test signatures differ")
    plan, completed = signature["plan"], {}
    seeds = plan["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or set(plan["datasets"]) != {"swap", "mixed"}:
        raise ValueError("Expected the prespecified two models and three unique seeds")
    for name in ("swap", "mixed"):
        if len(training["runs"][name]) != len(seeds):
            raise ValueError("Incomplete training summary")
        for seed in seeds:
            directory = run / name / f"seed-{seed}"
            entry = read_json(directory / "complete.json")
            if entry["signature"] != signature or entry["head_sha256"] != digest(directory / "head.pt"):
                raise ValueError("Completed checkpoint/signature mismatch")
            if entry not in training["runs"][name]:
                raise ValueError("Run completion absent from training summary")
            config = read_json(directory / "config.json")
            if config["model"] != name or config["seed"] != seed or config["test_used_for_selection"]:
                raise ValueError("Run identity or selection policy differs")
            completed[name, seed] = entry
    return signature, test, completed


def summarize(run, draws=5000):
    signature, stored_test, completed = completion_gate(run)
    plan, seeds = signature["plan"], signature["plan"]["seeds"]
    manifests = {}
    for name, relative in plan["datasets"].items():
        path = ROOT / relative
        if digest(path) != signature["datasets"][name]:
            raise ValueError("Dataset manifest hash differs from completed training")
        manifests[name] = test_manifest(read_json(path))
    if manifests["swap"] != manifests["mixed"]:
        raise ValueError("Test IDs, sequences, targets or components differ between conditions")
    truth, predictions, per_seed = manifests["swap"], {"swap": {}, "mixed": {}}, {}
    flat, all_parents, all_families, sources = [], [], [], {}
    for name in ("swap", "mixed"):
        per_seed[name] = []
        old_rows = {row["seed"]: row for row in stored_test["results"][name]["seeds"]}
        if set(old_rows) != set(seeds):
            raise ValueError("Stored test summary seeds differ")
        for seed in seeds:
            path = run / name / f"seed-{seed}" / "test_metrics.json"
            record = read_json(path)
            if (record["signature"] != signature or record["seed"] != seed
                    or record["head_sha256"] != completed[name, seed]["head_sha256"]):
                raise ValueError("Prediction provenance differs from completed run")
            values = validate_predictions(record["predictions"], truth)
            predictions[name][seed] = values
            overall, parent_rows, family_rows = score(truth, values)
            for field in ("mae", "rmse"):
                for old in (record["all"], old_rows[seed]):
                    if not math.isclose(overall[field], finite(old[field]), rel_tol=1e-10, abs_tol=1e-10):
                        raise ValueError("Independent metric calculation disagrees with saved results")
            row = dict(model=name, seed=seed, **overall)
            per_seed[name].append(row)
            flat.append(row)
            all_parents.extend(dict(model=name, seed=seed, **r) for r in parent_rows)
            all_families.extend(dict(model=name, seed=seed, **r) for r in family_rows)
            sources[str(path.relative_to(ROOT))] = digest(path)
    aggregate = {}
    for name, rows in per_seed.items():
        aggregate[name] = {field: dict(mean=statistics.mean(r[field] for r in rows),
                                      sd=statistics.stdev(r[field] for r in rows))
                           for field in MEASURES if all(r[field] is not None for r in rows)}
        for statistic in ("mean", "sd"):
            flat.append(dict(model=name, seed=statistic, count=len(truth),
                             parents=rows[0]["parents"], families=rows[0]["families"],
                             **{field: values[statistic] for field, values in aggregate[name].items()}))
    zero, _, _ = score(truth, {pid: 0. for pid in truth})
    flat.append(dict(model="zero_ddg", seed="baseline", **zero))
    report = dict(status="completed_predictions_independently_verified", count=len(truth),
                  parents=zero["parents"], corrected_components=zero["families"],
                  units="kcal/mol", sign_convention="positive_destabilizing",
                  seeds=seeds, per_seed=per_seed, aggregate=aggregate, zero_baseline=zero,
                  paired_comparison=component_bootstrap(truth, predictions, seeds, draws),
                  metric_definitions={"mae": "Pair-weighted mean absolute prediction error.",
                      "parent_macro_mae": "Equal-weight average of per-parent MAE.",
                      "family_macro_mae": "Equal-weight average of corrected-component MAE.",
                      "sign_accuracy": "Exclude exactly zero experimental targets; award half credit to zero predictions.",
                      "seed_aggregation": "Arithmetic mean and sample SD of each seed's metric; no best-test-seed selection."},
                  limitations=["Internal resplit of previously inspected data; not a fresh blind external test.",
                      "Separation is verified under declared family/group/sequence constraints; remote homology is not certified absent.",
                      "ThermoMPNN-D predictions from the old split are not part of this corrected comparison."],
                  provenance=dict(run=str(run), signature=signature, prediction_sha256=sources,
                                  summarizer_sha256=digest(__file__)))
    return report, flat, all_parents, all_families


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Results/family-retrain-20261128")
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args()
    report, rows, parents, families = summarize(args.run.resolve(), args.bootstrap_draws)
    (HERE / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(HERE / "metrics_summary.csv", rows, ["model", "seed", "count", "parents", "families", *MEASURES])
    grouped = ["count", "mae", "rmse", "sign_accuracy", "nonzero_target_count"]
    write_csv(HERE / "per_parent.csv", parents, ["model", "seed", "parent_id", "component", *grouped])
    write_csv(HERE / "per_family.csv", families, ["model", "seed", "component", *grouped])
    print(json.dumps({k: report[k] for k in ("status", "count", "parents", "corrected_components", "aggregate", "paired_comparison")}, indent=2))


if __name__ == "__main__":
    main()
