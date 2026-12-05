"""Score identical frozen swap pairs; descriptive until checkpoint overlap is audited."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent


def rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for index in order[start:stop]:
            result[index] = (start + stop - 1) / 2
        start = stop
    return result


def spearman(targets, predictions):
    if len(targets) < 3 or len(set(targets)) < 2 or len(set(predictions)) < 2:
        return None
    x, y = rank(targets), rank(predictions)
    mx, my = statistics.mean(x), statistics.mean(y)
    denominator = math.sqrt(sum((a - mx)**2 for a in x) * sum((b - my)**2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / denominator


def metrics(rows, predictions):
    errors = [predictions[r["pair_id"]] - float(r["experimental_ddg_kcal_mol"]) for r in rows]
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent_id"]].append(row)
    per_parent = []
    for parent, members in sorted(parents.items()):
        rho = spearman([float(r["experimental_ddg_kcal_mol"]) for r in members], [predictions[r["pair_id"]] for r in members])
        per_parent.append({"parent_id": parent, "count": len(members), "spearman": rho})
    eligible = [r for r in rows if float(r["experimental_ddg_kcal_mol"]) != 0]
    agreement = sum(1 if predictions[r["pair_id"]] * float(r["experimental_ddg_kcal_mol"]) > 0
                    else .5 if predictions[r["pair_id"]] == 0 else 0 for r in eligible)
    correlations = [r["spearman"] for r in per_parent if r["spearman"] is not None]
    return {"count": len(rows), "mae": statistics.mean(abs(e) for e in errors),
            "rmse": math.sqrt(statistics.mean(e * e for e in errors)),
            "median_within_protein_spearman": statistics.median(correlations) if correlations else None,
            "preference_accuracy": agreement / len(eligible) if eligible else None,
            "preference_nonzero_target_count": len(eligible), "preference_zero_prediction_credit": 0.5,
            "within_protein": per_parent}


def main(run, resamples=5000):
    record = json.loads((run / "run_record.json").read_text())
    source = HERE / "inputs/common_swap_test.csv"
    if record["limited_smoke_run"] or record["status"] != "complete" or record["failure_rows"]:
        raise ValueError("Require a completed full run with no failures; do not silently select cases")
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["test_input_sha256"]:
        raise ValueError("Frozen test input hash mismatch")
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    truth = {r["pair_id"]: float(r["experimental_ddg_kcal_mol"]) for r in rows}
    if len(truth) != 1500 or len(rows) != 1500:
        raise ValueError("Unexpected test IDs")
    predictions = {"ours_swap_10k": {r["pair_id"]: float(r["ours_swap_ddg_kcal_mol"]) for r in rows},
                   "ours_mixed_10k": {r["pair_id"]: float(r["ours_mixed_ddg_kcal_mol"]) for r in rows},
                   "thermompnn_d_epistatic": {}, "thermompnn_d_additive": {}, "zero_ddg": {key: 0. for key in truth}}
    with (run / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            model = "thermompnn_d_" + row["mode"]
            pid = row["pair_id"]
            if pid not in truth or model not in predictions or pid in predictions[model]:
                raise ValueError("Unknown/duplicate prediction")
            if abs(float(row["experimental_ddg_kcal_mol"]) - truth[pid]) > 1e-9:
                raise ValueError("Prediction label differs from frozen truth")
            value = float(row["prediction_ddg_kcal_mol"])
            if not math.isfinite(value):
                raise ValueError("Nonfinite prediction")
            predictions[model][pid] = value
    if any(set(p) != set(truth) for p in predictions.values()):
        raise ValueError("Models do not cover identical test IDs")
    scores = {model: metrics(rows, values) for model, values in predictions.items()}
    old = json.loads((HERE / "results/current_heads.json").read_text())
    for model in ("ours_swap_10k", "ours_mixed_10k"):
        for key in ("mae", "rmse", "median_within_protein_spearman"):
            if abs(scores[model][key] - old[model]["all"][key]) > 1e-8:
                raise ValueError("Our recomputed metrics differ from the original results")
    groups = defaultdict(list)
    for row in rows:
        groups[row["homology_group"]].append(row["pair_id"])
    rng = random.Random(137)
    comparisons = []
    for ours in ("ours_swap_10k", "ours_mixed_10k"):
        for baseline in ("thermompnn_d_epistatic", "thermompnn_d_additive"):
            totals = [(sum(abs(predictions[ours][pid] - truth[pid]) - abs(predictions[baseline][pid] - truth[pid]) for pid in members), len(members))
                      for group, members in sorted(groups.items())]
            draws = []
            for _ in range(resamples):
                sampled = rng.choices(totals, k=len(totals))
                draws.append(sum(v for v, n in sampled) / sum(n for v, n in sampled))
            draws.sort()
            comparisons.append({"ours": ours, "baseline": baseline,
                "mae_difference_ours_minus_baseline": scores[ours]["mae"] - scores[baseline]["mae"],
                "paired_group_bootstrap_95_percentile_interval": [draws[int(.025 * resamples)], draws[min(resamples - 1, int(.975 * resamples))]]})
    report = {"status": "descriptive_overlap_unverified", "count": len(rows), "parents": len({r["parent_id"] for r in rows}),
              "homology_groups": len(groups), "elapsed_inference_seconds": record["elapsed_seconds"],
              "models": scores, "mae_comparisons": comparisons,
              "bootstrap": {"resamples": resamples, "seed": 137, "unit": "inherited_homology_group", "confidence": .95},
              "limitations": "Supervised ThermoMPNN training overlap remains unknown. Bootstrap addresses sampling uncertainty, not leakage; only one trained seed/member is represented."}
    (run / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (run / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["model", "count", "mae", "rmse", "median_within_protein_spearman", "preference_accuracy"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"model": model, **{key: value[key] for key in fields[1:]}} for model, value in scores.items())
    print(json.dumps({"models": {m: {k: v[k] for k in ("count", "mae", "rmse", "median_within_protein_spearman", "preference_accuracy")} for m, v in scores.items()},
                      "mae_comparisons": comparisons, "overlap": "unverified"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results/full_cpu_member1")
    parser.add_argument("--resamples", type=int, default=5000)
    args = parser.parse_args()
    if not args.run.resolve().is_relative_to(HERE) or args.resamples < 100:
        parser.error("Use a comparison-local run and at least 100 resamples")
    main(args.run.resolve(), args.resamples)
