"""Recompute all matched screened-cohort heads against frozen ProteinMPNN.

Read-only for canonical publications; emits a separate retrospective audit.
Run with Python's standard library: python -B Analysis/final_report_audit/compare_frozen.py
"""
import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2],
                    help="Repository containing the canonical Analysis directories.")
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent,
                    help="Directory for regenerated audit results.")
parser.add_argument("--historical-spearman", type=Path,
                    default=Path(__file__).resolve().parent / "historical/exploratory_spearman.json",
                    help="Small archived reference used only to check the earlier 173 local-rank contrast.")
args = parser.parse_args()
REPO = args.repo_root.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
HISTORICAL_SPEARMAN = args.historical_spearman.resolve()
sys.path.insert(0, str(REPO / "Analysis/local_heads"))
from local_metrics import (aggregate_seed_metrics, paired_bootstrap, percentile,
                           require_close, score, validate_predictions, validate_truth)

SEEDS = (137, 271, 409)
DRAWS = 10000
BOOTSTRAP_SEED = 137


def source_key(path):
    """Keep provenance portable, including when outputs are outside the checkout."""
    return (path.relative_to(REPO).as_posix() if path.is_relative_to(REPO)
            else "audit-output/" + path.name)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired_rho(truth, left_parent_metrics, frozen_parent_metrics):
    frozen = {r["parent_id"]: r["spearman"] for r in frozen_parent_metrics
              if r["spearman"] is not None}
    left = {seed: {r["parent_id"]: r["spearman"] for r in rows
                   if r["spearman"] is not None}
            for seed, rows in left_parent_metrics.items()}
    if any(set(values) != set(frozen) for values in left.values()):
        raise ValueError("Spearman eligibility differs; do not silently change cohort")
    parent_components = {r["parent_id"]: r["component"] for r in truth.values()}
    components = sorted(set(parent_components.values()))
    by_component = {component: sorted(p for p in frozen if parent_components[p] == component)
                    for component in components}

    def statistic(blocks):
        parents = [p for component in blocks for p in by_component[component]]
        if not parents:
            return None
        return (statistics.mean(statistics.median(left[s][p] for p in parents) for s in SEEDS)
                - statistics.median(frozen[p] for p in parents))

    rng = random.Random(BOOTSTRAP_SEED)
    draws = [statistic(rng.choices(components, k=len(components))) for _ in range(DRAWS)]
    valid = sorted(v for v in draws if v is not None)
    if not valid:
        raise ValueError("No eligible bootstrap draws")
    return dict(difference=statistic(components),
                interval_95=[percentile(valid, .025), percentile(valid, .975)],
                eligible_parents=sorted(frozen), draws_valid=len(valid),
                draws_without_eligible_parents=len(draws)-len(valid),
                exclusions={str(s): {r["parent_id"]: r["spearman_exclusions"]
                            for r in rows if r["spearman"] is None}
                            for s, rows in left_parent_metrics.items()})


def main():
    local = REPO / "Analysis/local_heads"
    added = REPO / "Analysis/swap173"
    source_paths = [local / "heldout_pairs.csv", local / "heldout_predictions.csv",
                    local / "results_summary.json", local / "contrasts.csv",
                    local / "local_metrics.py", added / "heldout_predictions.csv",
                    added / "results_summary.json", added / "contrasts.csv",
                    HISTORICAL_SPEARMAN]
    truth = validate_truth(r for r in read_csv(local / "heldout_pairs.csv") if r["split"] == "test")
    assert len(truth) == 885
    historical = json.loads((local / "results_summary.json").read_text(encoding="utf-8"))
    latest = json.loads((added / "results_summary.json").read_text(encoding="utf-8"))
    original_contrasts = read_csv(local / "contrasts.csv") + read_csv(added / "contrasts.csv")
    originals = {row["left"]: row for row in original_contrasts if row["right"] == "frozen"}
    by_run = defaultdict(list)
    for row in read_csv(local / "heldout_predictions.csv"):
        if row["split"] != "test":
            continue
        row = dict(row)
        if row["run_id"] != "frozen":
            row["run_id"] = "features149/" + row["run_id"]
        by_run[row["run_id"]].append(row)
    added_frozen = []
    for row in read_csv(added / "heldout_predictions.csv"):
        if row["split"] != "test":
            continue
        if row["run_id"] == "frozen":
            added_frozen.append(row)
        elif row["run_id"].startswith("features173/"):
            by_run[row["run_id"]].append(row)
    predictions = {}
    for run, rows in by_run.items():
        predictions[run] = validate_predictions([dict(r, prediction=r["canonical_score"]) for r in rows], truth)
        for row in rows:
            if row.get("native_q"):
                require_close(float(row["canonical_score"]), -float(row["native_q"]), "canonical native sign", 1e-9)
    frozen = predictions["frozen"]
    frozen_latest = validate_predictions([dict(r, prediction=r["canonical_score"]) for r in added_frozen], truth)
    max_frozen_difference = max(abs(frozen[p]-frozen_latest[p]) for p in truth)
    for pid in truth:
        require_close(frozen[pid], frozen_latest[pid], "matching frozen references", 2e-7)
        assert (frozen[pid] > 0) == (frozen_latest[pid] > 0)
    frozen_metrics, frozen_parents, _ = score(truth, frozen)
    models = sorted({r.rsplit("/seed-", 1)[0] for r in predictions if r != "frozen"})
    assert len(models) == 12 and len(predictions) == 37
    csv_rows, detailed = [], {}
    for model in models:
        width = int(model.split("/")[0].replace("features", ""))
        native_key = model.removeprefix("features149/") if width == 149 else model
        canonical = (historical if width == 149 else latest)["models"][native_key]
        fitted = {s: predictions[f"{model}/seed-{s}"] for s in SEEDS}
        seed_metrics, parent_metrics = [], {}
        for s in SEEDS:
            overall, parents, _ = score(truth, fitted[s], regression="/regression/" in model)
            seed_metrics.append(overall)
            parent_metrics[s] = parents
        aggregate = aggregate_seed_metrics(seed_metrics)
        for metric in ("parent_then_family_accuracy", "median_within_parent_spearman"):
            require_close(aggregate[metric]["mean"], canonical["aggregate"][metric]["mean"], model+metric)
        contrast = paired_bootstrap(truth, fitted, {s: frozen for s in SEEDS}, list(SEEDS),
                                    draws=DRAWS, seed=BOOTSTRAP_SEED)
        existing = originals.get(native_key)
        if existing:
            for field, value in (("difference", contrast["difference"]),
                                 ("lower_95", contrast["interval_95_percentile"][0]),
                                 ("upper_95", contrast["interval_95_percentile"][1])):
                require_close(value, existing[field], "existing contrast " + model + field, 1e-8)
        rho = paired_rho(truth, parent_metrics, frozen_parents)
        if model == "features173/swap/ranking/local_mean":
            prior = json.loads(source_paths[-1].read_text(encoding="utf-8"))
            require_close(rho["difference"], prior["difference"], "prior Spearman audit")
            for actual, expected in zip(rho["interval_95"], prior["percentile_95"]):
                require_close(actual, expected, "prior Spearman interval")
        primary = model in ("features149/swap/ranking/local_attention", "features173/swap/ranking/local_mean")
        row = dict(model=model, feature_width=width, objective=model.split("/")[2],
                   head=model.split("/")[3], primary_in_original_campaign=primary,
                   accuracy_contrast_status="existing_published" if existing else "new_retrospective_secondary",
                   accuracy_percent=100*aggregate["parent_then_family_accuracy"]["mean"],
                   accuracy_sd_percentage_points=100*aggregate["parent_then_family_accuracy"]["sd"],
                   frozen_accuracy_percent=100*frozen_metrics["parent_then_family_accuracy"],
                   accuracy_difference_percentage_points=contrast["difference_percentage_points"],
                   accuracy_lower_95_percentage_points=contrast["interval_95_percentage_points"][0],
                   accuracy_upper_95_percentage_points=contrast["interval_95_percentage_points"][1],
                   median_parent_spearman=aggregate["median_within_parent_spearman"]["mean"],
                   frozen_median_parent_spearman=frozen_metrics["median_within_parent_spearman"],
                   spearman_difference=rho["difference"], spearman_lower_95=rho["interval_95"][0],
                   spearman_upper_95=rho["interval_95"][1],
                   spearman_contrast_status="retrospective_secondary_pointwise",
                   test_pairs=885, test_parents=20, spearman_eligible_parents=len(rho["eligible_parents"]),
                   heldout_components=8, fitted_seeds=3, bootstrap_draws=DRAWS)
        csv_rows.append(row)
        detailed[model] = dict(summary=row, seed_metrics=seed_metrics,
                               accuracy_contrast=contrast, spearman_contrast=rho)
    with (OUT / "all_heads_vs_frozen.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    result = dict(status="completed_reanalysis_no_training_or_new_inference",
                  cohort="corrected_screened_885", test_pairs=885, test_parents=20,
                  hssp_families=8, corrected_components=8, seeds=list(SEEDS),
                  frozen_baseline=frozen_metrics,
                  original_frozen_reference_max_absolute_difference=max_frozen_difference,
                  original_accuracy_contrasts_reproduced=sum(r["accuracy_contrast_status"] == "existing_published" for r in csv_rows),
                  new_secondary_accuracy_contrasts=sum(r["accuracy_contrast_status"] != "existing_published" for r in csv_rows),
                  accuracy_definition="Mean across three fitted seeds of accuracy weighted within parent, then HSSP family, then equally across families. Tie tolerance 1e-8 receives half credit. Predictions are not ensembled across seeds.",
                  spearman_definition="Signed target versus signed canonical score within each parent; at least 20 pairs and nonconstant vectors. Seed-specific median across the same 11 eligible parents, then mean across seeds. Not absolute effect magnitude or kcal/mol calibration.",
                  bootstrap_definition="10,000 paired draws of 8 intact corrected components with replacement using Python random.Random(137); all nested families, parents and three fitted seeds retained. Spearman recomputes medians with repeated parents when their component is repeated.",
                  limitations="Retrospective, pointwise unadjusted intervals conditional on these fitted seeds and only eight previously inspected test components. Existing primary comparisons remain fixed. All 12 accuracy and all 12 Spearman intervals include zero. This audit covers the matched 885 cohort, not the separate full 1500 or Kirti family-CV/mixed campaigns.",
                  sources={source_key(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  models=detailed)
    assert all(r["accuracy_lower_95_percentage_points"] <= 0 <= r["accuracy_upper_95_percentage_points"] for r in csv_rows)
    assert all(r["spearman_lower_95"] <= 0 <= r["spearman_upper_95"] for r in csv_rows)
    (OUT / "all_heads_vs_frozen.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for r in csv_rows:
        print(f'{r["model"]}: accuracy {r["accuracy_percent"]:.4f}%; delta {r["accuracy_difference_percentage_points"]:+.4f} pp [{r["accuracy_lower_95_percentage_points"]:+.4f}, {r["accuracy_upper_95_percentage_points"]:+.4f}]; rho {r["median_parent_spearman"]:.4f}, delta {r["spearman_difference"]:+.4f} [{r["spearman_lower_95"]:+.4f}, {r["spearman_upper_95"]:+.4f}]')
    print(f'Existing accuracy contrasts reproduced: {result["original_accuracy_contrasts_reproduced"]}; new secondary contrasts: {result["new_secondary_accuracy_contrasts"]}')
    print(OUT / "all_heads_vs_frozen.csv")


if __name__ == "__main__":
    main()
