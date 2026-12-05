"""Retrospective paired 149-feature regression-versus-zero analysis.

Uses saved predictions and the canonical standard-library metric helper.
Writes only the requested output directory. No training or model inference occurs.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2],
                    help="Repository containing the canonical Analysis directories.")
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent,
                    help="Directory for regenerated audit results.")
args = parser.parse_args()
REPO = args.repo_root.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
BASE = REPO / "Analysis/local_heads"
sys.path.insert(0, str(BASE))
from local_metrics import (paired_bootstrap, require_close, score,
                           validate_predictions, validate_truth)

SEEDS = [137, 271, 409]
DRAWS = 10000
BOOTSTRAP_SEED = 137


def source_key(path):
    """Keep provenance portable, including when outputs are outside the checkout."""
    return (path.relative_to(REPO).as_posix() if path.is_relative_to(REPO)
            else "audit-output/" + path.name)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    source_paths = [BASE / name for name in (
        "heldout_pairs.csv", "heldout_predictions.csv", "local_metrics.py",
        "results_summary.json", "checkpoint_registry.json", "validation_selection.json")]
    truth = validate_truth(r for r in rows(source_paths[0]) if r["split"] == "test")
    assert len(truth) == 885
    assert len({r["parent_id"] for r in truth.values()}) == 20
    assert len({r["component"] for r in truth.values()}) == 8
    by_run = defaultdict(list)
    for row in rows(source_paths[1]):
        if row["split"] == "test" and "/regression/" in row["run_id"]:
            require_close(row["canonical_score"], row["regression_prediction"], "regression orientation")
            require_close(float(row["canonical_score"]), -float(row["native_q"]), "native versus canonical score")
            by_run[row["run_id"]].append(dict(row, prediction=row["regression_prediction"]))
    predictions = {run: validate_predictions(value, truth) for run, value in by_run.items()}
    assert len(predictions) == 12
    models = sorted({run.rsplit("/seed-", 1)[0] for run in predictions})
    assert len(models) == 4
    published = json.loads(source_paths[3].read_text(encoding="utf-8"))
    baseline = {pid: 0.0 for pid in truth}
    zero_mae = score(truth, baseline, regression=True)[0]["mae"]
    require_close(zero_mae, published["zero_ddg_baseline"]["mae"], "published zero MAE")
    detailed, summary_rows = {}, []
    for model in models:
        fitted = {seed: predictions[f"{model}/seed-{seed}"] for seed in SEEDS}
        per_seed = {seed: score(truth, pred, regression=True)[0]["mae"]
                    for seed, pred in fitted.items()}
        mean_mae, sd_mae = statistics.mean(per_seed.values()), statistics.stdev(per_seed.values())
        canonical = published["models"][model]["aggregate"]["mae"]
        require_close(mean_mae, canonical["mean"], "published model MAE")
        require_close(sd_mae, canonical["sd"], "published model MAE SD")
        contrast = paired_bootstrap(truth, fitted, {s: baseline for s in SEEDS}, SEEDS,
                                    metric="mae", draws=DRAWS, seed=BOOTSTRAP_SEED)
        require_close(contrast["difference"], mean_mae-zero_mae, "paired MAE point estimate")
        row = dict(model=model, model_mae_mean=mean_mae, model_mae_sample_sd=sd_mae,
                   zero_mae=zero_mae, difference_model_minus_zero=contrast["difference"],
                   lower_95=contrast["interval_95_percentile"][0],
                   upper_95=contrast["interval_95_percentile"][1], units="kcal/mol",
                   metric="pair_weighted_mae", test_pairs=885, test_parents=20,
                   corrected_components=8, fitted_seeds=3, bootstrap_draws=DRAWS,
                   bootstrap_seed=BOOTSTRAP_SEED, status="retrospective_secondary_pointwise")
        summary_rows.append(row)
        detailed[model] = dict(summary=row, per_seed_mae=per_seed, contrast=contrast)
    csv_path = OUT / "regression_vs_zero.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    registry = json.loads(source_paths[4].read_text(encoding="utf-8"))
    parameters = {head: sorted({run["parameters"] for run in registry["runs"] if run["head"] == head})
                  for head in ("whole_chain_mean", "local_mean", "local_attention")}
    assert parameters == {"whole_chain_mean": [13824], "local_mean": [13824], "local_attention": [26432]}
    primary = next(c for c in published["contrasts"] if c["primary"])
    family_deltas = {family: 100*delta for family, delta in primary["family_mean_seed_differences"].items()}
    result = dict(status="completed_reanalysis_saved_predictions_only", report_date="2026-12-05",
                  cohort="corrected_screened_885", seeds=SEEDS,
                  direction="Negative model-minus-zero MAE differences favor the learned regression head.",
                  inference="Paired 95% percentile intervals from 10,000 draws of eight intact corrected components with replacement, bootstrap seed137. All nested pairs and three fitted seeds retained together. MAE remains pair-weighted. Pointwise, unadjusted, retrospective, and conditional on fitted seeds.",
                  scope="Only the four 149-feature regression configurations. Does not fit a calibration for frozen ProteinMPNN and does not provide kcal/mol error for ranking or frozen likelihood scores.",
                  models=detailed, trainable_parameters=parameters,
                  primary_149_attention_family_difference_percentage_points=family_deltas,
                  primary_149_attention_family_wins=sum(v>0 for v in family_deltas.values()),
                  primary_149_attention_family_losses=sum(v<0 for v in family_deltas.values()),
                  sources={source_key(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())
    (OUT / "regression_vs_zero.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(results=summary_rows, trainable_parameters=parameters,
                         primary_family_min=min(family_deltas.items(), key=lambda item:item[1]),
                         primary_family_max=max(family_deltas.items(), key=lambda item:item[1])), indent=2))


if __name__ == "__main__":
    main()
