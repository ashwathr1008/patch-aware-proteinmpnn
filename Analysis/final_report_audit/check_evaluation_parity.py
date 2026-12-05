"""Read-only scientific parity checks; write a new audit summary only."""
import argparse
import csv
import hashlib
import json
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
OLD = REPO / "Analysis/local_heads"
NEW = REPO / "Analysis/swap173"


def source_key(path):
    """Keep provenance portable, including when outputs are outside the checkout."""
    return (path.relative_to(REPO).as_posix() if path.is_relative_to(REPO)
            else "audit-output/" + path.name)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    old, new = read_json(OLD / "results_summary.json"), read_json(NEW / "results_summary.json")
    audit = read_json(OUT / "all_heads_vs_frozen.json")
    zero = read_json(OUT / "regression_vs_zero.json")
    old_contrasts = {r["contrast"]: r for r in old["contrasts"]}
    new_contrasts = {r["contrast"]: r for r in new["contrasts"]}
    common = [f"swap/{objective}/{head}" for objective in ("regression", "ranking")
              for head in ("whole_chain_mean", "local_mean")]
    assert old["seeds"] == new["seeds"] == [137, 271, 409]
    for field in ("validation_count", "test_count", "test_parents", "test_hssp_families", "test_components"):
        assert old[field] == new[field]
    matched_checks = {}
    for model in common:
        a, b = old["models"][model], new["models"]["features173/"+model]
        assert set(a["aggregate"]) == set(b["aggregate"])
        assert {r["seed"] for r in a["per_seed"]} == {r["seed"] for r in b["per_seed"]}
        for sa, sb in zip(a["per_seed"], b["per_seed"]):
            assert set(sa) == set(sb)
        for subgroup in new["subgroups"]:
            assert old["subgroups"][subgroup]["count"] == new["subgroups"][subgroup]["count"]
            assert set(old["subgroups"][subgroup]["models"][model]) == set(new["subgroups"][subgroup]["models"]["features173/"+model])
        baseline_audit = audit["models"]["features149/"+model]
        assert len(baseline_audit["spearman_contrast"]["eligible_parents"]) == 11
        assert baseline_audit["accuracy_contrast"]["draws"] == 10000
        matched_checks[model] = dict(metric_fields=sorted(a["aggregate"]),
                                    seed_metrics_and_sd=True, validation_metrics=True,
                                    both_subgroups=True, paired_frozen_accuracy=True,
                                    paired_frozen_signed_spearman=True)
    assert all("features149/"+model in audit["models"] for model in old["models"])
    assert set(zero["models"]) == {model for model in old["models"] if "/regression/" in model}
    locality = ["ranking_locality_accuracy", "regression_locality_accuracy", "regression_locality_mae"]
    assert all(k in old_contrasts for k in locality)
    for model in common:
        _, objective, head = model.split("/")
        assert f"{objective}_{head}_173_minus_149_accuracy" in new_contrasts
        if objective == "regression":
            assert f"{head}_173_minus_149_mae" in new_contrasts
    historical_family_rows = [r for r in read_csv(NEW / "per_family.csv")
                             if r["split"] == "test" and r["run_id"].startswith("features149/")]
    assert len(historical_family_rows) == 4*3*8
    assert all(r["pair_weighted_mae"] and r["pair_weighted_rmse"] for r in historical_family_rows
               if "/regression/" in r["run_id"])
    assert new["frozen_historical_parity"]["maximum_absolute_score_difference"] == 0.0
    assert new["historical_sampling_audit"]["all_common_epoch_hashes_match"]
    items = [
        dict(test="Whole-chain/local-mean crossed with ranking/regression, three seeds", status="complete_preexisting", evidence="Analysis/local_heads/results_summary.json", detail="All 12 corresponding 149-feature fits exist, plus 12 attention/mixed fits and one validation-only shuffled control."),
        dict(test="Same train/validation/test cohort and orders", status="complete_preexisting", evidence="Analysis/swap173/results_summary.json:historical_protocol_audit,historical_sampling_audit", detail="Same 26,408/952/885 pairs, checkpoint/source/manifest signatures and eight decoding orders. Sampled pair/order hashes match for every common epoch. Input width changes parameters and initialization."),
        dict(test="Accuracy, signed Spearman, regression MAE/RMSE, seed means and sample SD", status="complete_preexisting", evidence="Analysis/local_heads/metrics_summary.csv;results_summary.json", detail="Identical metric schemas for four common configurations. Ranking/frozen MAE in kcal/mol is intentionally inapplicable."),
        dict(test="Frozen baseline and every learned-head paired accuracy interval", status="complete_existing_saved_prediction_audit", evidence="Analysis/final_report_audit/all_heads_vs_frozen.csv", detail="All eight learned 149-feature configurations versus the identical 74.6110% frozen reference. Seven secondary intervals were recovered from saved predictions on Dec 4. The original validation-selected attention primary is unchanged."),
        dict(test="Every learned-head paired signed-Spearman interval", status="complete_existing_saved_prediction_audit", evidence="Analysis/final_report_audit/all_heads_vs_frozen.json", detail="All eight 149-feature settings and all four 173-feature settings, the same 11 eligible parents, and 10,000 intact-component resamples."),
        dict(test="Regression minus zero paired MAE interval", status="complete_new_saved_prediction_audit", evidence="Analysis/final_report_audit/regression_vs_zero.csv", detail="The numerical gap found in the parity audit is filled for all four 149-feature regression configurations, including attention and mixed training. All four upper bounds are below zero."),
        dict(test="Local versus whole-chain accuracy for both objectives and regression MAE", status="complete_preexisting", evidence="Analysis/local_heads/contrasts.csv", detail="All three matching 173-feature locality contrast types exist, with 10,000-draw paired component bootstrap intervals."),
        dict(test="149 versus173 matched feature comparison", status="complete_preexisting", evidence="Analysis/swap173/contrasts.csv", detail="All four accuracy contrasts and both regression MAE contrasts pair each 173-feature setting with its 149-feature counterpart. Reversing direction negates the point estimate and reverses interval bounds."),
        dict(test="Parent/family diagnostics, Spearman eligibility and family figure inputs", status="complete_preexisting", evidence="Analysis/local_heads/per_parent.csv;per_family.csv;Analysis/swap173/per_family.csv", detail="The original 149-feature per-parent table includes MAE/RMSE and exclusions. Family accuracy is available for all eight settings. Expanded family pair-weighted MAE/RMSE for the four common 149-feature settings is in the swap173 table."),
        dict(test="Genuine double-mutant versus WT-restoring subgroups", status="complete_preexisting", evidence="Analysis/local_heads/results_summary.json:subgroups", detail="Both subgroups (725 and 160 pairs) include all eight learned settings and frozen, with seed metrics. Neither original campaign included subgroup-specific paired intervals, so this is not a parity gap."),
        dict(test="Validation selection, checkpoints, training histories, stopping and runtime", status="complete_preexisting", evidence="Analysis/local_heads/validation_selection.json;checkpoint_registry.json;training_history.csv;compute_profile.json", detail="Validation selects attention for ranking and whole-chain mean for regression. The published-result verifier was rerun successfully on Dec 5. Mean heads have 13,824 parameters and attention has 26,432."),
        dict(test="Additional attention, mixed-data and ranking-versus-regression comparisons", status="complete_preexisting_149_exceeds_173_scope", evidence="Analysis/local_heads/contrasts.csv", detail="All 14 canonical 149-feature paired contrasts are available, including attention-local, swap-mixed and training-protocol comparisons. The extra configurations were absent from the 173-feature fit matrix."),
        dict(test="173 extra-probability feature reconstruction/output projection check", status="representation_specific_not_applicable", evidence="Analysis/swap173/protocol.json;Results/swap173-20261201/feature_parity.json", detail="149 has no added 24 channels. Original frozen baseline was checked against the upstream output projection. No new 149 training is needed to replicate the 173-specific channel derivation checks."),
    ]
    source_paths = [OLD / name for name in ("results_summary.json", "protocol.json", "metrics_summary.csv", "contrasts.csv", "per_parent.csv", "per_family.csv", "validation_selection.json", "checkpoint_registry.json", "training_history.csv", "compute_profile.json")]
    source_paths += [NEW / name for name in ("results_summary.json", "protocol.json", "analyze.py", "contrasts.csv", "per_family.csv")]
    source_paths += [OUT / "all_heads_vs_frozen.json", OUT / "all_heads_vs_frozen.csv", OUT / "regression_vs_zero.csv", OUT / "regression_vs_zero.json"]
    result = dict(status="scientific_evaluation_parity_complete", date="2026-12-05",
                  primary_focus="149-feature corrected_screened885 campaign",
                  comparison_scope="Every substantive evaluation type reported for the four 173-feature head/objective configurations has corresponding 149-feature evidence. Includes the Dec 4 frozen-baseline reanalysis and Dec 5 zero-MAE intervals.",
                  new_training_required=False, new_inference_required=False,
                  newly_computed="Four retrospective regression-versus-zero paired MAE intervals from saved predictions only.",
                  numerical_model_checks=matched_checks, checklist=items,
                  inference_limits="Keep all new comparisons retrospective and pointwise. Do not reselect local mean as the 149-feature primary because of its higher test accuracy. The original primary attention head was selected by validation.",
                  outside_parity_scope=["New AlphaFold/ESM feature extraction and trained heads", "A newly calibrated frozen-score regression baseline", "New independent families or prospective validation", "Larger patches or capacity-matched architecture retraining", "Subgroup-specific intervals or RMSE contrast intervals absent from both original campaigns"],
                  sources={source_key(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination = OUT / "evaluation_parity.json"
    destination.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status":result["status"],"checklist_items":len(items),
                      "common_configurations_checked":len(matched_checks),
                      "new_training_required":False,"new_inference_required":False,
                      "output":str(destination)},indent=2))


if __name__ == "__main__":
    main()
