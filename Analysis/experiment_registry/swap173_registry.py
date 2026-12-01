"""Add the completed December 1 study without duplicating historical fits.

Only the four newly fitted aggregate settings are added. Joining the existing
corrected group requires immutable publication identities and explicit matching
cohort, order, seed, implementation and sampled-schedule evidence.
"""
import csv
from collections import defaultdict
import hashlib
import json
import math

SWAP173_COMMIT = "1d996b5c357eabf17cbed37d222ffdf3122f2ac9"
STUDY = "Analysis/swap173"
EXPERIMENT = "corrected_swap173"
GROUP = "corrected_screened_885"
SEEDS = [137, 271, 409]
HEADS = ("whole_chain_mean", "local_mean")
OBJECTIVES = ("regression", "ranking")
PINS = {
    "publication_manifest.json": "94bf6ea949d23068e78caa49ffc912e7880c25b6151cf43a0d06afab8ba05f95",
    "protocol.json": "ac27bf442abb718d509d9683dae3bec3736281ee3191401ee31adb2530f509d0",
    "verification.json": "086ecd93e23e6324c4fb333f042ae76dbb8e7aa783ae0d9fbb4ffcdf9bf45744",
}


def verify_file(root, sources, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Swap173 evidence path escapes repository")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError("Swap173 evidence checksum differs: " + relative)
    sources[relative] = dict(sha256=actual, bytes=len(data))
    return data


def expected_runs():
    return {f"swap/{objective}/{head}/seed-{seed}" for objective in OBJECTIVES for head in HEADS for seed in SEEDS}


def verify_compatibility(report, protocol, historical_manifest, historical_frozen, verification):
    if report["status"] != "completed_twelve_swap173_fits_independently_verified" or report["primary_fits"] != 12:
        raise ValueError("Swap173 completion evidence missing")
    if report["historical_comparison_fits"] != 12 or report["seeds"] != SEEDS or report["primary_head"] != "local_mean":
        raise ValueError("Swap173 prespecified fit matrix differs")
    counts = (report["training_count"], report["validation_count"], report["test_count"],
              report["test_parents"], report["test_hssp_families"], report["test_components"])
    if counts != (26408, 952, 885, 20, 8, 8):
        raise ValueError("Swap173 cohort differs from corrected comparison group")
    signature = report["source_signature"]
    old = historical_frozen["signature"]
    if signature["datasets"]["swap"] != historical_manifest["source_dataset_sha256"]["swap"] or signature["datasets"]["swap"] != old["datasets"]["swap"]:
        raise ValueError("Swap173 exact historical cohort identity differs")
    if signature["protocol_sha256"] != PINS["protocol.json"] or protocol["cohort"]["manifest_sha256"] != signature["datasets"]["swap"]:
        raise ValueError("Swap173 protocol/cohort signature differs")
    for key in ("checkpoint_sha256", "source_sha256"):
        if signature[key] != old[key]:
            raise ValueError("Swap173 frozen ProteinMPNN identity differs")
    fields = ("seeds", "orders", "order_seed", "maximum_epochs", "batch_size", "hidden_width",
              "attention_heads", "objectives", "device", "threads")
    audit = report["historical_protocol_audit"]
    for key in fields:
        if signature["plan"][key] != old["plan"][key] or audit["matching_plan_fields"][key] != old["plan"][key]:
            raise ValueError("Swap173 historical order/seed/training convention differs: " + key)
    if signature["plan"]["orders"] != 8 or signature["plan"]["seeds"] != SEEDS or signature["feature_standardization"] != "none":
        raise ValueError("Swap173 input/order/seed convention differs")
    for name, expected in old["code"].items():
        if signature["code"].get("scorer/" + name) != expected or audit["matching_shared_code_sha256"].get(name) != expected:
            raise ValueError("Swap173 shared training implementation differs")
    schedules = report["historical_sampling_audit"]
    if not schedules["all_common_epoch_hashes_match"] or set(schedules["runs"]) != expected_runs():
        raise ValueError("Swap173 matched sampling evidence missing")
    for run in schedules["runs"].values():
        if run["matching_common_epochs"] != min(run["epochs_173"], run["epochs_149"]) or run["first_epoch"] != 1:
            raise ValueError("Swap173 common sampling epochs incomplete")
    parity = report["frozen_historical_parity"]
    if parity["pairs"] != 885 or parity["maximum_absolute_score_difference"] != 0 or not parity["identical_ranking_decisions"]:
        raise ValueError("Swap173 matching frozen reference not verified")
    if verification["status"] != "passed" or verification["fit_count"] != 12 or verification["checkpoint_files_safely_loaded"] != 24:
        raise ValueError("Swap173 independent checkpoint verification missing")
    for key in ("selected_weights_equal_resume_best_state", "stopping_histories_replayed",
                "common_epoch_sampling_matches_historical_149", "frozen_decisions_unchanged"):
        if verification[key] is not True:
            raise ValueError("Swap173 independent verification failed: " + key)
    if verification["independent_numerical_review"]["maximum_discrepancy"] != 0 or verification["git_byte_mismatches"]:
        raise ValueError("Swap173 numerical/Git artifact verification failed")
    expected_models = {f"features{width}/swap/{objective}/{head}" for width in (149, 173)
                       for objective in OBJECTIVES for head in HEADS}
    if set(report["models"]) != expected_models:
        raise ValueError("Swap173 model coverage differs")
    for name, model in report["models"].items():
        width = int(name.split("/")[0].removeprefix("features"))
        if model["input_width"] != width or [s["seed"] for s in model["per_seed"]] != SEEDS:
            raise ValueError("Swap173 input width/seed coverage differs")
        if model["objective"] == "ranking" and any(k in model["aggregate"] for k in ("mae", "rmse")):
            raise ValueError("Swap173 uncalibrated ranking score assigned energy error")
        if model["objective"] == "regression" and not all(k in model["aggregate"] for k in ("mae", "rmse")):
            raise ValueError("Swap173 regression energy metrics missing")


def verify_pair_coverage(root):
    """Compare every published new/historical prediction's truth to old inputs."""
    truth = {}
    with (root / "Analysis/local_heads/heldout_pairs.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["split"], row["pair_id"]
            if key in truth:
                raise ValueError("Duplicate historical held-out pair")
            truth[key] = (row["parent_id"], row["hssp_family"], row["component"], float(row["target"]))
    expected = {split: {pid for s, pid in truth if s == split} for split in ("validation", "test")}
    if {s: len(v) for s, v in expected.items()} != {"validation": 952, "test": 885}:
        raise ValueError("Historical held-out pair count differs")
    seen = defaultdict(set)
    with (root / STUDY / "heldout_predictions.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["split"], row["pair_id"]
            value = (row["parent_id"], row["hssp_family"], row["component"], float(row["target"]))
            if truth.get(key) != value or not math.isfinite(float(row["canonical_score"])):
                raise ValueError("Swap173 paired held-out truth/score differs")
            run_key = row["split"], row["run_id"]
            if row["pair_id"] in seen[run_key]:
                raise ValueError("Swap173 duplicate held-out prediction")
            seen[run_key].add(row["pair_id"])
    run_ids = {f"features{width}/{run}" for width in (149, 173) for run in expected_runs()}
    keys = {(split, run) for split in expected for run in run_ids} | {("test", "frozen")}
    if set(seen) != keys or any(pairs != expected[split] for (split, _), pairs in seen.items()):
        raise ValueError("Swap173 paired held-out coverage differs")


def apply_swap173(root, sources, read, make_row, rows, experiments):
    pinned = {name: json.loads(verify_file(root, sources, STUDY + "/" + name, sha)) for name, sha in PINS.items()}
    manifest, protocol, verification = (pinned[key] for key in ("publication_manifest.json", "protocol.json", "verification.json"))
    if manifest["primary_fits"] != 12 or manifest["test_opened_only_after_all_fit_checks"] is not True:
        raise ValueError("Swap173 publication fit/test gate differs")
    for name, expected in manifest["exports"].items():
        if "/" in name or "\\" in name:
            raise ValueError("Swap173 export must be a direct child")
        verify_file(root, sources, STUDY + "/" + name, expected)
    for name, expected in manifest["code_sha256"].items():
        path = STUDY + "/analyze.py" if name == "analyze.py" else "Analysis/local_heads/local_metrics.py" if name == "local_metrics.py" else None
        if path is None:
            raise ValueError("Unexpected swap173 analysis dependency")
        verify_file(root, sources, path, expected)
    report = read(STUDY + "/results_summary.json")
    historical_manifest = json.loads(verify_file(root, sources, "Analysis/local_heads/publication_manifest.json", manifest["historical_publication_sha256"]))
    for name, expected in historical_manifest["exports"].items():
        verify_file(root, sources, "Analysis/local_heads/" + name, expected)
    historical = read(STUDY + "/historical_frozen_source.json")
    verify_compatibility(report, protocol, historical_manifest, historical, verification)
    for artifact in report["source_artifacts"]:
        verify_file(root, sources, artifact["path"], artifact["sha256"])
    for name, expected in report["source_signature"]["code"].items():
        verify_file(root, sources, "Code/" + name, expected)
    verify_pair_coverage(root)
    if manifest["source_selection_sha256"] != report["selection_sha256"]:
        raise ValueError("Swap173 validation-selection identity differs")
    existing = {r["model"]: r for r in rows if r["comparison_group"] == GROUP}
    # Reuse the existing historical settings and reference rows unchanged.
    for objective in OBJECTIVES:
        for head in HEADS:
            prior = report["models"][f"features149/swap/{objective}/{head}"]["aggregate"]
            old = existing[f"ours_screened/swap/{objective}/{head}"]
            for column, key in (("accuracy", "parent_then_family_accuracy"), ("spearman", "median_within_parent_spearman"), ("mae_kcal_mol", "mae")):
                value = prior.get(key, {}).get("mean")
                if value != old[column]:
                    raise ValueError("Swap173 historical aggregate would change an existing result")
    for key, name in (("frozen_baseline", "frozen_ProteinMPNN"), ("zero_ddg_baseline", "zero_ddg")):
        if report[key]["parent_then_family_accuracy"] != existing[name]["accuracy"]:
            raise ValueError("Swap173 historical reference would change an existing result")
    for objective in OBJECTIVES:
        for head in HEADS:
            key = f"features173/swap/{objective}/{head}"
            aggregate = report["models"][key]["aggregate"]
            value = lambda metric, field="mean": aggregate.get(metric, {}).get(field)
            rows.append(make_row(comparison_group=GROUP, experiment_id=EXPERIMENT, model=key, phase="test",
                objective=objective, training_pool="resolved swaps", training_pairs=26408, feature_width=173,
                feature_order_convention="8 fixed stability_orders_v1 orders; per-order output features; mean endpoint/head predictions; no standardization",
                seed_aggregation="mean of separately computed seed metrics", seeds="137;271;409",
                evaluation_pairs=885, evaluation_parents=20, evaluation_families=8,
                mae_kcal_mol=value("mae"), mae_sd=value("mae", "sd"), rmse_kcal_mol=value("rmse"),
                accuracy=value("parent_then_family_accuracy"), accuracy_sd=value("parent_then_family_accuracy", "sd"),
                accuracy_definition="pairs within parent; parents within HSSP family; families equally; prediction ties half",
                spearman=value("median_within_parent_spearman"), spearman_sd=value("median_within_parent_spearman", "sd"),
                spearman_definition="median within-parent rho; >=20 nonconstant pairs; then mean across fitted seeds",
                evidence_status="published_checkpoints_predictions_and_paired_historical_protocol_verified",
                source=STUDY + "/results_summary.json", source_key="models/" + key))
    experiments.append(dict(id=EXPERIMENT, question="Added per-order output features and patch locality under the corrected swap pipeline",
        status="completed_checkpoints_and_predictions_independently_verified", source=STUDY + "/results_summary.json",
        source_commit=SWAP173_COMMIT, new_learned_fits=12, historical_comparison_fits=12,
        reused_historical_aggregate_rows=4, new_aggregate_rows=4, comparison_group=GROUP,
        training_pairs_per_fit=26408, validation_pairs=952, test_pairs=885, feature_width=173,
        heads=list(HEADS), objectives=list(OBJECTIVES), seeds=SEEDS,
        primary_head="local_mean", primary_objective="ranking", protocol=STUDY + "/protocol.json",
        verification=STUDY + "/verification.json", paired_contrasts=STUDY + "/contrasts.csv",
        note="The twelve historical 149-channel fits and existing frozen/zero rows are comparisons, not newly trained or duplicate registry entries. Exact paired cohort, shared code/orders and common-epoch sampling are verified.",
        limitations="Retrospective eight-component internal test; wider first layer changes capacity and initialization; no standardization; does not harmonize Kirti's separate fused-feature/CV campaigns."))
    return dict(latest_completed_study=EXPERIMENT, latest_completed_study_source_commit=SWAP173_COMMIT,
                latest_completed_study_report=STUDY + "/README.md", swap173_new_fits_verified=12,
                swap173_checkpoint_files_verified=24, swap173_new_aggregate_rows=4,
                swap173_exact_historical_cohort_and_protocol_verified=True,
                swap173_historical_predictions_reused_without_duplicate_rows=True,
                all_experiments_standardized=False)
