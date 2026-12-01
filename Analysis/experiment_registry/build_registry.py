"""Build a provenance-linked experiment registry, not a cross-cohort leaderboard.

Uses only saved public outputs. Does not train, infer, or manufacture missing metrics.
Run with --check to verify exact outputs from a fresh clone using Python stdlib.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from latest_registry import apply_latest, LATEST_COMMIT
from swap173_registry import apply_swap173, SWAP173_COMMIT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUR_COMMIT = "277227e353db9a7a2d570b10cf8ae2b6dd607e27"
KIRTI_COMMIT = "93da2aa8f61e6e13d365896d643e68295024d356"
KIRTI_UPDATE = "3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa"
UPDATE = "Analysis/experiment_registry/kirti_update_20261130"
SOURCES = {}
FIELDS = ["comparison_group", "experiment_id", "model", "phase", "objective", "training_pool",
          "training_pairs", "feature_width", "feature_order_convention", "seed_aggregation", "seeds",
          "evaluation_pairs", "evaluation_parents", "evaluation_families", "mae_kcal_mol", "mae_sd",
          "rmse_kcal_mol", "accuracy", "accuracy_sd", "accuracy_definition", "spearman", "spearman_sd",
          "spearman_definition", "selected_epoch", "epoch30_validation_mae", "evidence_status", "source", "source_key"]
FIELDS += ["native_preference_fraction", "native_preference_ci_low", "native_preference_ci_high",
           "native_preference_equal_domain", "native_equal_domain_ci_low", "native_equal_domain_ci_high"]


def read(relative):
    path = ROOT / relative
    raw = path.read_bytes()
    SOURCES[relative] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    return json.loads(raw)


def dump(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def table_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def metric(aggregate, key, field="mean"):
    return aggregate.get(key, {}).get(field)


def row(**values):
    unexpected = set(values) - set(FIELDS)
    if unexpected:
        raise ValueError(f"Unknown columns: {unexpected}")
    return {key: values.get(key) for key in FIELDS}


def experiment(identifier, question, status, source, **extra):
    return dict(id=identifier, question=question, status=status, source=source, **extra)


def verify_source_evidence():
    manifest=read("Analysis/experiment_registry/sources/kirti/manifest.json")
    for record in manifest["files"]:
        data=(ROOT/record["path"]).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if sha!=record["sha256"] or blob!=record["git_blob_sha1"]:
            raise ValueError("Pinned evidence differs: "+record["path"])
        SOURCES[record["path"]]=dict(sha256=sha,bytes=len(data))
    record=read("Analysis/experiment_registry/sources/final_mixed_spec_provenance.json")
    name="Analysis/experiment_registry/sources/final_mixed_spec.md"
    data=(ROOT/name).read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    if blob!=record["git_blob_sha1"]:
        raise ValueError("Pinned proposal differs")
    SOURCES[name]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    manifest=read(UPDATE+"/sources/manifest.json")
    if manifest["source_commit"] != KIRTI_UPDATE:
        raise ValueError("Unexpected follow-up source revision")
    for record in manifest["files"]:
        name=UPDATE+"/sources/"+record["path"]
        data=(ROOT/name).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if sha!=record["sha256"] or blob!=record["git_blob_sha1"] or len(data)!=record["bytes"]:
            raise ValueError("Follow-up evidence differs: "+name)
        SOURCES[name]=dict(sha256=sha,bytes=len(data))


def build():
    SOURCES.clear()
    verify_source_evidence()
    s3_metrics=read(UPDATE+"/metrics/summary.json")
    new_features=read(UPDATE+"/features/feature_audit.json")
    new_folds=read(UPDATE+"/folds/summary.json")
    for evidence in (s3_metrics,new_features,new_folds):
        if evidence["source_commit"]!=KIRTI_UPDATE:
            raise ValueError("Follow-up audit source revision differs")
    if s3_metrics["status"]!="s3_predictions_metrics_and_intervals_verified":
        raise ValueError("S3 verification status missing")
    for record in s3_metrics["provenance"]["inputs"].values():
        if SOURCES[UPDATE+"/sources/"+record["path"]]["sha256"]!=record["sha256"]:
            raise ValueError("S3 audit input identity differs")
    if not new_folds["s3_predictions"]["saved_prediction_assignment_verified"]:
        raise ValueError("S3 saved fold verification missing")
    if s3_metrics["validation"]["rows"]!=new_folds["s3_predictions"]["rows"]:
        raise ValueError("S3 prediction coverage differs across audits")
    if new_features["total_fit_records"]!=600:
        raise ValueError("Unexpected fit-record count")
    rows, experiments = [], []
    experiments.extend([
        experiment("legacy_10k", "Swap-only versus mixed whole-chain regression on the legacy cohort", "completed_historical",
            "Analysis/comparison/README.md", new_learned_fits=2, training_pairs_per_fit=7000, original_maximum_epochs=30,
            comparison_group="legacy_1500", source_commit=OUR_COMMIT, seeds="one historical seed per head; retain source config",
            limitations="Different split/rows from corrected cohorts; older Thermo overlap unresolved for the complete legacy cohort."),
        experiment("corrected_whole_chain", "Training composition at matched count under corrected components", "completed_verified",
            "Analysis/family_retraining/summary.json", new_learned_fits=6, training_pairs_per_fit=40492, seeds=[137,271,409],
            comparison_group="corrected_full_1500", source_commit=OUR_COMMIT,
            note="Canonical family-weighted accuracy is taken from the later full-local evaluator on identical original predictions; original report also contains pair-weighted accuracy."),
        experiment("screened_heads", "Readout locality and ranking/regression on the same resolved swaps", "completed_verified",
            "Analysis/local_heads/README.md", new_learned_fits=24, validation_only_control_fits=1, training_pairs_per_fit=26408,
            mixed_eligible_pool=111900, mixed_selected_pairs=26408, seeds=[137,271,409], comparison_group="corrected_screened_885",
            source_commit=OUR_COMMIT, limitations="Ranking/regression differ in loss, sampling, regularization and selection; not a loss-only ablation."),
        experiment("full_local_extension", "Local versus whole-chain regression without uncertainty screening", "completed_verified",
            "Analysis/full_local_heads/README.md", new_learned_fits=6, reused_learned_fits=6, training_pairs_per_fit=40492,
            seeds=[137,271,409], comparison_group="corrected_full_1500", source_commit=OUR_COMMIT,
            note="The six reused whole-chain fits are not six additional trained models."),
        experiment("duration_check", "Does continued training through epoch30 improve validation selection?", "completed_verified_validation_only",
            "Analysis/training_duration/README.md", new_learned_fits=0, continued_existing_fits=6, additional_epochs_per_fit=21,
            test_inference=False, comparison_group="duration_validation_1500", source_commit=OUR_COMMIT),
        experiment("thermompnn_corrected", "Fixed released member1 models on the corrected common pairs", "completed_verified_overlap_limited",
            "Analysis/thermompnn_corrected/README.md", new_learned_fits=0, released_checkpoints=2,
            comparison_groups=["corrected_full_1500","corrected_screened_885"], source_commit=OUR_COMMIT,
            limitations="All21 full-test parents match published author training/validation sequences; exact checkpoint membership remains unverified."),
        experiment("full_mixed_173_proposal", "Expanded mixed pool access at fixed173 features under both objectives", "preparation_code_added_no_completed_results_in_inspected_sources",
            "Analysis/experiment_registry/sources/final_mixed_spec.md", proposed_learned_fits=24,
            training_pools=[26408,111900], feature_width=173, seeds=[137,271,409], objectives=["ranking","regression"],
            source_commit="868bde6984a615f945ea54477c7347556f511591", comparison_group="proposed_corrected_screened_885",
            preparation_source_commit=KIRTI_UPDATE, readiness_review=UPDATE+"/mixed_pipeline_review.json",
            note="Preparation scripts are available, but the pinned mask CLI fails before loading its dataset. No completed training artifacts were added; unpushed fixes/jobs remain unknown. Feature/order protocol differs from the written specification."),
    ])
    # This report already recomputes earlier corrected metrics from the unchanged predictions.
    source = "Analysis/thermompnn_corrected/results_summary.json"
    thermo = read(source)
    for cohort, bundle in thermo["cohorts"].items():
        group = "corrected_full_1500" if cohort == "full" else "corrected_screened_885"
        for name, model in bundle["models"].items():
            agg = model["aggregate"]
            if name.startswith("ours_"):
                _, condition, objective, head = name.split("/")
                eid = "screened_heads" if cohort == "screened" else ("corrected_whole_chain" if head == "whole_chain_mean" else "full_local_extension")
                pool, count, width, orders = condition, 40492 if cohort == "full" else 26408, 149, "8 fixed orders; mean endpoint/head predictions"
                seed_agg, seeds, evidence = "mean of separately computed seed metrics", "137;271;409", "published_predictions_verified"
            else:
                objective = "fixed_energy_predictor" if model["regression"] else "frozen_likelihood"
                eid = "thermompnn_corrected" if name.startswith("thermompnn") else ("screened_heads" if cohort == "screened" else "full_local_extension")
                pool, count, width = model.get("training_cohort", "none"), None, None
                orders = "native fixed member1 inference" if name.startswith("thermompnn") else ("8 fixed orders" if name == "frozen_ProteinMPNN" else "not applicable")
                seed_agg, seeds = "single fixed prediction", "member1" if name.startswith("thermompnn") else "none"
                evidence = "verified_predictions_published_training_overlap" if name.startswith("thermompnn") else "published_predictions_verified"
            rows.append(row(comparison_group=group, experiment_id=eid, model=name, phase="test", objective=objective,
                training_pool=pool, training_pairs=count, feature_width=width, feature_order_convention=orders,
                seed_aggregation=seed_agg, seeds=seeds, evaluation_pairs=bundle["complete_case_pairs"],
                evaluation_parents=bundle["parents"], evaluation_families=bundle["hssp_families"],
                mae_kcal_mol=metric(agg,"mae"), mae_sd=metric(agg,"mae","sd"), rmse_kcal_mol=metric(agg,"rmse"),
                accuracy=metric(agg,"parent_then_family_accuracy"), accuracy_sd=metric(agg,"parent_then_family_accuracy","sd"),
                accuracy_definition="pairs within parent; parents within HSSP family; families equally; prediction ties half",
                spearman=metric(agg,"median_within_parent_spearman"), spearman_sd=metric(agg,"median_within_parent_spearman","sd"),
                spearman_definition="median within-parent rho; >=20 nonconstant pairs; then mean across fitted seeds",
                evidence_status=evidence, source=source, source_key=f"cohorts/{cohort}/models/{name}"))
    source = "Analysis/comparison/results/full_cpu_member1/metrics.json"
    legacy = read(source)
    for name, m in legacy["models"].items():
        rows.append(row(comparison_group="legacy_1500", experiment_id="legacy_10k", model=name, phase="test",
            objective="regression_or_fixed_energy_reference", training_pool="legacy_10k" if name.startswith("ours") else "external_or_none",
            training_pairs=7000 if name.startswith("ours") else None, feature_width=149 if name.startswith("ours") else None,
            feature_order_convention="historical saved settings; not the corrected cohort", seed_aggregation="single fitted seed or released member",
            seeds="historical; see source", evaluation_pairs=legacy["count"], evaluation_parents=legacy["parents"],
            mae_kcal_mol=m["mae"], rmse_kcal_mol=m["rmse"], accuracy=m["preference_accuracy"],
            accuracy_definition="pair weighted; zero target excluded; exact zero prediction half",
            spearman=m["median_within_protein_spearman"], spearman_definition="historical median within-protein rho; preserve original eligibility",
            evidence_status="historical_published_predictions_not_same_corrected_split", source=source, source_key=f"models/{name}"))
    source = "Analysis/experiment_registry/sources/kirti/endpoints.json"
    kirti = read(source)
    frozen = None
    for arm, campaign in kirti["arms"].items():
        width = 149 if arm == "a149" else 152 if arm == "c152" else 173
        eid = "kirti_" + arm
        new_source=UPDATE+f"/sources/Analysis/three_heads_rerun/runs/{arm}/summary.json"
        new_summary=read(new_source)
        run_source=UPDATE+f"/sources/Analysis/three_heads_rerun/runs/{arm}/run_record.json"
        run_record=read(run_source)
        experiments.append(experiment(eid, campaign["what"], "published_summary_and_fit_records_raw_predictions_unavailable", source,
            source_commit=KIRTI_COMMIT, heads=list(campaign["heads"]), seeds=campaign["seeds"], folds_reported=8,
            feature_width=width, expected_fit_cells=len(campaign["heads"])*len(campaign["seeds"])*8,
            published_fit_records=len(run_record["runs"]), run_evidence_source=run_source,
            run_evidence_source_commit=KIRTI_UPDATE, completed_checkpoint_count_independently_verified=None,
            comparison_group="kirti_cv84_pooled_predictions",
            note="Configurations and complete unique fit-record grids now published; checkpoints and per-pair predictions for this arm remain unavailable."))
        for head, result in campaign["heads"].items():
            m = result["learned"]
            if m != new_summary["heads"][head]:
                raise ValueError("New run summary differs from historical aggregate: "+arm+"/"+head)
            if frozen is not None and frozen != result["frozen"]:
                raise ValueError("Kirti frozen reference differs across published arms")
            frozen = result["frozen"]
            rows.append(row(comparison_group="kirti_cv84_pooled_predictions", experiment_id=eid, model=f"{arm}/{head}", phase="out_of_fold_test",
                objective="margin_ranking", training_pool="resolved swaps; 25% per family" if arm.startswith("d25") else "resolved swaps; 50% per family" if arm.startswith("d50") else "resolved swaps; full fold training pool",
                training_pairs=None, feature_width=width,
                feature_order_convention="pinned code: decoder states from the first fixed decoding order; output features averaged over 8 orders; actual tensor lineage unverified",
                seed_aggregation="average q across seeds before scoring (ensemble)", seeds="7;17;27",
                evaluation_pairs=result["contrasts"], evaluation_parents=m["per_domain_spearman"]["domains"]+m["per_domain_spearman"]["excluded"], evaluation_families=m["families"],
                accuracy=m["family_macro_accuracy"], accuracy_definition="pairs within domain; domains within family; families equally",
                spearman=m["per_domain_spearman"]["median"], spearman_definition="median within-domain rho on pooled seed predictions;199 eligible domains",
                evidence_status="summary_and_fit_records_verified_raw_predictions_unavailable", source=source, source_key=f"arms/{arm}/heads/{head}/learned"))
    rows.append(row(comparison_group="kirti_cv84_pooled_predictions", experiment_id="kirti_reference", model="frozen_ProteinMPNN", phase="out_of_fold_test",
        objective="frozen_likelihood", training_pool="none", seed_aggregation="single fixed reference", seeds="none",
        evaluation_pairs=68273, evaluation_parents=208, evaluation_families=frozen["families"],
        accuracy=frozen["family_macro_accuracy"], accuracy_definition="pairs within domain; domains within family; families equally",
        spearman=frozen["per_domain_spearman"]["median"], spearman_definition="median within-domain rho;199 eligible domains",
        evidence_status="frozen_reference_recomputed_from_s3_predictions", source=source, source_key="arms/a149/heads/whole_chain_mean/frozen"))
    verify_recomputed_point(frozen,s3_metrics["models"]["frozen"]["ensemble"])
    experiments.append(experiment("kirti_reference", "Frozen reference on Kirti's common CV cohort", "reference_recomputed_from_s3_predictions",
        source, source_commit=KIRTI_COMMIT, new_learned_fits=0, comparison_group="kirti_cv84_pooled_predictions",
        verification=UPDATE+"/metrics/summary.json", note="The S3 uploaded q_frozen values reproduce the common reference; the other arms' individual prediction tables remain unavailable."))
    source = "Analysis/training_duration/published/report.json"
    for run in read(source)["runs"]:
        rows.append(row(comparison_group="duration_validation_1500", experiment_id="duration_check", model=f"{run['model']}/seed-{run['seed']}",
            phase="validation_only", objective="regression", training_pool=run["model"], training_pairs=40492, feature_width=149,
            feature_order_convention="8 fixed orders", seed_aggregation="individual seed", seeds=str(run["seed"]), evaluation_pairs=1500,
            evaluation_parents=21, evaluation_families=10, mae_kcal_mol=run["continued_best_mae"],
            selected_epoch=run["continued_best_epoch"], epoch30_validation_mae=run["epoch30_mae"],
            evidence_status="published_validation_predictions_and_selected_state_verified", source=source, source_key=f"runs/{run['model']}/{run['seed']}"))
    # The follow-up push supplies actual summaries and fit records for both modes.
    for name, width in (("s3",3),("s24",24)):
        source=UPDATE+f"/sources/Analysis/three_heads_rerun/runs/{name}/summary.json"
        summary=read(source)
        run_source=UPDATE+f"/sources/Analysis/three_heads_rerun/runs/{name}/run_record.json"
        record=read(run_source)
        status="published_predictions_recomputed" if name=="s3" else "summary_and_fit_records_verified_raw_predictions_unavailable"
        if summary["frozen"] != frozen:
            raise ValueError("New summary frozen reference differs: "+name)
        experiments.append(experiment("kirti_"+name, "Summary-only/output-only feature ablation", status,
            source, feature_width=width, source_commit=KIRTI_UPDATE, heads=list(summary["heads"]),
            seeds=[7,17,27], folds_reported=8, published_fit_records=len(record["runs"]),
            run_evidence_source=run_source, completed_checkpoint_count_independently_verified=None,
            comparison_group="kirti_cv84_pooled_predictions",
            note="S3 saved predictions independently recomputed; S24 has summary/config/fit records only. Input tensors and checkpoints remain unverified."))
        for head,m in summary["heads"].items():
            if name=="s3":
                verify_recomputed_point(m,s3_metrics["models"][head]["ensemble"])
            rows.append(row(comparison_group="kirti_cv84_pooled_predictions",experiment_id="kirti_"+name,
                model=f"{name}/{head}",phase="out_of_fold_test",objective="margin_ranking",
                training_pool="resolved swaps; full fold training pool",feature_width=width,
                feature_order_convention="source and config: order-averaged output summaries; actual tensor bytes unavailable",
                seed_aggregation="average q across seeds before scoring (ensemble)",seeds="7;17;27",
                evaluation_pairs=summary["contrasts"],evaluation_parents=summary["domains"],evaluation_families=summary["families"],
                accuracy=m["family_macro_accuracy"],accuracy_definition="pairs within domain; domains within family; families equally",
                spearman=m["per_domain_spearman"]["median"],spearman_definition="median within-domain rho on pooled seed predictions;199 eligible domains",
                evidence_status=status,source=source,source_key=f"heads/{head}"))
    source="Analysis/experiment_registry/native_patch_audit/summary.json"
    native=read(source)
    experiments.append(experiment("native_patch_control", "Native-versus-permuted compatibility and algebraic decomposition controls", "completed_saved_scores_domain_bootstrap_added",
        "Analysis/experiment_registry/native_patch_audit/README.md", new_learned_fits=0, frozen_checkpoints=2,
        pairs=native["validation"]["pairs"], source_domains=native["validation"]["source_domains"],
        comparison_group="native_compatibility_85", note="No experimental stability labels. Seven observed groups differ from six in the historical run record."))
    for name,m in native["models"].items():
        pair=m["pair_weighted"]["original_preference_fraction"]
        domain=m["equal_domain"]["original_preference_fraction"]
        rows.append(row(comparison_group="native_compatibility_85",experiment_id="native_patch_control",model=name,
            phase="historical_compatibility_control",objective="frozen_native_compatibility",training_pool="none",
            feature_order_convention="mean full-chain NLL gap across8 fixed orders",seed_aggregation="fixed checkpoint and orders",
            seeds="none",evaluation_pairs=85,evaluation_parents=7,evidence_status="saved_scores_verified_domain_bootstrap_recomputed",
            source=source,source_key=f"models/{name}",native_preference_fraction=pair["point"],
            native_preference_ci_low=pair["interval_95"][0],native_preference_ci_high=pair["interval_95"][1],
            native_preference_equal_domain=domain["point"],native_equal_domain_ci_low=domain["interval_95"][0],native_equal_domain_ci_high=domain["interval_95"][1]))
    latest_summary=apply_latest(ROOT,SOURCES,read,row,rows,experiments)
    swap173_summary=apply_swap173(ROOT,SOURCES,read,row,rows,experiments)
    validate(rows, experiments)
    groups = {
        "corrected_full_1500": "1,500 all-measured swaps; 21 parents; 8 components. Mean seed metrics. Thermo comparison has published-source overlap.",
        "corrected_screened_885": "885 resolved swaps; 20 parents; 8 components. Mean seed metrics. The December 1 swap173 rows share the exact historical cohort, training settings and per-order pipeline with their 149-channel controls. Not a controlled filtering comparison with the full cohort.",
        "legacy_1500": "1,500 different legacy swaps; 23 parents; 19 inherited groups. Historical only; pair-weighted accuracy.",
        "kirti_cv84_pooled_predictions": "68,273 CV swaps; 208 domains; 84 HSSP families. All ten prediction tables and their seed-ensemble metrics now recomputed. Tensor/checkpoint lineage remains incomplete.",
        "kirti_mixed_173_screened_885": "Same885 corrected test swaps; 20 parents; 8 components. New173-channel mixed-pool protocol; mean seed metrics. Compare with this campaign's matching frozen reference; feature/order conventions differ from the earlier pilot.",
        "duration_validation_1500": "Validation-only continuation on 1,500 swaps. Not new test performance or six new independent fits.",
        "native_compatibility_85": "85 native-versus-permuted pairs on seven source domains, with overlapping patches. Compatibility control only; no experimental stability labels.",
    }
    metric_audit=read("Analysis/experiment_registry/metric_audit/audit_report.json")
    fold_audit=read("Analysis/experiment_registry/fold_audit/summary.json")
    feature_audit=read("Analysis/experiment_registry/feature_audit/feature_audit.json")
    registry = dict(schema_version=2, audit_date="2026-12-01", scope="Stability/readout experiments including the verified December 1 swap173 rerun; native-permutation compatibility controls remain a separate endpoint",
        source_revisions=dict(corrected_results=OUR_COMMIT,kirti_aggregate_and_code=KIRTI_COMMIT,kirti_followup=KIRTI_UPDATE,latest_mixed_spec="868bde6984a615f945ea54477c7347556f511591"),
        comparison_groups=groups, experiments=experiments,
        audit_summary=dict(metric_status=metric_audit["status"],intervals_relabelled=metric_audit["interval_rows"],
            initial_fold_status=fold_audit["status"],initial_feature_answer=feature_audit["answer"],
            followup=UPDATE+"/README.md",followup_metrics_status=s3_metrics["status"],
            followup_fold_status=new_folds["status"],published_kirti_fit_records=new_features["total_fit_records"],
            s3_predictions_verified=True,other_nine_arm_predictions_verified=False,
            feature_answer="C152 is149+3. Newly published S3 uses3 summary channels and has independently recomputed predictions; S24 has24 channels and published fit records/summary. Tensor/checkpoint bytes remain unavailable.",
            all_kirti_run_artifacts_verified=False,native_domain_bootstrap_status=native["status"],
            artifact_handoff="Analysis/experiment_registry/ARTIFACT_REQUEST.md",feedback="Analysis/experiment_registry/FEEDBACK.md"),
        reporting_rules=["Never rank models across comparison groups as if evaluated on one common test set.",
            "Mean(seed metrics) and metric(mean seed predictions) are different estimands.",
            "A code mode, proposal, or expected fit count is not evidence of completed training.",
            "Ranking scores and frozen likelihoods have no calibrated kcal/mol MAE.",
            "Original Kirti intervals retain their accuracy labels in metric_audit; the November 30 all-ten-arm audit supplies matching accuracy and Spearman contrasts.",
            "Compatible saved predictions must be rescored before harmonized cross-study comparisons; registry generation performs no inference.",
            "The December 1 study adds twelve fitted swap173 heads and four aggregate rows. Historical 149 fits and frozen/zero references are reused comparisons, not additional models.",
            "Verified compatibility of the swap173 and matched 149 comparison does not standardize all other cohorts or feature/order conventions."],
        row_count=len(rows), source_files=SOURCES.copy())
    rows.sort(key=lambda x:(x["comparison_group"],x["experiment_id"],x["model"]))
    registry["audit_summary"].update(latest_summary)
    registry["audit_summary"].update(swap173_summary)
    registry["source_revisions"]["kirti_latest"]=LATEST_COMMIT
    registry["source_revisions"]["corrected_swap173"]=SWAP173_COMMIT
    return {"registry.json":dump(registry), "results.csv":table_bytes(rows), "RESULTS.md":render(rows,groups).encode()}


def verify_recomputed_point(published,recomputed):
    if not math.isclose(published["family_macro_accuracy"],recomputed["family_macro_accuracy"],rel_tol=0,abs_tol=1e-12):
        raise ValueError("S3 recomputed accuracy differs")
    if not math.isclose(published["per_domain_spearman"]["median"],recomputed["median_domain_spearman"],rel_tol=0,abs_tol=1e-12):
        raise ValueError("S3 recomputed Spearman differs")


def validate(rows, experiments):
    ids=[x["id"] for x in experiments]
    if len(ids)!=len(set(ids)):
        raise ValueError("Duplicate experiment identity")
    keys=[(x["comparison_group"],x["model"],x["phase"]) for x in rows]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate result or reused fit counted twice")
    for r in rows:
        if r["experiment_id"] not in ids:
            raise ValueError("Result references missing experiment")
        if r["objective"] in ("margin_ranking","ranking","frozen_likelihood") and r["mae_kcal_mol"] is not None:
            raise ValueError("Uncalibrated score assigned energy MAE")
        if r["phase"]=="validation_only" and r["comparison_group"]!="duration_validation_1500":
            raise ValueError("Validation evidence mixed into test group")
        if r["seed_aggregation"]=="average q across seeds before scoring (ensemble)" and r["comparison_group"]!="kirti_cv84_pooled_predictions":
            raise ValueError("Seed ensemble silently mixed with mean-seed results")
        for key in ("mae_kcal_mol","rmse_kcal_mol","accuracy","spearman"):
            if r[key] is not None and not math.isfinite(r[key]):
                raise ValueError("Nonfinite metric")
        if r["accuracy"] is not None and not 0<=r["accuracy"]<=1:
            raise ValueError("Accuracy must be a fraction in machine-readable output")


def render(rows,groups):
    def fmt(x,percent=False):
        return "—" if x is None else f"{x*100:.2f}%" if percent else f"{x:.4f}"
    lines=["# Central stability results", "", "Generated from pinned published artifacts by `build_registry.py`. Values retain their source definitions. **These sections are not one leaderboard.** Blank metrics are unavailable or inapplicable, not zero.", "",
        "The CSV retains source keys, feature/order conventions, seed aggregation, SDs and evidence status. Confidence intervals are deliberately kept with their matched contrasts and metric definitions in the original bundles and [metric audit](metric_audit/README.md).", ""]
    for group,description in groups.items():
        if group=="native_compatibility_85":
            lines += ["## "+group,"",description,"", "| Checkpoint | Pair-weighted native preference (95% CI) | Equal-domain native preference (95% CI) |", "| --- | ---: | ---: |"]
            for r in rows:
                if r["comparison_group"]==group:
                    p=f"{fmt(r['native_preference_fraction'],True)} [{fmt(r['native_preference_ci_low'],True)}, {fmt(r['native_preference_ci_high'],True)}]"
                    d=f"{fmt(r['native_preference_equal_domain'],True)} [{fmt(r['native_equal_domain_ci_low'],True)}, {fmt(r['native_equal_domain_ci_high'],True)}]"
                    lines.append(f"| {r['model']} | {p} | {d} |")
            lines.append("")
            continue
        lines += ["## "+group,"",description,"", "| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |", "| --- | --- | ---: | ---: | ---: |"]
        for r in rows:
            if r["comparison_group"]==group:
                lines.append(f"| {r['model']} | {r['phase']} | {fmt(r['mae_kcal_mol'])} | {fmt(r['accuracy'],True)} | {fmt(r['spearman'])} |")
        lines.append("")
    lines += ["For duration rows, MAE is the **selected validation MAE**, not test MAE. Every selected epoch remains 1; epoch 30 MAEs are separately available in results.csv.", "",
              "The [December 1 swap173 study](../swap173/README.md) adds four aggregate settings from twelve completed fits. Its [paired contrasts](../swap173/contrasts.csv) compare the exact historical 149-channel controls, locality and the unchanged frozen reference; those historical rows are not duplicated here.", "",
              "The [November 30 Kirti audit](kirti_latest_20261130/README.md) verifies all ten CV prediction tables and 24 completed mixed-pool fits. Its distinct cohort, feature/order and seed-aggregation conventions remain explicit. See [standardization coverage](STANDARDIZATION.md) for what is matched and what remains separate.", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    outputs=build()
    for name,data in outputs.items():
        p=HERE/name
        if args.check:
            if not p.exists() or p.read_bytes()!=data:
                raise ValueError("Registry output differs: "+name)
        else:
            p.write_bytes(data)
    print(json.dumps(dict(verified=args.check, outputs=list(outputs), rows=json.loads(outputs["registry.json"])["row_count"])))


if __name__=="__main__":
    main()
