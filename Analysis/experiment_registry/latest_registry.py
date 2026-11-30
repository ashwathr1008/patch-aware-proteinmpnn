"""Integrate the later November 30 CV predictions and completed mixed-pool runs."""
import hashlib
import math

LATEST_COMMIT = "a846b4c5b0c6c111878afd35f88524e9a0a34a4a"
LATEST = "Analysis/experiment_registry/kirti_latest_20261130"


def apply_latest(root, sources, read, make_row, rows, experiments):
    manifest = read(LATEST + "/sources/manifest.json")
    if manifest["source_commit"] != LATEST_COMMIT:
        raise ValueError("Latest source revision differs")
    by_path = {}
    for record in manifest["files"]:
        path = (root / record["snapshot_path"]).resolve()
        if not path.is_relative_to((root / LATEST).resolve()):
            raise ValueError("Latest snapshot path escapes audit")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if len(raw) != record["bytes"] or sha != record["sha256"] or blob != record["git_blob_sha1"]:
            raise ValueError("Latest snapshot identity differs: " + record["source_path"])
        sources[record["snapshot_path"]] = dict(sha256=sha, bytes=len(raw))
        by_path[record["source_path"]] = record
    cv_source = LATEST + "/cv/summary.json"
    mixed_source = LATEST + "/mixed/summary.json"
    cv, mixed = read(cv_source), read(mixed_source)
    cohort = read(LATEST + "/cohort/summary.json")
    if cohort["source_commit"] != LATEST_COMMIT or cohort["cohort_pairs"] != 113737 or any(cohort["cross_split_units"].values()):
        raise ValueError("Latest mixed-cohort constraint verification differs")
    if cv["source_commit"] != LATEST_COMMIT or cv["status"] != "all_ten_cv_prediction_tables_verified":
        raise ValueError("Latest CV verification missing")
    if mixed["provenance"]["source_commit"] != LATEST_COMMIT or mixed["coverage"]["fits"] != 24:
        raise ValueError("Latest mixed verification missing")
    for record in cv["provenance"]["inputs"]:
        if "hydrated_sha256" in record:
            pinned = by_path[record["path"]]
            if (record["hydrated_sha256"] != pinned["lfs_oid"] or record["hydrated_bytes"] != pinned["lfs_size"]
                    or record["pointer_sha256"] != pinned["sha256"]):
                raise ValueError("CV audit does not match pinned LFS identity")
    for record in mixed["provenance"]["input_files"]:
        if record["sha256"] != by_path[record["path"]]["sha256"]:
            raise ValueError("Mixed audit input identity differs")
    for result in rows:
        if result["comparison_group"] != "kirti_cv84_pooled_predictions":
            continue
        key = "frozen" if result["model"] == "frozen_ProteinMPNN" else result["model"]
        verified = cv["models"][key]["ensemble"]
        for field, metric in (("accuracy", "family_macro_accuracy"), ("spearman", "median_domain_spearman")):
            if not math.isclose(result[field], verified[metric], rel_tol=0, abs_tol=1e-12):
                raise ValueError("CV result does not reproduce: " + key + ":" + field)
        result.update(evidence_status="all_ten_cv_prediction_tables_verified", source=cv_source,
                      source_key="models/" + key + "/ensemble")
    for experiment in experiments:
        if experiment["id"].startswith("kirti_"):
            experiment.update(status="published_predictions_recomputed", latest_prediction_source_commit=LATEST_COMMIT,
                              verification=cv_source,
                              note="All ten prediction tables and reported test metrics now verified. Prepared CV input bytes, tensor generation and checkpoint provenance remain incomplete.")
        if experiment["id"] == "full_mixed_173_proposal":
            experiment.update(id="full_mixed_173", status="completed_test_predictions_verified_protocol_differs_from_spec",
                              source=mixed_source, source_commit=LATEST_COMMIT, new_learned_fits=24,
                              specification_source_commit="868bde6984a615f945ea54477c7347556f511591",
                              comparison_group="kirti_mixed_173_screened_885", heads=["whole_chain_mean", "local_mean"],
                              readiness_review=LATEST + "/README.md",
                              note="24 reported fits now have verified test predictions. Same885test IDs as corrected pilot, different feature/order protocol and matching frozen scores. Existing runs were analyzed; no new training here.")
            experiment.pop("proposed_learned_fits", None)
    for name, model in mixed["models"].items():
        aggregate = model["mean_seed"]
        def value(key, field="mean"):
            return aggregate.get(key, {}).get(field)
        rows.append(make_row(comparison_group="kirti_mixed_173_screened_885", experiment_id="full_mixed_173",
            model=name, phase="test", objective=model["objective"], training_pool="resolved mixed comparisons",
            training_pairs=model["training_pairs"], feature_width=173,
            feature_order_convention="first fixed-order decoder states plus output features averaged over8 swap_orders_v1 orders",
            seed_aggregation="mean of separately computed seed metrics", seeds="137;271;409",
            evaluation_pairs=885, evaluation_parents=20, evaluation_families=8,
            mae_kcal_mol=value("mae"), mae_sd=value("mae", "sd"), rmse_kcal_mol=value("rmse"),
            accuracy=value("parent_then_family_accuracy"), accuracy_sd=value("parent_then_family_accuracy", "sd"),
            accuracy_definition="pairs within parent; parents within HSSP family; families equally; prediction ties half",
            spearman=value("median_within_parent_spearman"), spearman_sd=value("median_within_parent_spearman", "sd"),
            spearman_definition="median within-parent rho; >=20 nonconstant pairs; then mean across fitted seeds",
            evidence_status="published_test_predictions_recomputed", source=mixed_source, source_key="models/" + name))
    for key, model_name, objective in (("frozen", "frozen_ProteinMPNN_matching_orders", "frozen_likelihood"),
                                        ("zero", "zero_ddg", "fixed_energy_predictor")):
        model = mixed[key]
        rows.append(make_row(comparison_group="kirti_mixed_173_screened_885", experiment_id="full_mixed_173",
            model=model_name, phase="test", objective=objective, training_pool="none",
            feature_order_convention="matching swap_orders_v1 frozen scores" if key == "frozen" else "not applicable",
            seed_aggregation="single fixed prediction", seeds="none", evaluation_pairs=885, evaluation_parents=20,
            evaluation_families=8, mae_kcal_mol=model.get("mae"), rmse_kcal_mol=model.get("rmse"),
            accuracy=model["parent_then_family_accuracy"], spearman=model["median_within_parent_spearman"],
            accuracy_definition="pairs within parent; parents within HSSP family; families equally; prediction ties half",
            spearman_definition="median within-parent rho; >=20 nonconstant pairs",
            evidence_status="matching_reference_recomputed", source=mixed_source, source_key=key))
    return dict(latest_source_commit=LATEST_COMMIT, latest_report=LATEST + "/README.md",
                all_ten_cv_prediction_tables_verified=True, other_nine_arm_predictions_verified=True,
                latest_cv_metric_status=cv["status"], mixed_fit_predictions_verified=24,
                mixed_metric_status=mixed["status"], mixed_cohort_status=cohort["status"],
                exact_small_mixed_membership_verified=False, all_kirti_run_artifacts_verified=False)
