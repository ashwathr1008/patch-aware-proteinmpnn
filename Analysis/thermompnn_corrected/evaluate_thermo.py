"""Recompute corrected ThermoMPNN comparisons using public prediction tables only."""
from collections import defaultdict
import math
from pathlib import Path
import statistics

from bench_common import (HERE, ROOT, aggregate_seed_metrics, csv_bytes, digest, finite,
    input_state, json_bytes, paired_bootstrap, read_csv, read_json, require_close, score,
    validate_predictions, validate_truth)

SEEDS = [137, 271, 409]
THERMO = {"epistatic": "thermompnn_d_epistatic_m1", "additive": "thermompnn_additive_m1"}


def validate_native(rows, failures, truth):
    values = {mode: {} for mode in THERMO}
    failed = {mode: {} for mode in THERMO}
    for row in rows:
        mode, pid = row["mode"], row["pair_id"]
        if mode not in values or pid not in truth or pid in values[mode] or str(row["member"]) != "1":
            raise ValueError("Unknown/duplicate native prediction")
        if row["parent_id"] != truth[pid]["parent_id"]:
            raise ValueError("Native parent differs")
        require_close(row["target"], truth[pid]["target"], "native experimental target", tolerance=0.)
        prediction = finite(row["prediction"])
        require_close(prediction, finite(row["variant_anchor_ddg"]) - finite(row["reference_anchor_ddg"]), "native anchored subtraction")
        values[mode][pid] = prediction
    for row in failures:
        mode, pid = row["mode"], row["pair_id"]
        if mode not in failed or pid not in truth or pid in failed[mode] or pid in values[mode] or not row["reason"]:
            raise ValueError("Unknown/duplicate/unexplained native failure")
        failed[mode][pid] = row["reason"]
    for mode in THERMO:
        if set(values[mode]) | set(failed[mode]) != set(truth):
            raise ValueError("Native success/failure coverage is incomplete")
    return values, failed


def legacy_parity(native, truth):
    old_path = ROOT / "Analysis/comparison/results/full_cpu_member1/predictions.csv"
    old = {(row["mode"], row["pair_id"]): row for row in read_csv(old_path)}
    parents = {row["parent_id"]: row for row in read_json(HERE / "inputs/parents.json")}
    old_parents = {row["parent_id"]: row for row in read_json(ROOT / "Analysis/comparison/inputs/parents.json")}
    records = []
    for row in native:
        pid, mode = row["pair_id"], row["mode"]
        if truth[pid]["legacy_shared"] != "True":
            continue
        previous = old[mode, pid]
        parent = row["parent_id"]
        if parents[parent]["pdb_sha256"] != old_parents[parent]["pdb_sha256"] or parents[parent]["reference_sequence"] != old_parents[parent]["reference_sequence"]:
            raise ValueError("Legacy parity parent/backbone differs")
        differences = {}
        exact, close = True, True
        for new, original in (("prediction", "prediction_ddg_kcal_mol"), ("reference_anchor_ddg", "reference_anchor_ddg"), ("variant_anchor_ddg", "variant_anchor_ddg")):
            a, b = finite(row[new]), finite(previous[original])
            differences[new + "_absolute_error"] = abs(a-b)
            exact &= a == b
            close &= math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        records.append(dict(mode=mode, pair_id=pid, parent_id=parent, exact=exact, within_declared_tolerance=close, **differences))
    old_record = read_json(old_path.parent / "run_record.json")
    return dict(shared_pairs=len({row["pair_id"] for row in records}), compared_mode_pair_rows=len(records),
        expected_shared_pairs=sum(row["legacy_shared"] == "True" for row in truth.values()),
        shared_parents=len({row["parent_id"] for row in records}), exact_rows=sum(row["exact"] for row in records),
        tolerance_passed=all(row["within_declared_tolerance"] for row in records),
        maximum_prediction_absolute_error=max((row["prediction_absolute_error"] for row in records), default=None),
        legacy_torch_versions=sorted({row["torch_version"] for row in old_record["models"]}),
        legacy_source_sha256=digest(old_path), records=records)


def head_predictions(cohort, truth):
    directory = ROOT / "Analysis" / ("full_local_heads" if cohort == "full" else "local_heads")
    rows = read_csv(directory / ("test_predictions.csv" if cohort == "full" else "heldout_predictions.csv"))
    groups, specifications = defaultdict(list), {}
    for raw in rows:
        if cohort == "screened" and raw["split"] != "test":
            continue
        key = raw["run_id"]
        if key == "frozen":
            model, seed, regression = "frozen_ProteinMPNN", 1, False
        else:
            base, seed_text = key.rsplit("/", 1)
            model, seed = "ours_" + cohort + "/" + base, int(seed_text[5:])
            regression = "/regression/" in key
        value = raw["prediction"] if cohort == "full" else raw["canonical_score"]
        groups[model, seed].append(dict(raw, prediction=value))
        specifications[model] = dict(regression=regression, fitted_seeds=3 if model != "frozen_ProteinMPNN" else 0,
                                    training_cohort=cohort if model != "frozen_ProteinMPNN" else "none")
    expected = 12 if cohort == "full" else 25
    if len(groups) != expected:
        raise ValueError("Existing head prediction registry differs")
    validated = {key: validate_predictions(rows, truth) for key, rows in groups.items()}
    result = defaultdict(dict)
    for (model, seed), values in validated.items():
        result[model][seed] = values
    for model, values in result.items():
        if model != "frozen_ProteinMPNN" and set(values) != set(SEEDS):
            raise ValueError("Head does not have exactly three prespecified seeds")
    return result, specifications


def analyze(directory=HERE):
    publication = read_json(directory / "publication_manifest.json")
    run = directory / publication["run_directory"]
    manifest, rows, _ = input_state()
    for path, expected in publication["files"].items():
        if digest(directory / path) != expected:
            raise ValueError("Published benchmark file changed: " + path)
    for path, expected in publication["code_sha256"].items():
        if digest(directory / path) != expected:
            raise ValueError("Published benchmark code changed: " + path)
    if digest(directory.parent / "local_heads/local_metrics.py") != publication["shared_metric_sha256"]:
        raise ValueError("Shared metric implementation changed")
    if publication["overlap_source"] is not None:
        audit = publication["overlap_source"]
        if digest(ROOT / audit["source"]) != audit["sha256"] or read_json(ROOT / audit["source"]) != read_json(directory / "overlap_snapshot.json"):
            raise ValueError("Overlap audit snapshot differs from the cited evidence")
    for row in read_json(HERE / "inputs/head_results_manifest.json")["sources"]:
        if digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Existing head/legacy evidence changed: " + row["path"])
    record = read_json(run / "run_record.json")
    if record["limited_smoke_run"] or record["attempted_pairs_per_mode"] != 1500 or record["device"] != "cpu":
        raise ValueError("A complete CPU benchmark is required")
    for key, path in (("protocol_sha256", HERE / "protocol.json"), ("input_manifest_sha256", HERE / "inputs/manifest.json"),
                      ("head_results_manifest_sha256", HERE / "inputs/head_results_manifest.json"),
                      ("runner_sha256", HERE / "infer_cpu.py"), ("adapter_sha256", ROOT / "Analysis/comparison/cpu_adapter.py"),
                      ("prediction_sha256", run / "predictions.csv"), ("failure_sha256", run / "failures.json")):
        if record[key] != digest(path):
            raise ValueError("Inference source hash differs: " + key)
    validation = read_json(directory / "native_validation.json")
    if validation["status"] != "passed" or validation["execution_device"] != "cpu" or validation["source_sha256"] != digest(ROOT / validation["source"]) or validation["adapter_sha256"] != record["adapter_sha256"]:
        raise ValueError("Native adapter validation evidence differs")
    if record["experimental_labels_used_as_model_inputs"] or not all(record[key] for key in ("native_decoder_masks_preserved", "upstream_checkout_unchanged", "weights_unchanged")):
        raise ValueError("Native inference invariants failed")
    protocol = read_json(HERE / "protocol.json")
    if {row["mode"] for row in record["models"]} != set(THERMO):
        raise ValueError("Wrong baseline model set")
    for row in record["models"]:
        if row["member"] != 1 or row["checkpoint_sha256"] != protocol["expected_checkpoint_sha256"][row["mode"]] or row["source_revision"] != protocol["upstream_revision"]:
            raise ValueError("Wrong released baseline checkpoint")
    truth = validate_truth(rows)
    native = read_csv(run / "predictions.csv")
    failures = read_json(run / "failures.json")
    native_values, failed = validate_native(native, failures, truth)
    if len(native) != record["prediction_rows"] or len(failures) != record["failure_rows"]:
        raise ValueError("Run coverage counters differ")
    parity = legacy_parity(native, truth)
    complete = set.intersection(*(set(value) for value in native_values.values()))
    reports, parent_rows, family_rows, contrasts = {}, [], [], []
    for cohort in ("full", "screened"):
        intended = {pid: row for pid, row in truth.items() if cohort == "full" or row["screened"] == "True"}
        evaluated = {pid: row for pid, row in intended.items() if pid in complete}
        if not evaluated:
            raise ValueError("No complete-case examples")
        predictions, specifications = head_predictions(cohort, intended)
        for model, values in predictions.items():
            predictions[model] = {seed: {pid: data[pid] for pid in evaluated} for seed, data in values.items()}
        for mode, model in THERMO.items():
            predictions[model] = {1: {pid: native_values[mode][pid] for pid in evaluated}}
            specifications[model] = dict(regression=True, fitted_seeds=0, released_members=[1], training_cohort="external_supervision_overlap_audited_separately")
        predictions["zero_ddg"] = {1: {pid: 0. for pid in evaluated}}
        specifications["zero_ddg"] = dict(regression=True, fitted_seeds=0, training_cohort="none")
        models = {}
        for model, values in predictions.items():
            seed_metrics = []
            for seed, data in sorted(values.items()):
                metric, parents, families = score(evaluated, data, specifications[model]["regression"])
                seed_metrics.append(dict(seed=seed if specifications[model]["fitted_seeds"] else None, **metric))
                parent_rows.extend(dict(cohort=cohort, model=model, seed=seed, **row) for row in parents)
                family_rows.extend(dict(cohort=cohort, model=model, seed=seed, **row) for row in families)
            models[model] = dict(**specifications[model], per_seed=seed_metrics, aggregate=aggregate_seed_metrics(seed_metrics))
        selected = read_json(ROOT / "Analysis/full_local_heads/validation_selection.json")["selected"]
        for model in [m for m in predictions if m.startswith("ours_")]:
            for baseline in THERMO.values():
                for metric in (("mae", "accuracy") if specifications[model]["regression"] else ("accuracy",)):
                    result = paired_bootstrap(evaluated, predictions[model], {seed: predictions[baseline][1] for seed in SEEDS}, SEEDS, metric)
                    primary = cohort == "full" and model == f"ours_full/swap/regression/{selected}" and baseline == THERMO["epistatic"] and metric == "mae"
                    contrasts.append(dict(cohort=cohort, left=model, right=baseline, primary=primary, **result))
        for metric in ("mae", "accuracy"):
            contrasts.append(dict(cohort=cohort, left=THERMO["epistatic"], right=THERMO["additive"], primary=False,
                **paired_bootstrap(evaluated, predictions[THERMO["epistatic"]], predictions[THERMO["additive"]], [1], metric)))
        sample = next(iter(models.values()))["per_seed"][0]
        reports[cohort] = dict(intended_pairs=len(intended), complete_case_pairs=len(evaluated),
            excluded_pair_ids=sorted(set(intended)-set(evaluated)), parents=sample["parents"], hssp_families=sample["hssp_families"],
            corrected_components=sample["corrected_components"], models=models)
    return dict(status="completed_corrected_thermompnn_benchmark_verified", cohorts=reports, contrasts=contrasts,
        legacy_parity=parity, inference=record, overlap_audit=read_json(directory / "overlap_snapshot.json"),
        overlap_interpretation="Known overlaps and unresolved checkpoint links are reported as audit evidence. This remains a descriptive internal benchmark, not clean external validation.",
        limitations=["Previously inspected experimental test sets; no new blind external evaluation.",
            "Supervised training sources, recipes, budgets and calibration differ across methods; no ThermoMPNN retraining.",
            "Three head seeds versus one prespecified released ThermoMPNN member; no uncertainty over released ensemble members is estimated.",
            "Pointwise paired95% intervals have no multiplicity correction and are conditional on fitted seeds/checkpoints and few held-out components.",
            "Parent-anchored mutant differences are not native predictions conditional on the mutant reference background.",
            "Ranking head scores and frozen ProteinMPNN log probabilities have no MAE/RMSE energy calibration."],
        publication_sha256=digest(directory / "publication_manifest.json")), parent_rows, family_rows


def tables(report, parents, families):
    metrics = []
    for cohort, result in report["cohorts"].items():
        for model, value in result["models"].items():
            row = dict(cohort=cohort, model=model, pairs=result["complete_case_pairs"], fitted_seeds=value["fitted_seeds"])
            for field in ("mae", "rmse", "parent_then_family_accuracy", "median_within_parent_spearman"):
                aggregate = value["aggregate"].get(field, {})
                row[field+"_mean"], row[field+"_sd"] = aggregate.get("mean"), aggregate.get("sd")
            metrics.append(row)
    differences = [dict(cohort=row["cohort"], left=row["left"], right=row["right"], primary=row["primary"], metric=row["metric"],
        difference=row["difference"], lower_95=row["interval_95_percentile"][0], upper_95=row["interval_95_percentile"][1],
        corrected_components=row["corrected_components"], draws=row["draws"]) for row in report["contrasts"]]
    return (("metrics_summary.csv", metrics, list(metrics[0])), ("contrasts.csv", differences, list(differences[0])),
        ("per_parent.csv", parents, ["cohort", "model", "seed", "parent_id", "hssp_family", "component", "count", "mae", "rmse", "accuracy", "spearman", "spearman_exclusions"]),
        ("per_family.csv", families, ["cohort", "model", "seed", "hssp_family", "component", "parents", "count", "accuracy", "parent_macro_mae"]))


def write_outputs(report, parents, families):
    (HERE / "results_summary.json").write_bytes(json_bytes(report))
    for name, rows, fields in tables(report, parents, families):
        subset = [{key: row.get(key) for key in fields} for row in rows]
        (HERE / name).write_bytes(csv_bytes(subset, fields))
