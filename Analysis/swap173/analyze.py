"""Verify and publish the twelve corrected swap-only 173-channel fits.

Only the Python standard library is required. Every checkpoint/validation gate is
checked before opening new test outcomes. Historical 149-channel predictions are
read from their independently verified publication, never re-fitted or replaced.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "local_heads"))
from evaluate_results import digest, load_publication, read_csv, read_json, write_outputs
from local_metrics import (aggregate_seed_metrics, correctness, finite, paired_bootstrap,
                           require_close, score, validate_predictions)

HEADS = ("whole_chain_mean", "local_mean")
OBJECTIVES = ("regression", "ranking")
SEEDS = (137, 271, 409)


def expected_runs():
    return [f"swap/{objective}/{head}/seed-{seed}" for objective in OBJECTIVES
            for head in HEADS for seed in SEEDS]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to publish an empty table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_record(path):
    return dict(path=os.path.relpath(path, ROOT).replace("\\", "/"), sha256=digest(path))


def verify_history(history, complete, objective):
    if [r["epoch"] for r in history] != list(range(1, complete["epochs_run"] + 1)):
        raise ValueError("Missing or duplicated history epochs")
    best = None
    for row in history:
        if finite(row["seconds"]) < 0 or finite(row["train_loss"]) < 0:
            raise ValueError("Invalid training history")
        value = row["validation"]
        if best is None:
            best = row
        elif objective == "regression" and value["mae"] < best["validation"]["mae"]:
            best = row
        elif objective == "ranking":
            incumbent = best["validation"]
            if value["family_macro_accuracy"] > incumbent["family_macro_accuracy"] + 1e-12 or (
                abs(value["family_macro_accuracy"] - incumbent["family_macro_accuracy"]) <= 1e-12
                and value["ranking_loss"] < incumbent["ranking_loss"]):
                best = row
    if best is None or best["epoch"] != complete["best_epoch"] or best["validation"] != complete["validation"]:
        raise ValueError("Checkpoint does not follow its validation history")


def completion_gate(run):
    """Do not read test_results.json until every selected fit has been verified."""
    selection = read_json(run / "selection.json")
    signature = selection["signature"]
    if tuple(signature["plan"]["seeds"]) != SEEDS or set(selection["runs"]) != set(expected_runs()):
        raise ValueError("All twelve prespecified fits and three seeds are required")
    if selection["test_opened"] is not False:
        raise ValueError("Validation evidence was not frozen before test evaluation")
    if (selection.get("primary_head"), selection.get("primary_objective")) != ("local_mean", "ranking"):
        raise ValueError("The prespecified patch-ranking primary comparison changed")
    if signature["q_orientation"] != "variant_minus_reference_stability":
        raise ValueError("Unexpected score orientation")
    registry, histories, sources = {}, {}, []
    for run_id in expected_runs():
        directory = run / run_id
        complete = read_json(directory / "complete.json")
        config = read_json(directory / "config.json")
        _, objective, head, seed_text = run_id.split("/")
        identity = ("swap", objective, head, int(seed_text.removeprefix("seed-")), False)
        if tuple(complete[k] for k in ("condition", "objective", "head", "seed", "control")) != identity:
            raise ValueError("Completed fit identity differs")
        if complete["signature"] != signature or complete != selection["runs"][run_id]:
            raise ValueError("Selected completion record/signature differs")
        for field, filename in (("head_sha256", "head.pt"), ("validation_sha256", "validation_metrics.json")):
            if complete[field] != digest(directory / filename):
                raise ValueError("Selected artifact changed: " + filename)
        for filename in ("config.json", "history.json", "signature.json"):
            if complete.get(filename.replace(".json", "_sha256")) != digest(directory / filename):
                raise ValueError("Sealed training evidence changed: " + filename)
        if read_json(directory / "signature.json") != signature:
            raise ValueError("Individual fit signature differs")
        if config["test_used_for_selection"] or config["backbone_digest_before"] != config["backbone_digest_after"]:
            raise ValueError("Frozen-weight or test-selection invariant failed")
        if not config["head_nonzero_gradient_verified"] or config["input_width"] != 173 or config["feature_standardization"] != "none":
            raise ValueError("Head/feature invariants failed")
        if config["parameters"] != 15360:
            raise ValueError("Unexpected mean-head parameter count")
        history = read_json(directory / "history.json")
        verify_history(history, complete, objective)
        histories[run_id] = history
        registry[run_id] = dict(run_id=run_id, condition="swap", objective=objective, head=head,
            seed=identity[3], best_epoch=complete["best_epoch"], epochs_run=complete["epochs_run"],
            validation=complete["validation"], head_sha256=complete["head_sha256"],
            validation_sha256=complete["validation_sha256"], parameters=config["parameters"],
            units=config["units"], recorded_training_validation_seconds=sum(r["seconds"] for r in history))
        for filename in ("complete.json", "config.json", "signature.json", "head.pt", "last.pt", "history.json", "validation_metrics.json"):
            path = directory / filename
            if path.exists():
                sources.append(source_record(path))
    for objective in OBJECTIVES:
        metric = "mae" if objective == "regression" else "family_macro_accuracy"
        means = {head: statistics.mean(registry[f"swap/{objective}/{head}/seed-{s}"]["validation"][metric]
                                     for s in SEEDS) for head in HEADS}
        for head in HEADS:
            require_close(means[head], selection["mean_validation"][objective][head], "validation mean")
        chosen = min(HEADS, key=lambda h: (means[h] if objective == "regression" else -means[h], HEADS.index(h)))
        if selection["selected"][objective] != chosen:
            raise ValueError("Descriptive architecture selection differs from validation")
        for seed in SEEDS:
            schedules = [{r["epoch"]: r["sampling_sha256"] for r in histories[f"swap/{objective}/{h}/seed-{seed}"]}
                         for h in HEADS]
            for epoch in schedules[0].keys() & schedules[1].keys():
                if schedules[0][epoch] != schedules[1][epoch]:
                    raise ValueError("Matched heads used different pair/order schedules")
    # All validation-selected model hashes have now been verified.
    test = read_json(run / "test_results.json")
    if test["signature"] != signature or test["selection_sha256"] != digest(run / "selection.json"):
        raise ValueError("Test result signature/selection differs")
    if test["selected"] != selection["selected"] or set(test["results"]) != set(expected_runs()) | {"frozen"}:
        raise ValueError("Test results do not cover the fixed fit matrix")
    if test.get("primary_head") != "local_mean":
        raise ValueError("Test completion changed the fixed primary head")
    return signature, selection, test, registry, histories, sources


def prediction_values(record, truth, objective):
    """Convert native stabilizing q into the historical positive-destabilizing score."""
    rows = []
    for raw in record["predictions"]:
        pid = raw["pair_id"]
        if pid not in truth:
            raise ValueError("Unknown predicted pair")
        expected = truth[pid]
        require_close(raw["d"], -expected["target"], "native target sign")
        for source, dest in (("family", "hssp_family"), ("component", "component"), ("parent_id", "parent_id")):
            if raw[source] != expected[dest]:
                raise ValueError("Prediction grouping differs from historical truth")
        for key in ("swapped_indices", "region_indices"):
            if key in expected and " ".join(map(str, raw[key])) != expected[key]:
                raise ValueError("Prediction mask/site identity differs")
        if raw["restores_wild_type"] != expected["restores_wild_type"]:
            raise ValueError("Prediction subgroup differs")
        canonical = -finite(raw["q"])
        if objective == "regression":
            require_close(raw["prediction"], canonical, "regression sign")
        rows.append(dict(pair_id=pid, parent_id=raw["parent_id"], hssp_family=raw["family"],
                         component=raw["component"], target=raw["target"], prediction=canonical))
    values = validate_predictions(rows, truth)
    metrics, parents, families = score(truth, values, objective == "regression")
    for field, old in (("parent_then_family_accuracy", "family_macro_accuracy"),
                       ("ranking_loss", "ranking_loss"),
                       ("median_within_parent_spearman", "median_within_parent_spearman")):
        require_close(metrics[field], record["metrics"][old], "recomputed " + field)
    if objective == "regression":
        for field in ("mae", "rmse"):
            require_close(metrics[field], record["metrics"][field], "recomputed " + field)
    return values, metrics, parents, families


def verify_frozen_parity(current, historical, truth):
    if current.keys() != historical.keys() or current.keys() != truth.keys():
        raise ValueError("Frozen reference pair coverage differs")
    error = max(abs(current[pid] - historical[pid]) for pid in truth)
    if error > 1e-6:
        raise ValueError("Frozen scores differ from the existing reference")
    if any(correctness(current[pid], row["target"]) != correctness(historical[pid], row["target"])
           for pid, row in truth.items()):
        raise ValueError("Frozen ranking decisions changed")
    return dict(maximum_absolute_score_difference=error, tolerance=1e-6,
                pairs=len(truth), identical_ranking_decisions=True,
                reference_used="Exact historical 149-channel publication frozen scores")


def family_energy_errors(truth, predictions, families):
    """Add pair-weighted energy errors, distinct from equal-parent family MAE."""
    errors = defaultdict(list)
    for pid, row in truth.items():
        errors[row["hssp_family"]].append(predictions[pid] - row["target"])
    for family in families:
        values = errors[family["hssp_family"]]
        family["pair_weighted_mae"] = statistics.mean(abs(v) for v in values)
        family["pair_weighted_rmse"] = math.sqrt(statistics.mean(v * v for v in values))


def historical_schedule_audit(histories, published_rows):
    """Pair the realized sampled pairs/orders across widths, not just the seeds."""
    old = defaultdict(dict)
    for row in published_rows:
        run_id, epoch = row["run_id"], int(row["epoch"])
        if epoch in old[run_id]:
            raise ValueError("Duplicated historical sampling epoch")
        old[run_id][epoch] = row["sampling_sha256"]
    result = {}
    for run_id in expected_runs():
        current = {r["epoch"]: r["sampling_sha256"] for r in histories[run_id]}
        if run_id not in old:
            raise ValueError("Missing historical matched sampling history")
        common = sorted(current.keys() & old[run_id].keys())
        if not common:
            raise ValueError("No common epochs for a historical feature comparison")
        if any(current[epoch] != old[run_id][epoch] for epoch in common):
            raise ValueError("149/173 sampled pair/order schedules differ: " + run_id)
        result[run_id] = dict(matching_common_epochs=len(common), first_epoch=common[0], last_epoch=common[-1],
                              epochs_173=len(current), epochs_149=len(old[run_id]))
    return dict(all_common_epoch_hashes_match=True, runs=result,
                scope="Exact sampled pair IDs and order indices match over every common epoch; widths may stop at different epochs. Same seed does not imply identical parameter initialization across input widths.")


def historical_protocol_audit(signature, old_signature):
    fields = ("seeds", "orders", "order_seed", "maximum_epochs", "batch_size", "hidden_width",
              "attention_heads", "objectives", "device", "threads")
    for key in fields:
        if signature["plan"][key] != old_signature["plan"][key]:
            raise ValueError("149/173 training protocol differs: " + key)
    for key in ("checkpoint_sha256", "source_sha256"):
        if signature[key] != old_signature[key]:
            raise ValueError("149/173 frozen ProteinMPNN identity differs: " + key)
    if signature["datasets"]["swap"] != old_signature["datasets"]["swap"]:
        raise ValueError("149/173 source swap manifest differs")
    shared = {}
    for filename, expected in old_signature["code"].items():
        if signature["code"].get("scorer/" + filename) != expected:
            raise ValueError("149/173 shared training implementation differs: " + filename)
        shared[filename] = expected
    return dict(matching_plan_fields={key: signature["plan"][key] for key in fields},
                matching_shared_code_sha256=shared, matching_backbone_checkpoint_sha256=signature["checkpoint_sha256"],
                matching_backbone_source_sha256=signature["source_sha256"],
                matching_swap_manifest_sha256=signature["datasets"]["swap"],
                initialization_note="149 and173 input dimensions change parameter shapes and fan-in; shared seeds do not make their initialized weights identical.")


def analyze(run, historical, draws=10000, archived_historical_frozen=None):
    signature, selection, test, registry, histories, sources = completion_gate(run)
    old_manifest, truth, old_registry, _, old_predictions = load_publication(historical)
    if signature["datasets"]["swap"] != old_manifest["source_dataset_sha256"]["swap"]:
        raise ValueError("New and historical cohorts differ")
    if signature["checkpoint_sha256"] != old_manifest["source_checkpoint_sha256"]:
        raise ValueError("New and historical ProteinMPNN checkpoints differ")
    if len(truth["validation"]) != 952 or len(truth["test"]) != 885:
        raise ValueError("Expected exact corrected held-out cohort counts")
    historical_source = ROOT / signature["plan"]["historical_frozen"]
    if not historical_source.is_file():
        historical_source = archived_historical_frozen or HERE / "historical_frozen_source.json"
    historical_source_sha = digest(historical_source)
    if historical_source_sha != signature["historical_frozen_sha256"]:
        raise ValueError("Historical frozen provenance source changed")
    expected_sources = [r for r in old_manifest["source_artifacts"] if r.get("role") == "frozen_reference"]
    if len(expected_sources) != 1 or expected_sources[0]["sha256"] != historical_source_sha:
        raise ValueError("Historical frozen source is not the published source artifact")
    protocol_parity = historical_protocol_audit(signature, read_json(historical_source)["signature"])
    schedule_parity = historical_schedule_audit(histories, read_csv(historical / "training_history.csv"))
    selection_sha = digest(run / "selection.json")
    models, by_model, parent_rows, family_rows, prediction_rows = {}, {}, [], [], []
    for width in (173, 149):
        for objective in OBJECTIVES:
            for head in HEADS:
                model = f"features{width}/swap/{objective}/{head}"
                per_seed, validation_metrics = [], []
                by_model[model] = {}
                for seed in SEEDS:
                    run_id = f"swap/{objective}/{head}/seed-{seed}"
                    for split in ("validation", "test"):
                        if width == 173:
                            path = run / run_id / f"{split}_metrics.json"
                            record = read_json(path)
                            if split == "test":
                                if record["signature"] != signature or record["selection_sha256"] != selection_sha:
                                    raise ValueError("Test predictions differ from frozen selection")
                                if record["head_sha256"] != registry[run_id]["head_sha256"] or record["metrics"] != test["results"][run_id]:
                                    raise ValueError("Test checkpoint/summary differs")
                                sources.append(source_record(path))
                            elif record["metrics"] != registry[run_id]["validation"]:
                                raise ValueError("Validation metrics differ from completion")
                            values, metrics, parents, families = prediction_values(record, truth[split], objective)
                        else:
                            values = old_predictions[split, run_id]
                            metrics, parents, families = score(truth[split], values, objective == "regression")
                        if objective == "regression":
                            family_energy_errors(truth[split], values, families)
                        identifier = f"features{width}/{run_id}"
                        parent_rows.extend(dict(run_id=identifier, split=split, **r) for r in parents)
                        family_rows.extend(dict(run_id=identifier, split=split, **r) for r in families)
                        prediction_rows.extend(dict(split=split, run_id=identifier, pair_id=pid,
                            parent_id=truth[split][pid]["parent_id"], hssp_family=truth[split][pid]["hssp_family"],
                            component=truth[split][pid]["component"], target=truth[split][pid]["target"],
                            canonical_score=value, regression_prediction=value if objective == "regression" else "")
                            for pid, value in sorted(values.items()))
                        if split == "test":
                            per_seed.append(dict(seed=seed, **metrics))
                            by_model[model][seed] = values
                        else:
                            validation_metrics.append(dict(seed=seed, **metrics))
                models[model] = dict(condition=f"swap_features{width}", objective=objective, head=head,
                    input_width=width, units="kcal/mol" if objective == "regression" else "dimensionless",
                    per_seed=per_seed, aggregate=aggregate_seed_metrics(per_seed), validation=validation_metrics)
    frozen_record = read_json(run / "frozen/test_metrics.json")
    if frozen_record["signature"] != signature or frozen_record["selection_sha256"] != selection_sha:
        raise ValueError("Frozen reference differs from this evaluation")
    if frozen_record["score"] != "mean_log_likelihood_variant_minus_reference" or frozen_record["metrics"] != test["results"]["frozen"]:
        raise ValueError("Frozen score convention/completion differs")
    current_frozen, _, _, _ = prediction_values(frozen_record, truth["test"], "ranking")
    fixed_frozen = old_predictions["test", "frozen"]
    parity = verify_frozen_parity(current_frozen, fixed_frozen, truth["test"])
    sources.extend(source_record(run / filename) for filename in
                   ("selection.json", "test_results.json", "frozen/test_metrics.json"))
    frozen, fp, ff = score(truth["test"], fixed_frozen)
    parent_rows.extend(dict(run_id="frozen", split="test", **r) for r in fp)
    family_rows.extend(dict(run_id="frozen", split="test", **r) for r in ff)
    prediction_rows.extend(dict(split="test", run_id="frozen", pair_id=pid,
        parent_id=truth["test"][pid]["parent_id"], hssp_family=truth["test"][pid]["hssp_family"],
        component=truth["test"][pid]["component"], target=truth["test"][pid]["target"],
        canonical_score=value, regression_prediction="") for pid, value in sorted(fixed_frozen.items()))
    zero_values = {pid: 0. for pid in truth["test"]}
    zero = score(truth["test"], zero_values, regression=True)[0]
    references = {"frozen": {seed: fixed_frozen for seed in SEEDS},
                  "zero": {seed: zero_values for seed in SEEDS}}
    contrasts = []

    def compare(label, left, right, metric="accuracy", primary=False):
        value = paired_bootstrap(truth["test"], by_model[left], references.get(right, by_model.get(right)),
                                 list(SEEDS), metric, draws=draws)
        contrasts.append(dict(contrast=label, left=left, right=right, primary=primary, **value))

    def model(width, objective, head):
        return f"features{width}/swap/{objective}/{head}"

    compare("primary_173_patch_ranking_minus_frozen", model(173, "ranking", "local_mean"), "frozen", primary=True)
    for objective in OBJECTIVES:
        local, whole = model(173, objective, "local_mean"), model(173, objective, "whole_chain_mean")
        compare(f"173_{objective}_local_minus_whole_accuracy", local, whole)
        for head in HEADS:
            current = model(173, objective, head)
            if current != model(173, "ranking", "local_mean"):
                compare(f"173_{objective}_{head}_minus_frozen_accuracy", current, "frozen")
            compare(f"{objective}_{head}_173_minus_149_accuracy", current, model(149, objective, head))
            if objective == "regression":
                compare(f"173_{head}_regression_minus_zero_mae", current, "zero", "mae")
                compare(f"{head}_173_minus_149_mae", current, model(149, objective, head), "mae")
        if objective == "regression":
            compare("173_regression_local_minus_whole_mae", local, whole, "mae")
    subgroups = {}
    for field in ("genuine_double_mutants", "restores_wild_type"):
        subset = {pid: row for pid, row in truth["test"].items() if row[field]}
        subgroups[field] = dict(count=len(subset), models={})
        if subset:
            for key, values in by_model.items():
                metrics = [score(subset, {pid: values[s][pid] for pid in subset}, "/regression/" in key)[0] for s in SEEDS]
                subgroups[field]["models"][key] = aggregate_seed_metrics(metrics)
            subgroups[field]["frozen"] = score(subset, {pid: fixed_frozen[pid] for pid in subset})[0]
    report = dict(status="completed_twelve_swap173_fits_independently_verified", primary_fits=12,
        historical_comparison_fits=12, seeds=list(SEEDS), primary_head="local_mean",
        selected_architectures=selection["selected"], selection_role="Descriptive validation choice; primary remains prespecified local_mean ranking",
        training_count=26408, validation_count=952, test_count=885, test_parents=frozen["parents"],
        test_hssp_families=frozen["hssp_families"], test_components=frozen["corrected_components"],
        models=models, frozen_baseline=frozen, zero_ddg_baseline=zero, frozen_historical_parity=parity,
        historical_protocol_audit=protocol_parity, historical_sampling_audit=schedule_parity,
        historical_frozen_source=source_record(historical_source),
        contrasts=contrasts, subgroups=subgroups,
        compute=dict(recorded_epochs=sum(r["epochs_run"] for r in registry.values()),
            recorded_training_validation_seconds=sum(r["recorded_training_validation_seconds"] for r in registry.values()),
            scope="Sum of recorded epoch durations; excludes cache work, startup, test scoring, analysis and GitHub publishing."),
        methods=dict(features="128 decoder +21 identity +21 log probabilities +placed logp +entropy +placed-minus-best margin; no channel standardization",
            orders="Same eight stability_orders_v1 orders as historical pipeline; one shared order per training pair, mean of eight head predictions for evaluation",
            accuracy="Pairs within parent, parents within HSSP family, families equally; prediction ties within1e-8 receive half credit",
            seed_aggregation="Mean and sample SD of seed metrics; do not average predictions before scoring",
            regression="MAE/RMSE only for energy-regression outputs and zero; no kcal/mol errors for hinge or frozen likelihood scores",
            uncertainty=f"{draws} paired corrected-component bootstrap draws with seed137; all nested families, models and seeds retained",
            spearman="Median per-parent Spearman, requiring20 contrasts and nonconstant vectors; exclusions recorded"),
        limitations=["The held-out labels were inspected in earlier studies; this is retrospective internal evaluation.",
            "68,273 is a distinct broader resolved swap CV cohort, not the number of available training pairs on this corrected split.",
            "The 26,408 training swaps are the reconciled resolved training partition; validation952 and test885 remain separate.",
            "Adding24 input channels also increases first-layer head capacity; the matched comparison estimates this representation change as implemented.",
            "Ranking versus regression changes loss, sampling, regularization and checkpoint criterion together.",
            "Paired intervals are pointwise95% intervals conditional on these fits and eight held-out components; secondary contrasts are exploratory."],
        source_signature=signature, selection_sha256=selection_sha,
        historical_publication_sha256=digest(historical / "publication_manifest.json"), source_artifacts=sources)
    return report, parent_rows, family_rows, prediction_rows, registry, histories


def render_readme(report):
    lines = ["# Corrected swap-only 173-feature rerun", "",
        "All twelve fits completed and their checkpoint, validation, prediction and metric checks passed.", "",
        "The run uses **26,408 training swaps, 952 validation swaps and 885 test swaps**. "
        "These are the existing corrected, reconciled, uncertainty-screened partitions. "
        "Kirti's **68,273** contrasts belong to a broader, separately prepared family-CV cohort; "
        "that total is not the training count on this fixed split. The separate 68,171 two-site mixed-pool changes are not all composition-preserving swaps.", "",
        "The fit matrix is whole-chain mean and patch-local mean, each under ranking and regression, "
        "with seeds 137/271/409. The primary comparison is the prespecified patch-local ranking head versus "
        "the existing frozen ProteinMPNN reference. Local versus whole-chain estimates the contribution of locality. "
        "Validation chooses checkpoints; its descriptive architecture choice does not replace the fixed primary head.", "",
        "The 173 residue inputs are 128 decoder states, 21 identity indicators, 21 ProteinMPNN log probabilities "
        "(including X), and three summaries: placed-residue log probability, entropy and placed-minus-best margin. "
        "The implemented margin is not the best-minus-second-best gap. Features are unstandardized, matching the "
        "historical pipeline. The extra channels are reconstructed per decoding order from the frozen output projection. "
        "Training samples one order per pair; evaluation averages eight head predictions. A fused feature-average tensor is not used.", "",
        "## Test results", "",
        "Mean ± sample SD across all three seeds; energy errors are in kcal/mol. "
        "Accuracy averages within parent, then family, and then across families.", "",
        "| Inputs | Objective | Head | Accuracy (%) | MAE | RMSE | Median parent Spearman |",
        "|---|---|---|---:|---:|---:|---:|"]
    def shown(aggregate, key, factor=1):
        value = aggregate.get(key)
        if not value:
            return "—"
        return f"{factor * value['mean']:.4f} ± {factor * value['sd']:.4f}" if value["sd"] is not None else f"{factor * value['mean']:.4f}"
    for _, row in report["models"].items():
        a = row["aggregate"]
        lines.append(f"| {row['input_width']} | {row['objective']} | {row['head']} | {shown(a, 'parent_then_family_accuracy', 100)} | {shown(a, 'mae')} | {shown(a, 'rmse')} | {shown(a, 'median_within_parent_spearman')} |")
    frozen, zero = report["frozen_baseline"], report["zero_ddg_baseline"]
    lines += ["", f"Frozen ranking accuracy: **{100 * frozen['parent_then_family_accuracy']:.4f}%**. "
        f"Zero-predictor MAE: **{zero['mae']:.4f}**, RMSE: **{zero['rmse']:.4f}**. "
        "Frozen scores and all pairwise ranking decisions agree with the historical reference within the recorded tolerance.", "",
        "## Paired comparisons", "",
        "All differences are left minus right. Positive accuracy differences favor the left; negative MAE differences favor the left. "
        "Intervals resample intact corrected components and retain all nested families and seeds.", "",
        "| Comparison | Difference | Pointwise 95% interval |", "|---|---:|---:|"]
    for row in report["contrasts"]:
        is_accuracy = row["metric"] == "parent_then_hssp_family_accuracy"
        factor, unit = (100, "pp") if is_accuracy else (1, "kcal/mol")
        lo, hi = row["interval_95_percentile"]
        lines.append(f"| {row['contrast']} | {factor * row['difference']:+.4f} {unit} | [{factor * lo:+.4f}, {factor * hi:+.4f}] |")
    primary = next(row for row in report["contrasts"] if row["primary"])
    lo, hi = primary["interval_95_percentile"]
    interpretation = ("The primary interval is above zero and supports improved ranking on these held-out components."
                      if lo > 0 else "The primary interval is below zero and favors frozen ProteinMPNN."
                      if hi < 0 else "The primary interval includes zero; superiority over frozen ProteinMPNN is unresolved.")
    lines += ["", interpretation, "", "## Evidence and limits", "",
        "The 173-versus-149 comparisons are paired observational comparisons using identical held-out pair IDs, targets and seeds; the 149 checkpoints and "
        "predictions are historical, verified outputs. Both representations use the corrected per-order pipeline, the same eight decoding orders and no "
        "channel standardization. The added dimensions also increase first-layer capacity. The held-out test was inspected "
        "in prior work, so this is a retrospective internal comparison, not new external validation.", "",
        "There are only eight held-out corrected components. Intervals are conditional on these fitted seeds and are "
        "pointwise, with no multiplicity correction for the secondary comparisons. MAE applies to regression outputs and "
        "the zero baseline; uncalibrated ranking and likelihood scores have no kcal/mol MAE.", "",
        f"Recorded training plus validation durations total **{report['compute']['recorded_training_validation_seconds'] / 60:.2f} minutes** "
        f"over **{report['compute']['recorded_epochs']} epochs**. This excludes feature preparation, process startup, "
        "test evaluation, analysis and uploads; it is not end-to-end wall time.", "",
        "[Full results](results_summary.json), [metrics](metrics_summary.csv), [paired contrasts](contrasts.csv), "
        "[per-family results](per_family.csv), [per-parent results](per_parent.csv), "
        "[checkpoint registry](checkpoint_registry.json), [training histories](training_history.csv), "
        "and [all held-out predictions](heldout_predictions.csv) retain the supporting evidence.", "",
        "Recompute after restoring the run artifacts and the existing local-head publication:", "",
        "```powershell", "python -S -B Analysis/swap173/analyze.py --run Results/swap173-20261201", "```", ""]
    return "\n".join(lines)


def publish(run, historical, output=HERE, draws=10000):
    report, parents, families, predictions, registry, histories = analyze(
        run, historical, draws, archived_historical_frozen=output / "historical_frozen_source.json")
    output.mkdir(parents=True, exist_ok=True)
    write_outputs(output, report, parents, families)
    write_csv(output / "per_family.csv", families)
    write_csv(output / "heldout_predictions.csv", predictions)
    write_json(output / "checkpoint_registry.json", dict(runs=list(registry.values())))
    history_rows = [dict(run_id=run_id, epoch=r["epoch"], train_loss=r["train_loss"],
        validation_accuracy=r["validation"]["family_macro_accuracy"], validation_mae=r["validation"].get("mae"),
        validation_ranking_loss=r["validation"]["ranking_loss"], stale_epochs=r["stale_epochs"],
        sampling_sha256=r["sampling_sha256"], seconds=r["seconds"],
        selected_checkpoint=r["epoch"] == registry[run_id]["best_epoch"])
        for run_id, history in histories.items() for r in history]
    write_csv(output / "training_history.csv", history_rows)
    write_json(output / "compute_profile.json", report["compute"])
    historical_bytes = (ROOT / report["historical_frozen_source"]["path"]).read_bytes()
    (output / "historical_frozen_source.json").write_bytes(historical_bytes)
    (output / "README.md").write_text(render_readme(report), encoding="utf-8")
    names = ("results_summary.json", "metrics_summary.csv", "contrasts.csv", "per_parent.csv", "per_family.csv",
             "heldout_predictions.csv", "checkpoint_registry.json", "training_history.csv", "compute_profile.json", "README.md",
             "historical_frozen_source.json")
    write_json(output / "publication_manifest.json", dict(schema_version=1, primary_fits=12,
        source_selection_sha256=report["selection_sha256"], historical_publication_sha256=report["historical_publication_sha256"],
        exports={name: digest(output / name) for name in names},
        code_sha256={"analyze.py": digest(Path(__file__)), "local_metrics.py": digest(HERE.parent / "local_heads/local_metrics.py")},
        test_opened_only_after_all_fit_checks=True))
    return dict(status=report["status"], primary_fits=12, historical_comparison_fits=12,
                test_pairs=885, test_components=report["test_components"],
                primary=next(row for row in report["contrasts"] if row["primary"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Results/swap173-20261201")
    parser.add_argument("--historical", type=Path, default=HERE.parent / "local_heads")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(publish(args.run.resolve(), args.historical.resolve(), args.output.resolve(), args.draws), indent=2))


if __name__ == "__main__":
    main()
