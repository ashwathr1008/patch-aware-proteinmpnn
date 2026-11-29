"""Recalculate matched local-head results from compact public tables, using stdlib."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from local_metrics import (TIE_TOLERANCE, aggregate_seed_metrics, correctness, finite, paired_bootstrap, preference, require_close,
                           score, validate_predictions, validate_truth)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADS = ("whole_chain_mean", "local_mean", "local_attention")
OBJECTIVES = ("regression", "ranking")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def boolean(value):
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise ValueError("Invalid Boolean flag")


def model_id(condition, objective, head):
    return f"{condition}/{objective}/{head}"


def expected_models():
    return [model_id(condition, objective, head) for condition in ("swap", "mixed")
            for objective in OBJECTIVES for head in (HEADS if condition == "swap" else HEADS[:1])]


def best_history_epoch(rows, objective):
    best = None
    for row in sorted(rows, key=lambda row: row["epoch"]):
        if best is None:
            best = row
        elif objective == "regression" and row["validation_mae"] < best["validation_mae"]:
            best = row
        elif objective == "ranking":
            a, b = row["validation_accuracy"], best["validation_accuracy"]
            if a > b + 1e-12 or (abs(a - b) <= 1e-12 and row["validation_ranking_loss"] < best["validation_ranking_loss"]):
                best = row
    return best


def validate_histories(rows, registry):
    grouped = defaultdict(list)
    for raw in rows:
        key = raw["run_id"]
        if key not in registry:
            raise ValueError("Unknown history run")
        row = dict(raw, epoch=int(raw["epoch"]), validation_accuracy=finite(raw["validation_accuracy"]),
                   validation_ranking_loss=finite(raw["validation_ranking_loss"]),
                   validation_mae=finite(raw["validation_mae"]) if raw["validation_mae"] != "" else None,
                   selected_checkpoint=boolean(raw["selected_checkpoint"]))
        if finite(row["train_loss"]) < 0 or finite(row["seconds"]) < 0 or int(row["stale_epochs"]) < 0:
            raise ValueError("Invalid history values")
        grouped[key].append(row)
    if set(grouped) != set(registry):
        raise ValueError("Missing training histories")
    for key, entries in grouped.items():
        entry = registry[key]
        if sorted(row["epoch"] for row in entries) != list(range(1, entry["epochs_run"] + 1)):
            raise ValueError("History epochs missing or duplicated")
        best = best_history_epoch(entries, entry["objective"])
        if [r["epoch"] for r in entries if r["selected_checkpoint"]] != [best["epoch"]] or best["epoch"] != entry["best_epoch"]:
            raise ValueError("Checkpoint does not follow validation selection")
        require_close(best["validation_accuracy"], entry["validation"]["family_macro_accuracy"], "best validation accuracy")
        require_close(best["validation_ranking_loss"], entry["validation"]["ranking_loss"], "best validation ranking loss")
        if entry["objective"] == "regression":
            require_close(best["validation_mae"], entry["validation"]["mae"], "best validation MAE")
    # All three swap architectures must see the same sampled pairs/orders in each
    # common epoch for a given objective/seed, including differently stopped fits.
    for objective in OBJECTIVES:
        seeds = {r["seed"] for r in registry.values() if not r["control"]}
        for seed in seeds:
            histories = [grouped[f"swap/{objective}/{head}/seed-{seed}"] for head in HEADS]
            by_epoch = [{row["epoch"]: row["sampling_sha256"] for row in history} for history in histories]
            for epoch in set.intersection(*(set(values) for values in by_epoch)):
                if len({values[epoch] for values in by_epoch}) != 1:
                    raise ValueError("Architecture training schedules differ")
    return grouped


def load_publication(directory):
    manifest = read_json(directory / "publication_manifest.json")
    if manifest["schema_version"] != 1 or manifest["primary_fits"] != 24:
        raise ValueError("Unexpected local-head publication schema")
    required = {"heldout_pairs.csv", "heldout_predictions.csv", "training_history.csv", "checkpoint_registry.json", "validation_selection.json"}
    if set(manifest["exports"]) != required:
        raise ValueError("Unexpected exported input table set")
    for name, expected in manifest["exports"].items():
        if digest(directory / name) != expected:
            raise ValueError("Export checksum mismatch: " + name)
    seeds = manifest["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Three prespecified seeds required")
    truth_rows = defaultdict(list)
    for raw in read_csv(directory / "heldout_pairs.csv"):
        row = dict(raw, resolved=boolean(raw["resolved"]), restores_wild_type=boolean(raw["restores_wild_type"]),
                   genuine_double_mutants=boolean(raw["genuine_double_mutants"]), uncertainty=finite(raw["uncertainty"]))
        if row["split"] not in ("validation", "test") or not row["resolved"] or row["uncertainty"] <= 0:
            raise ValueError("Invalid resolved held-out pair")
        if abs(finite(row["target"])) <= 2 * row["uncertainty"]:
            raise ValueError("Published pair does not pass the declared resolution rule")
        truth_rows[row["split"]].append(row)
    truth = {split: validate_truth(truth_rows[split]) for split in ("validation", "test")}
    if set(truth["validation"]) & set(truth["test"]):
        raise ValueError("Held-out IDs cross validation/test")
    for grouping in ("parent_id", "hssp_family", "component"):
        if {row[grouping] for row in truth["validation"].values()} & {row[grouping] for row in truth["test"].values()}:
            raise ValueError("Held-out groups cross validation/test")
    registry_list = read_json(directory / "checkpoint_registry.json")["runs"]
    registry = {row["run_id"]: row for row in registry_list}
    expected = {f"{model}/seed-{s}" for model in expected_models() for s in seeds}
    expected.add("control/ranking/whole_chain_mean/seed-137")
    if len(registry_list) != 25 or set(registry) != expected:
        raise ValueError("Expected exactly 24 primary fits and one validation control")
    for key, entry in registry.items():
        condition, objective, head, seed = key.split("/")
        if (entry["condition"], entry["objective"], entry["head"], entry["seed"], entry["control"]) != (
                condition, objective, head, int(seed.removeprefix("seed-")), condition == "control"):
            raise ValueError("Published checkpoint identity differs from its run ID")
    history = validate_histories(read_csv(directory / "training_history.csv"), registry)
    selection = read_json(directory / "validation_selection.json")
    if selection["test_opened_when_frozen"] is not False:
        raise ValueError("Architecture selection was not frozen before opening test outputs")
    for objective in OBJECTIVES:
        metric = "mae" if objective == "regression" else "family_macro_accuracy"
        values = {head: statistics.mean(registry[f"swap/{objective}/{head}/seed-{s}"]["validation"][metric] for s in seeds) for head in HEADS}
        for head, value in values.items():
            require_close(value, selection["mean_validation"][objective][head], "architecture validation mean")
        chosen = min(HEADS, key=lambda h: (values[h] if objective == "regression" else -values[h], HEADS.index(h)))
        if chosen != selection["selected"][objective]:
            raise ValueError("Architecture selection differs from validation evidence")
    grouped = defaultdict(list)
    for raw in read_csv(directory / "heldout_predictions.csv"):
        split, run_id = raw["split"], raw["run_id"]
        if split not in truth or run_id not in registry and run_id != "frozen":
            raise ValueError("Unknown exported prediction group")
        if run_id == "frozen" and split != "test" or run_id.startswith("control/") and split != "validation":
            raise ValueError("Unexpected frozen/control prediction partition")
        row = dict(raw, target=finite(raw["target"]), prediction=finite(raw["canonical_score"]))
        require_close(raw["native_d"], -row["target"], "native target orientation")
        require_close(raw["native_q"], -row["prediction"], "native score orientation")
        if raw["predicted_preference"] != preference(row["prediction"], TIE_TOLERANCE) or raw["measured_preference"] != preference(row["target"]):
            raise ValueError("Published pair preference differs from its signed score")
        require_close(raw["ranking_credit"], correctness(row["prediction"], row["target"]), "pair ranking credit")
        if run_id != "frozen" and registry[run_id]["objective"] == "regression":
            require_close(raw["regression_prediction"], row["prediction"], "regression score orientation")
        elif raw["regression_prediction"] != "":
            raise ValueError("Uncalibrated ranking output marked as regression prediction")
        grouped[split, run_id].append(row)
    expected_groups = {(split, key) for key in registry for split in (("validation",) if key.startswith("control/") else ("validation", "test"))}
    expected_groups.add(("test", "frozen"))
    if set(grouped) != expected_groups:
        raise ValueError("Missing/extra fitted prediction groups")
    predictions = {key: validate_predictions(rows, truth[key[0]]) for key, rows in grouped.items()}
    return manifest, truth, registry, selection, predictions


def analyze(directory=HERE):
    manifest, truth, registry, selection, predictions = load_publication(directory)
    seeds = manifest["seeds"]
    result_models, parent_rows, family_rows = {}, [], []
    test_by_model = {}
    for model in expected_models():
        condition, objective, head = model.split("/")
        per_seed, validation_rows = [], []
        test_by_model[model] = {}
        for seed in seeds:
            run_id = f"{model}/seed-{seed}"
            for split in ("validation", "test"):
                values = predictions[split, run_id]
                metrics, parents, families = score(truth[split], values, objective == "regression")
                for target, source in ((parent_rows, parents), (family_rows, families)):
                    target.extend(dict(run_id=run_id, split=split, **row) for row in source)
                if split == "validation":
                    old = registry[run_id]["validation"]
                    for field, original in (("parent_then_family_accuracy", "family_macro_accuracy"),
                                            ("ranking_loss", "ranking_loss"), ("median_within_parent_spearman", "median_within_parent_spearman")):
                        require_close(metrics[field], old[original], "independent validation " + field)
                    if objective == "regression":
                        for field in ("mae", "rmse"):
                            require_close(metrics[field], old[field], "independent validation " + field)
                    validation_rows.append(dict(seed=seed, **metrics))
                else:
                    old = registry[run_id]["test_metrics"]
                    for field, original in (("parent_then_family_accuracy", "family_macro_accuracy"),
                                            ("ranking_loss", "ranking_loss"), ("median_within_parent_spearman", "median_within_parent_spearman")):
                        require_close(metrics[field], old[original], "independent test " + field)
                    if objective == "regression":
                        for field in ("mae", "rmse"):
                            require_close(metrics[field], old[field], "independent test " + field)
                    per_seed.append(dict(seed=seed, **metrics))
                    test_by_model[model][seed] = values
        result_models[model] = dict(condition=condition, objective=objective, head=head,
            units="kcal/mol" if objective == "regression" else "dimensionless",
            per_seed=per_seed, aggregate=aggregate_seed_metrics(per_seed), validation=validation_rows)
    frozen, fp, ff = score(truth["test"], predictions["test", "frozen"])
    for field, original in (("parent_then_family_accuracy", "family_macro_accuracy"),
                            ("ranking_loss", "ranking_loss"), ("median_within_parent_spearman", "median_within_parent_spearman")):
        require_close(frozen[field], manifest["frozen_source_metrics"][original], "independent frozen " + field)
    parent_rows.extend(dict(run_id="frozen", split="test", **row) for row in fp)
    family_rows.extend(dict(run_id="frozen", split="test", **row) for row in ff)
    control_id = "control/ranking/whole_chain_mean/seed-137"
    control = score(truth["validation"], predictions["validation", control_id])[0]
    require_close(control["parent_then_family_accuracy"], registry[control_id]["validation"]["family_macro_accuracy"], "control validation")
    unshuffled = score(truth["validation"], predictions["validation", "swap/ranking/whole_chain_mean/seed-137"])[0]
    control_comparison = dict(control_accuracy=control["parent_then_family_accuracy"],
        unshuffled_seed137_accuracy=unshuffled["parent_then_family_accuracy"],
        unshuffled_minus_control=unshuffled["parent_then_family_accuracy"] - control["parent_then_family_accuracy"],
        constant_reference_accuracy=score(truth["validation"], {pid: 1. for pid in truth["validation"]})[0]["parent_then_family_accuracy"],
        constant_variant_accuracy=score(truth["validation"], {pid: -1. for pid in truth["validation"]})[0]["parent_then_family_accuracy"],
        interpretation="One validation-selected shuffled-sign fit preserves parent sign balances. It is a diagnostic, not a null distribution or significance test; exceeding 50% alone is not evidence of leakage.")
    contrasts = []

    def compare(label, left_id, right_id, metric="accuracy", primary=False):
        right = ({s: predictions["test", "frozen"] for s in seeds} if right_id == "frozen" else test_by_model[right_id])
        value = paired_bootstrap(truth["test"], test_by_model[left_id], right, seeds, metric)
        contrasts.append(dict(contrast=label, left=left_id, right=right_id, primary=primary, **value))

    selected_rank = model_id("swap", "ranking", selection["selected"]["ranking"])
    compare("validation_selected_ranking_head_minus_frozen", selected_rank, "frozen", primary=True)
    for objective in OBJECTIVES:
        for left, right, label in (("local_mean", "whole_chain_mean", "locality"), ("local_attention", "local_mean", "attention")):
            a, b = model_id("swap", objective, left), model_id("swap", objective, right)
            compare(f"{objective}_{label}_accuracy", a, b)
            if objective == "regression":
                compare(f"{objective}_{label}_mae", a, b, "mae")
        a, b = model_id("swap", objective, HEADS[0]), model_id("mixed", objective, HEADS[0])
        compare(f"{objective}_swap_minus_mixed_accuracy", a, b)
        if objective == "regression":
            compare("regression_swap_minus_mixed_mae", a, b, "mae")
    for condition, heads in (("swap", HEADS), ("mixed", HEADS[:1])):
        for head in heads:
            compare(f"{condition}_{head}_ranking_minus_regression_accuracy", model_id(condition, "ranking", head), model_id(condition, "regression", head))
    subgroups = {}
    for field in ("genuine_double_mutants", "restores_wild_type"):
        subset = {pid: row for pid, row in truth["test"].items() if row[field]}
        if not subset:
            subgroups[field] = dict(count=0, models={})
            continue
        subgroups[field] = dict(count=len(subset), models={})
        for model, values in test_by_model.items():
            metrics = [score(subset, {pid: values[s][pid] for pid in subset}, "/regression/" in model)[0] for s in seeds]
            subgroups[field]["models"][model] = aggregate_seed_metrics(metrics)
        subgroups[field]["frozen"] = score(subset, {pid: predictions["test", "frozen"][pid] for pid in subset})[0]
    zero = score(truth["test"], {pid: 0. for pid in truth["test"]}, regression=True)[0]
    report = dict(status="completed_local_head_predictions_independently_verified", primary_fits=24,
        validation_control_fits=1, seeds=seeds, selected_architectures=selection["selected"],
        validation_count=len(truth["validation"]), test_count=len(truth["test"]),
        test_parents=frozen["parents"], test_hssp_families=frozen["hssp_families"], test_components=frozen["corrected_components"],
        models=result_models, frozen_baseline=frozen, zero_ddg_baseline=zero,
        shuffled_control_validation=control, shuffled_control_comparison=control_comparison, contrasts=contrasts, subgroups=subgroups,
        methods={"orientation": "Canonical score=-native q, aligned to reference_dG minus variant_dG; positive prefers reference A.",
            "accuracy": "Pairs within parent, parents within HSSP family, then equal families; prediction tie tolerance1e-8.",
            "uncertainty": "Paired corrected-component bootstrap, retaining nested HSSP families and all seeds together; 10000 draws seed137.",
            "spearman": "Within-parent exact-tie Spearman with at least20 contrasts and nonconstant vectors; median eligible parents per seed.",
            "seed_aggregation": "Mean and sample SD of seed-specific metrics; no best-test-seed selection or averaging predictions before accuracy.",
            "regression": "MAE/RMSE only for MSE-trained calibrated outputs; hinge scores are dimensionless.",
            "cohort": "Same reconciled uncertainty-resolved swap validation/test cohort for every objective, architecture and training-data condition."},
        limitations=["This is a resolved-subset extension on corrected internal splits; previous all-measured results remain a separate baseline.",
            "Prior test data were inspected; this is not a fresh blind external evaluation.",
            "Ranking versus regression changes loss, sampling, regularization and selection together, not only the loss.",
            "Local attention adds parameters; predictive improvement does not establish a physical interaction mechanism.",
            "Bootstrap intervals are pointwise 95% intervals; secondary contrasts have no multiple-comparison adjustment.",
            "Uncertainty intervals are conditional on these fits and the small number of held-out components."],
        publication_sha256=digest(directory / "publication_manifest.json"))
    return report, parent_rows, family_rows


def output_tables(report, parents, families):
    """Small human-readable tables, derived only from independently checked rows."""
    metrics = []
    for model, value in report["models"].items():
        row = dict(model=model, condition=value["condition"], objective=value["objective"], head=value["head"],
                   fitted_seeds=len(value["per_seed"]), test_pairs=report["test_count"],
                   test_parents=report["test_parents"], test_hssp_families=report["test_hssp_families"])
        for metric in ("parent_then_family_accuracy", "median_within_parent_spearman", "mae", "rmse"):
            aggregate = value["aggregate"].get(metric, {})
            row[metric + "_mean"] = aggregate.get("mean")
            row[metric + "_sd"] = aggregate.get("sd")
        metrics.append(row)
    for model, key in (("frozen_ProteinMPNN", "frozen_baseline"), ("zero_ddg", "zero_ddg_baseline")):
        value = report[key]
        row = dict(model=model, condition="deterministic_reference", objective="no_fit", head="",
                   fitted_seeds=0, test_pairs=report["test_count"], test_parents=report["test_parents"],
                   test_hssp_families=report["test_hssp_families"])
        for metric in ("parent_then_family_accuracy", "median_within_parent_spearman", "mae", "rmse"):
            row[metric + "_mean"] = value.get(metric)
            row[metric + "_sd"] = None
        metrics.append(row)
    contrasts = [dict(contrast=row["contrast"], left=row["left"], right=row["right"], primary=row["primary"],
                      metric=row["metric"], difference=row["difference"],
                      lower_95=row["interval_95_percentile"][0], upper_95=row["interval_95_percentile"][1],
                      corrected_components=row["corrected_components"], draws=row["draws"])
                 for row in report["contrasts"]]
    return (
        ("metrics_summary.csv", metrics, list(metrics[0])),
        ("contrasts.csv", contrasts, list(contrasts[0])),
        ("per_parent.csv", parents, ["run_id", "split", "parent_id", "hssp_family", "component", "count", "accuracy", "mae", "rmse", "spearman", "spearman_exclusions"]),
        ("per_family.csv", families, ["run_id", "split", "hssp_family", "component", "parents", "count", "accuracy", "parent_macro_mae"]))


def write_outputs(directory, report, parents, families):
    (directory / "results_summary.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    for name, rows, fields in output_tables(report, parents, families):
        with (directory / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
