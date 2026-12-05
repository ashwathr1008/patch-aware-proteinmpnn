"""Portable full-cohort regression comparison; no model loading or inference."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "local_heads"))
from evaluate_results import boolean, digest, read_csv, read_json
from local_metrics import (TIE_TOLERANCE, aggregate_seed_metrics, correctness, finite,
                           paired_bootstrap, preference, require_close, score,
                           validate_predictions, validate_truth)

HEADS = ("whole_chain_mean", "local_mean", "local_attention")
MODELS = ("swap/regression/whole_chain_mean", "swap/regression/local_mean",
          "swap/regression/local_attention", "mixed/regression/whole_chain_mean")
INPUTS = ("test_pairs.csv", "test_predictions.csv", "training_history.csv",
          "checkpoint_registry.json", "validation_selection.json")


def load(directory):
    manifest = read_json(directory / "publication_manifest.json")
    seeds = manifest["seeds"]
    if manifest["schema_version"] != 1 or manifest["primary_fits"] != 12 or seeds != [137, 271, 409]:
        raise ValueError("Unexpected full-cohort experiment")
    if set(manifest["exports"]) != set(INPUTS):
        raise ValueError("Incomplete full-cohort evidence")
    for name, expected in manifest["exports"].items():
        if digest(directory / name) != expected:
            raise ValueError("Export checksum mismatch: " + name)
    original = directory.parent / "family_retraining"
    for name, expected in manifest["original_bundle_sha256"].items():
        if digest(original / name) != expected:
            raise ValueError("Original all-measured publication changed: " + name)
    truth = validate_truth(read_csv(directory / "test_pairs.csv"))
    original_truth = {row["pair_id"]: row for row in read_csv(original / "test_pairs.csv")}
    if set(truth) != set(original_truth):
        raise ValueError("Full-cohort test IDs differ from original corrected test set")
    for pid, row in truth.items():
        old = original_truth[pid]
        if any(row[key] != old[key] for key in ("parent_id", "component", "reference_sequence", "variant_sequence")):
            raise ValueError("Original test identity or sequence differs")
        require_close(row["target"], old["target"], "original test target", tolerance=0.)
    registry_rows = read_json(directory / "checkpoint_registry.json")["runs"]
    registry = {row["run_id"]: row for row in registry_rows}
    expected = {f"{model}/seed-{s}" for model in MODELS for s in seeds}
    if len(registry_rows) != 12 or set(registry) != expected:
        raise ValueError("Expected exactly twelve full-cohort regression fits")
    old_manifest = read_json(original / "publication_manifest.json")
    original_checkpoints = {(row["model"], row["seed"]): row for row in old_manifest["checkpoints"]}
    for key, row in registry.items():
        condition, objective, head, seed = key.split("/")
        if (row["condition"], row["objective"], row["head"], row["seed"]) != (condition, objective, head, int(seed[5:])):
            raise ValueError("Checkpoint identity mismatch")
        if row["reused"] != (head == HEADS[0]):
            raise ValueError("Unexpected reuse/new-fit identity")
        if row["reused"]:
            old = original_checkpoints[condition, row["seed"]]
            if row["head_sha256"] != old["head_sha256"] or row["best_epoch"] != old["best_epoch"]:
                raise ValueError("Reused checkpoint bytes or selected epoch changed")
            require_close(row["validation"]["mae"], old["best_validation_mae"], "reused validation MAE", tolerance=1e-7)
    histories = defaultdict(list)
    for raw in read_csv(directory / "training_history.csv"):
        if raw["run_id"] not in registry:
            raise ValueError("Unknown history run")
        row = dict(raw, epoch=int(raw["epoch"]), validation_mae=finite(raw["validation_mae"]),
                   selected_checkpoint=boolean(raw["selected_checkpoint"]))
        if finite(raw["train_mse"]) < 0 or finite(raw["seconds"]) < 0 or int(raw["stale_epochs"]) < 0:
            raise ValueError("Invalid history values")
        histories[raw["run_id"]].append(row)
    if set(histories) != set(registry):
        raise ValueError("Missing training history")
    for key, rows in histories.items():
        entry = registry[key]
        if sorted(row["epoch"] for row in rows) != list(range(1, entry["epochs_run"] + 1)):
            raise ValueError("History epochs missing or duplicated")
        best = min(rows, key=lambda row: (row["validation_mae"], row["epoch"]))
        if best["epoch"] != entry["best_epoch"] or [row["epoch"] for row in rows if row["selected_checkpoint"]] != [best["epoch"]]:
            raise ValueError("Checkpoint differs from minimum validation MAE")
        require_close(best["validation_mae"], entry["validation"]["mae"], "best validation MAE", tolerance=1e-7 if entry["reused"] else 1e-10)
    selection = read_json(directory / "validation_selection.json")
    if selection["test_opened_when_frozen"] is not False:
        raise ValueError("Full-cohort selection not frozen before new test inference")
    means = {head: statistics.mean(registry[f"swap/regression/{head}/seed-{s}"]["validation"]["mae"] for s in seeds) for head in HEADS}
    for head, value in means.items():
        require_close(value, selection["mean_validation"][head], "architecture mean validation MAE")
    selected = min(HEADS, key=lambda head: (means[head], HEADS.index(head)))
    if selected != selection["selected"]:
        raise ValueError("Architecture selection differs from validation evidence")
    grouped = defaultdict(list)
    for raw in read_csv(directory / "test_predictions.csv"):
        if raw["run_id"] not in registry:
            raise ValueError("Unknown test prediction run")
        row = dict(raw, prediction=finite(raw["prediction"]), target=finite(raw["target"]))
        require_close(raw["native_q"], -row["prediction"], "full native score orientation")
        require_close(raw["native_d"], -row["target"], "full native target orientation")
        if raw["predicted_preference"] != preference(row["prediction"], TIE_TOLERANCE) or raw["measured_preference"] != preference(row["target"]):
            raise ValueError("Pair preference differs from signed score")
        credit = None if raw["ranking_credit"] == "" else raw["ranking_credit"]
        require_close(credit, correctness(row["prediction"], row["target"]), "pair credit")
        grouped[raw["run_id"]].append(row)
    if set(grouped) != set(registry):
        raise ValueError("Incomplete full test predictions")
    predictions = {key: validate_predictions(rows, truth) for key, rows in grouped.items()}
    old_predictions = read_csv(original / "test_predictions.csv")
    for row in old_predictions:
        key = f"{row['model']}/regression/whole_chain_mean/seed-{row['seed']}"
        require_close(predictions[key][row["pair_id"]], row["prediction"], "reused original prediction", tolerance=0.)
    if len(old_predictions) != 6 * len(truth):
        raise ValueError("Original prediction coverage differs")
    return manifest, truth, registry, selection, predictions


def analyze(directory=HERE):
    manifest, truth, registry, selection, predictions = load(directory)
    seeds = manifest["seeds"]
    models, parent_rows, family_rows, by_model = {}, [], [], {}
    for model in MODELS:
        condition, objective, head = model.split("/")
        metrics, by_model[model] = [], {}
        for seed in seeds:
            key = f"{model}/seed-{seed}"
            result, parents, families = score(truth, predictions[key], regression=True)
            for field in ("mae", "rmse"):
                require_close(result[field], registry[key]["test_metrics"][field], "independent test " + field)
            metrics.append(dict(seed=seed, **result))
            by_model[model][seed] = predictions[key]
            parent_rows.extend(dict(run_id=key, **row) for row in parents)
            family_rows.extend(dict(run_id=key, **row) for row in families)
        models[model] = dict(condition=condition, objective=objective, head=head,
            reused_original_fits=head == HEADS[0], per_seed=metrics, aggregate=aggregate_seed_metrics(metrics))
    contrasts = []
    for left, right, label in ((MODELS[1], MODELS[0], "locality"), (MODELS[2], MODELS[1], "attention"), (MODELS[0], MODELS[3], "swap_minus_mixed")):
        for metric in ("mae", "accuracy"):
            contrasts.append(dict(contrast=label + "_" + metric, left=left, right=right,
                **paired_bootstrap(truth, by_model[left], by_model[right], seeds, metric)))
    zero = score(truth, {pid: 0. for pid in truth}, regression=True)[0]
    return dict(status="completed_full_cohort_predictions_independently_verified", primary_fits=12,
        reused_fits=6, new_fits=6, seeds=seeds, test_count=len(truth), test_parents=zero["parents"],
        test_hssp_families=zero["hssp_families"], test_components=zero["corrected_components"],
        selected_architecture=selection["selected"], models=models, contrasts=contrasts, zero_ddg_baseline=zero,
        methods=dict(primary="Pair-weighted MAE in kcal/mol, mean and sample SD across all three seeds.",
            ranking="Diagnostic sign accuracy: pairs within parents, parents within HSSP families, then equal families. Prediction ties within1e-8 receive half credit; exactly zero experimental targets excluded.",
            spearman="Median within-parent Spearman, requiring at least20 contrasts and nonconstant vectors, computed separately by seed.",
            uncertainty="10000 paired bootstrap draws seed137 over intact corrected components; all seeds and nested HSSP families retained together.",
            cohort="Original corrected all-measured cohort; no uncertainty filtering, with all twelve models sharing exactly the original test pairs."),
        limitations=["Six original whole-chain fits and prediction values are reused unchanged; only the six local fits are new.",
            "This full-cohort regression extension is separate from the resolved-only ranking/regression experiment.",
            "Prior test outcomes were already inspected; new architecture comparisons are retrospective internal evaluation.",
            "Bootstrap intervals are pointwise 95% intervals with no multiple-comparison adjustment, conditional on these seeds and the held-out components.",
            "Local attention adds parameters; predictive differences do not establish a physical interaction mechanism."],
        publication_sha256=digest(directory / "publication_manifest.json")), parent_rows, family_rows


def tables(report, parents, families):
    metrics = []
    for model, values in report["models"].items():
        row = dict(model=model, reused_original_fits=values["reused_original_fits"], seeds=3, test_pairs=report["test_count"])
        for name in ("mae", "rmse", "parent_then_family_accuracy", "median_within_parent_spearman"):
            value = values["aggregate"].get(name, {})
            row[name + "_mean"], row[name + "_sd"] = value.get("mean"), value.get("sd")
        metrics.append(row)
    zero = dict(model="zero_ddg", reused_original_fits=False, seeds=0, test_pairs=report["test_count"])
    for name in ("mae", "rmse", "parent_then_family_accuracy", "median_within_parent_spearman"):
        zero[name + "_mean"], zero[name + "_sd"] = report["zero_ddg_baseline"].get(name), None
    metrics.append(zero)
    contrasts = [dict(contrast=row["contrast"], left=row["left"], right=row["right"], metric=row["metric"],
                      difference=row["difference"], lower_95=row["interval_95_percentile"][0], upper_95=row["interval_95_percentile"][1],
                      corrected_components=row["corrected_components"], draws=row["draws"]) for row in report["contrasts"]]
    return (("metrics_summary.csv", metrics, list(metrics[0])), ("contrasts.csv", contrasts, list(contrasts[0])),
            ("per_parent.csv", parents, ["run_id", "parent_id", "hssp_family", "component", "count", "mae", "rmse", "accuracy", "spearman", "spearman_exclusions"]),
            ("per_family.csv", families, ["run_id", "hssp_family", "component", "parents", "count", "parent_macro_mae", "accuracy"]))


def write_outputs(directory, report, parents, families):
    (directory / "results_summary.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    for name, rows, fields in tables(report, parents, families):
        with (directory / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
