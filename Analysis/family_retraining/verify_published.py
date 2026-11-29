"""Verify published result exports using stdlib, without Torch or local run data."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from summarize import HERE, MEASURES, component_bootstrap, digest, finite, read_json, score, validate_predictions


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def require_close(actual, expected, description):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"Mismatch: {description}")
    elif not math.isclose(finite(actual), finite(expected), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Mismatch: {description}")


def parse_truth(rows):
    truth, parent_components = {}, {}
    for row in rows:
        pid = row["pair_id"]
        if not pid or pid in truth or not row["parent_id"] or not row["component"]:
            raise ValueError("Invalid/duplicate published pair")
        a, b = row["reference_sequence"], row["variant_sequence"]
        if a == b or Counter(a) != Counter(b):
            raise ValueError("Published test pair does not preserve composition")
        if parent_components.setdefault(row["parent_id"], row["component"]) != row["component"]:
            raise ValueError("Published parent spans components")
        truth[pid] = dict(row, target=finite(row["target"]))
    return truth


def verify_histories(rows, checkpoints, models, seeds):
    grouped = defaultdict(list)
    expected = {(name, seed) for name in models for seed in seeds}
    metadata = {(row["model"], row["seed"]): row for row in checkpoints}
    if len(metadata) != len(checkpoints) or set(metadata) != expected:
        raise ValueError("Checkpoint registry differs from prespecified fits")
    for raw in rows:
        key = raw["model"], int(raw["seed"])
        if key not in expected or raw["selected_checkpoint"] not in ("True", "False"):
            raise ValueError("Unknown history fit or invalid checkpoint flag")
        row = dict(raw, epoch=int(raw["epoch"]), validation_mae=finite(raw["validation_mae"]))
        if finite(row["train_mse"]) < 0 or finite(row["seconds"]) < 0 or int(row["stale_epochs"]) < 0:
            raise ValueError("Invalid training history value")
        grouped[key].append(row)
    if set(grouped) != expected:
        raise ValueError("Missing published training history")
    for key, entries in grouped.items():
        entries.sort(key=lambda row: row["epoch"])
        complete = metadata[key]
        if [row["epoch"] for row in entries] != list(range(1, complete["epochs_run"] + 1)):
            raise ValueError("Missing or duplicate history epochs")
        best = min(entries, key=lambda row: row["validation_mae"])
        selected = [row["epoch"] for row in entries if row["selected_checkpoint"] == "True"]
        if selected != [best["epoch"]] or best["epoch"] != complete["best_epoch"]:
            raise ValueError("Published checkpoint is not the best validation epoch")
        require_close(best["validation_mae"], complete["best_validation_mae"], "selected validation MAE")
    return len(grouped)


def verify(directory=HERE):
    manifest, summary = read_json(directory / "publication_manifest.json"), read_json(directory / "summary.json")
    if manifest["schema_version"] != 1 or manifest["models"] != ["swap", "mixed"]:
        raise ValueError("Unsupported publication schema/models")
    models, seeds = manifest["models"], manifest["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or seeds != summary["seeds"]:
        raise ValueError("Prespecified seeds differ")
    files = {"test_pairs.csv", "test_predictions.csv", "training_history.csv", "summary.json", "split_audit.json"}
    if set(manifest["exports"]) != files:
        raise ValueError("Unexpected publication export set")
    for name, expected in manifest["exports"].items():
        if digest(directory / name) != expected:
            raise ValueError("Published export hash mismatch: " + name)
    truth = parse_truth(read_csv(directory / "test_pairs.csv"))
    if len(truth) != manifest["test_pair_count"] or len(truth) != summary["count"]:
        raise ValueError("Published test count differs")
    # Confirm that the test table uses the audited corrected parent/component split.
    audit = read_json(directory / "split_audit.json")
    mapping = {row["parent_id"]: row for row in audit["parent_mapping"]}
    for row in truth.values():
        parent = mapping[row["parent_id"]]
        if not parent["eligible"] or parent["new_split"] != "test" or parent["component"] != row["component"]:
            raise ValueError("Published test row differs from audited split")
    raw_predictions = read_csv(directory / "test_predictions.csv")
    if len(raw_predictions) != manifest["prediction_rows"] or len(raw_predictions) != len(truth) * len(models) * len(seeds):
        raise ValueError("Published prediction row count differs")
    grouped = defaultdict(list)
    for row in raw_predictions:
        key = row["model"], int(row["seed"])
        if key[0] not in models or key[1] not in seeds:
            raise ValueError("Unknown model/seed prediction")
        if row["pair_id"] not in truth or row["component"] != truth[row["pair_id"]]["component"]:
            raise ValueError("Prediction component differs from pair table")
        grouped[key].append(dict(row, is_swap=True))
    predictions, recomputed = {name: {} for name in models}, {name: [] for name in models}
    for name in models:
        expected_rows = {row["seed"]: row for row in summary["per_seed"][name]}
        if set(expected_rows) != set(seeds):
            raise ValueError("Published per-seed summary differs")
        for seed in seeds:
            values = validate_predictions(grouped[name, seed], truth)
            predictions[name][seed] = values
            overall, _, _ = score(truth, values)
            recomputed[name].append(overall)
            for field in (*MEASURES, "count", "parents", "families", "nonzero_target_count"):
                require_close(overall[field], expected_rows[seed][field], f"{name}/{seed}/{field}")
        for field in MEASURES:
            require_close(statistics.mean(row[field] for row in recomputed[name]),
                          summary["aggregate"][name][field]["mean"], f"{name}/{field}/mean")
            require_close(statistics.stdev(row[field] for row in recomputed[name]),
                          summary["aggregate"][name][field]["sd"], f"{name}/{field}/sd")
    zero, _, _ = score(truth, {pid: 0. for pid in truth})
    for field, value in zero.items():
        require_close(value, summary["zero_baseline"][field], "zero baseline " + field)
    if zero["parents"] != summary["parents"] or zero["families"] != summary["corrected_components"]:
        raise ValueError("Published parent/component coverage differs")
    expected_bootstrap = summary["paired_comparison"]
    bootstrap = component_bootstrap(truth, predictions, seeds, expected_bootstrap["draws"], expected_bootstrap["bootstrap_seed"])
    require_close(bootstrap["difference"], expected_bootstrap["difference"], "paired MAE difference")
    for value, expected in zip(bootstrap["interval_95_percentile"], expected_bootstrap["interval_95_percentile"]):
        require_close(value, expected, "paired bootstrap interval")
    histories = read_csv(directory / "training_history.csv")
    if len(histories) != manifest["history_rows"]:
        raise ValueError("Published history row count differs")
    fits = verify_histories(histories, manifest["checkpoints"], models, seeds)
    return dict(status="published_results_verified", test_pairs=len(truth), prediction_rows=len(raw_predictions),
                models=models, seeds=seeds, fits=fits, history_rows=len(histories),
                parents=zero["parents"], corrected_components=zero["families"],
                mae_mean={name: summary["aggregate"][name]["mae"]["mean"] for name in models},
                paired_mae_difference=bootstrap["difference"], bootstrap_interval=bootstrap["interval_95_percentile"],
                requirements="Python standard library and published files only; no Torch, checkpoints, Results, or full datasets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory.resolve()), indent=2))


if __name__ == "__main__":
    main()
