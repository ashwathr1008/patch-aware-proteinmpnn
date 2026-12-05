"""Export all twelve completed full-cohort regression fits without inference."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from full_evaluate import HERE, INPUTS, MODELS, ROOT, analyze, digest, read_csv, read_json, write_outputs
from local_metrics import TIE_TOLERANCE, correctness, finite, preference, require_close


def relative(path):
    return os.path.relpath(Path(path).resolve(), ROOT).replace("\\", "/")


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def completion_gate(run):
    if not (run / "selection.json").is_file() or not (run / "test_results.json").is_file():
        raise ValueError("All twelve fits, selection and test evaluation must complete before publication")
    selection = read_json(run / "selection.json")
    signature = selection["signature"]
    if signature["q_orientation"] != "variant_minus_reference_stability" or signature["plan"]["seeds"] != [137, 271, 409]:
        raise ValueError("Unexpected full-cohort signature")
    expected = {f"{model}/seed-{s}" for model in MODELS for s in signature["plan"]["seeds"]}
    if set(selection["runs"]) != expected or selection["test_opened"] is not False:
        raise ValueError("All twelve fits must precede frozen validation selection")
    completes, sources = {}, []
    for key in sorted(expected):
        path = run / key
        record = read_json(path / "complete.json")
        config = read_json(path / "config.json")
        condition, objective, head, seed = key.split("/")
        if record != selection["runs"][key] or record["signature"] != signature:
            raise ValueError("Completed fit differs from frozen selection")
        if (record["condition"], record["objective"], record["head"], record["seed"], record["reused"]) != (
                condition, objective, head, int(seed[5:]), head == "whole_chain_mean"):
            raise ValueError("Full-cohort fit identity differs")
        if digest(path / "head.pt") != record["head_sha256"] or digest(path / "validation_metrics.json") != record["validation_sha256"]:
            raise ValueError("Completed checkpoint/validation changed")
        if config["input_width"] != 149 or config["test_used_for_selection"] or config["backbone_digest_before"] != config["backbone_digest_after"] or not config["head_nonzero_gradient_verified"]:
            raise ValueError("Shared feature/frozen-backbone/selection invariants failed")
        if config["units"] != "kcal/mol" or config["loss"] != "MSE":
            raise ValueError("Expected calibrated MSE fits")
        if record["reused"]:
            checks = record["reuse_checks"]
            if checks["dataset_and_source_and_checkpoint_and_orders_verified"] is not True or checks["test_predictions_read"] is not False:
                raise ValueError("Original-source reuse gates failed")
            if checks["source_head_sha256"] != record["head_sha256"]:
                raise ValueError("Reused checkpoint bytes changed")
            if finite(checks["validation_prediction_max_absolute_error"]) > checks["validation_atol"] or checks["validation_atol"] > 1e-6:
                raise ValueError("Original validation prediction parity failed")
            finite(checks["training_prediction_max_absolute_error"])
            if checks["training_parity_atol"] != 1e-6 or checks["training_parity_rtol"] != 1e-6:
                raise ValueError("Unexpected training parity tolerance")
            for name, field in (("head.pt", "source_head_sha256"), ("config.json", "source_config_sha256"), ("history.json", "source_history_sha256")):
                if digest(path / name) != checks[field]:
                    raise ValueError("Original artifact was altered during reuse")
        completes[key] = record
        for name in ("complete.json", "head.pt", "config.json", "history.json", "validation_metrics.json"):
            sources.append(dict(path=relative(path / name), role="completed_fit", sha256=digest(path / name)))
    completion = read_json(run / "test_results.json")
    if completion["signature"] != signature or completion["selection_sha256"] != digest(run / "selection.json") or completion["selected"] != selection["selected"] or set(completion["results"]) != expected:
        raise ValueError("Full-cohort test completion differs from frozen selection")
    for name in ("selection.json", "test_results.json"):
        sources.append(dict(path=relative(run / name), role="experiment_gate", sha256=digest(run / name)))
    return signature, selection, completion, completes, sources


def collect(run):
    signature, selection, completion, completes, sources = completion_gate(run)
    original = HERE.parent / "family_retraining"
    # The original bundle is verified only after all extension completion gates.
    check = subprocess.run([sys.executable, "-B", str(original / "verify_published.py")], capture_output=True, text=True, check=True)
    old_verification = json.loads(check.stdout)
    original_manifest = read_json(original / "publication_manifest.json")
    if signature["datasets"] != original_manifest["dataset_manifest_sha256"]:
        raise ValueError("Full extension datasets differ from original corrected datasets")
    raw_datasets = {}
    for condition, value in signature["plan"]["datasets"].items():
        path = ROOT / value
        if digest(path) != signature["datasets"][condition]:
            raise ValueError("Full source dataset changed")
        raw_datasets[condition] = read_json(path)
        sources.append(dict(path=relative(path), role="original_full_dataset", sha256=digest(path)))
    originals = {row["pair_id"]: row for row in read_csv(original / "test_pairs.csv")}
    truth_by_condition = {}
    for condition, raw in raw_datasets.items():
        if raw["units"] != "kcal/mol" or raw["sign_convention"] != "positive_destabilizing":
            raise ValueError("Unexpected source units/sign")
        parents = {row["parent_id"]: row for row in raw["parents"]}
        truth = {}
        counts = {split: 0 for split in ("train", "validation", "test")}
        for pair in raw["pairs"]:
            parent = parents[pair["parent_id"]]
            counts[parent["split"]] += 1
            if parent["split"] != "test":
                continue
            pid = pair["pair_id"]
            if pid in truth or pid not in originals:
                raise ValueError("Duplicate/unknown full test pair")
            old = originals[pid]
            if any(pair[field] != old[field] for field in ("parent_id", "reference_sequence", "variant_sequence")):
                raise ValueError("Original full test sequence/parent differs")
            require_close(pair["ddg"], old["target"], "original full test target", tolerance=0.)
            if parent["homology_group"] != old["component"]:
                raise ValueError("Original corrected component differs")
            truth[pid] = dict(pair_id=pid, parent_id=pair["parent_id"], hssp_family=parent["hssp_family"],
                component=parent["homology_group"], reference_sequence=pair["reference_sequence"],
                variant_sequence=pair["variant_sequence"], target=pair["ddg"])
        if counts != dict(train=40492, validation=1500, test=1500) or set(truth) != set(originals):
            raise ValueError("Full-cohort coverage changed")
        truth_by_condition[condition] = truth
    if truth_by_condition["swap"] != truth_by_condition["mixed"]:
        raise ValueError("Data conditions have different test truth")
    truth = truth_by_condition["swap"]
    predictions, history, registry = [], [], []
    for key, complete in sorted(completes.items()):
        path = run / key
        record = read_json(path / "test_metrics.json")
        if record["signature"] != signature or record["selection_sha256"] != digest(run / "selection.json") or record["head_sha256"] != complete["head_sha256"] or record["metrics"] != completion["results"][key]:
            raise ValueError("Test predictions differ from completed selection")
        if record["reused_predictions"] != complete["reused"]:
            raise ValueError("Unexpected prediction reuse status")
        if complete["reused"]:
            source = Path(complete["source_run"])
            if digest(source / "test_metrics.json") != record["source_test_sha256"]:
                raise ValueError("Original test source changed")
            sources.append(dict(path=relative(source / "test_metrics.json"), role="unchanged_original_test", sha256=record["source_test_sha256"]))
        entry = {field: complete[field] for field in ("condition", "objective", "head", "seed", "reused", "best_epoch", "epochs_run", "validation", "head_sha256", "validation_sha256")}
        entry.update(run_id=key, test_metrics=record["metrics"], head_path=relative(path / "head.pt"))
        if complete["reused"]:
            entry["reuse_checks"] = dict(complete["reuse_checks"], source_run=relative(complete["source_run"]))
            entry["source_test_sha256"] = record["source_test_sha256"]
        registry.append(entry)
        for row in read_json(path / "history.json"):
            history.append(dict(run_id=key, epoch=row["epoch"], train_mse=row["train_mse"], validation_mae=row["validation_mae"],
                stale_epochs=row["stale_epochs"], seconds=row["seconds"], selected_checkpoint=row["epoch"] == complete["best_epoch"]))
        seen = set()
        for row in record["predictions"]:
            pid = row["pair_id"]
            if pid in seen or pid not in truth:
                raise ValueError("Duplicate/unknown source test prediction")
            seen.add(pid)
            expected = truth[pid]
            for field, target in (("parent_id", "parent_id"), ("family", "hssp_family"), ("component", "component")):
                if row[field] != expected[target]:
                    raise ValueError("Source test grouping differs")
            require_close(row["target"], expected["target"], "source test target", tolerance=0.)
            require_close(row["q"], -row["prediction"], "source full score sign")
            require_close(row["d"], -row["target"], "source full target sign")
            predictions.append(dict(run_id=key, pair_id=pid, parent_id=row["parent_id"], hssp_family=expected["hssp_family"],
                component=row["component"], target=row["target"], prediction=row["prediction"], native_q=row["q"], native_d=row["d"],
                predicted_preference=preference(row["prediction"], TIE_TOLERANCE), measured_preference=preference(row["target"]),
                ranking_credit=correctness(row["prediction"], row["target"])))
        if seen != set(truth):
            raise ValueError("Incomplete source prediction coverage")
        sources.append(dict(path=relative(path / "test_metrics.json"), role="full_test_predictions", sha256=digest(path / "test_metrics.json")))
    selected = dict(selected=selection["selected"], mean_validation=selection["mean_validation"],
                    test_opened_when_frozen=selection["test_opened"], source_sha256=digest(run / "selection.json"), policy=selection["selection"])
    manifest = dict(schema_version=1, primary_fits=12, reused_fits=6, new_fits=6, seeds=signature["plan"]["seeds"],
        source_run=relative(run), source_artifacts=sources, dataset_sha256=signature["datasets"],
        source_code_sha256=signature["code"], source_protocol_sha256=signature["protocol_sha256"],
        original_bundle_sha256={name: digest(original / name) for name in ("publication_manifest.json", "test_pairs.csv", "test_predictions.csv", "summary.json")},
        original_verification=old_verification, cohort="original_all_measured_corrected_splits_no_uncertainty_filter")
    return sorted(truth.values(), key=lambda row: row["pair_id"]), predictions, history, registry, selected, manifest


def publish(run):
    pairs, predictions, history, registry, selection, manifest = collect(run)
    write_csv(HERE / "test_pairs.csv", pairs)
    write_csv(HERE / "test_predictions.csv", predictions)
    write_csv(HERE / "training_history.csv", history)
    write_json(HERE / "checkpoint_registry.json", dict(runs=registry))
    write_json(HERE / "validation_selection.json", selection)
    manifest["exports"] = {name: digest(HERE / name) for name in INPUTS}
    manifest["analysis_code_sha256"] = {name: digest(HERE / name) for name in ("full_evaluate.py", "publish_full_results.py", "verify_full_published.py")}
    manifest["shared_metric_source_sha256"] = digest(HERE.parent / "local_heads/local_metrics.py")
    write_json(HERE / "publication_manifest.json", manifest)
    report, parents, families = analyze()
    write_outputs(HERE, report, parents, families)
    return dict(status=report["status"], fits=12, reused=6, new=6, test_pairs=report["test_count"], selected=report["selected_architecture"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Results/full-local-heads-20261128")
    print(json.dumps(publish(parser.parse_args().run.resolve()), indent=2))
