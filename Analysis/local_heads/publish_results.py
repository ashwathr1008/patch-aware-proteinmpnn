"""Verify completed local runs and export compact standalone evidence.

Requires all24 primary fits, the validation control, frozen architecture selection,
all test outputs, and frozen ProteinMPNN results. Does not launch inference.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

from evaluate_results import (HEADS, HERE, OBJECTIVES, ROOT, analyze, best_history_epoch,
                              digest, expected_models, read_json, write_outputs)
from local_metrics import TIE_TOLERANCE, correctness, finite, preference, require_close, validate_truth


def relative(path):
    return os.path.relpath(path.resolve(), ROOT).replace("\\", "/")


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def completion_gate(run):
    # Do not open test outcomes until every validation-selected checkpoint and
    # the separately frozen architecture selection pass the integrity gates.
    if not (run / "selection.json").is_file() or not (run / "test_results.json").is_file():
        raise ValueError("All fits, frozen selection and test evaluation must complete before publication")
    selection = read_json(run / "selection.json")
    signature, registry, sources = selection["signature"], {}, []
    if signature.get("q_orientation") != "variant_minus_reference_stability":
        raise ValueError("Native output orientation is not declared")
    seeds = signature["plan"]["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected three fixed seeds")
    expected = {f"{model}/seed-{seed}" for model in expected_models() for seed in seeds}
    if set(selection["runs"]) != expected:
        raise ValueError("Architecture selection does not include all24 primary fits")
    expected.add("control/ranking/whole_chain_mean/seed-137")

    def record_source(path, role):
        sources.append(dict(path=relative(path), role=role, sha256=digest(path)))

    for key in sorted(expected):
        directory = run / key
        complete = read_json(directory / "complete.json")
        config = read_json(directory / "config.json")
        control = key.startswith("control/")
        condition, objective, head, seed_text = key.split("/")
        seed = int(seed_text.removeprefix("seed-"))
        if complete["signature"] != signature or complete["head_sha256"] != digest(directory / "head.pt"):
            raise ValueError("Completed checkpoint/signature mismatch")
        if complete["validation_sha256"] != digest(directory / "validation_metrics.json"):
            raise ValueError("Validation predictions changed")
        if (complete["objective"], complete["head"], complete["seed"], complete["control"]) != (objective, head, seed, control):
            raise ValueError("Completed fit identity differs")
        if not control and complete["condition"] != condition:
            raise ValueError("Training-data condition differs")
        if config["test_used_for_selection"] or config["backbone_digest_before"] != config["backbone_digest_after"] or not config["head_nonzero_gradient_verified"]:
            raise ValueError("Training invariants failed")
        if config["input_width"] != 149 or config["feature_standardization"] != "none":
            raise ValueError("Features differ from the declared shared representation")
        if config["parameters"] != (26432 if head == "local_attention" else 13824):
            raise ValueError("Head architecture parameter count differs")
        declared = selection["control"] if control else selection["runs"][key]
        if declared != complete:
            raise ValueError("Selected completion record differs")
        if control and (directory / "test_metrics.json").exists():
            raise ValueError("Validation-only control has unexpected test predictions")
        registry[key] = dict(run_id=key, condition=condition, objective=objective, head=head, seed=seed,
            control=control, best_epoch=complete["best_epoch"], epochs_run=complete["epochs_run"],
            validation=complete["validation"], head_sha256=complete["head_sha256"],
            validation_sha256=complete["validation_sha256"], parameters=config["parameters"],
            units=config["units"], head_path=relative(directory / "head.pt"))
        for name in ("complete.json", "config.json", "head.pt", "history.json", "validation_metrics.json"):
            record_source(directory / name, "fit_evidence")
    test = read_json(run / "test_results.json")
    if test["signature"] != signature or test["selection_sha256"] != digest(run / "selection.json") or test["selected"] != selection["selected"]:
        raise ValueError("Test completion does not match frozen selection")
    if set(test["results"]) != set(selection["runs"]) | {"frozen"}:
        raise ValueError("Test completion is missing prespecified results")
    record_source(run / "selection.json", "frozen_validation_selection")
    record_source(run / "test_results.json", "all_test_completion")
    return signature, selection, test, registry, sources


def truths_from_manifest(raw):
    if raw["units"] != "kcal/mol" or raw["sign_convention"] != "positive_destabilizing":
        raise ValueError("Unexpected cohort target units/sign")
    parents = {row["parent_id"]: row for row in raw["parents"]}
    grouped, rows = defaultdict(list), []
    for pair in raw["pairs"]:
        parent = parents[pair["parent_id"]]
        if parent["split"] not in ("validation", "test"):
            continue
        if pair.get("resolved") is not True or pair.get("pair_kind") != "measured_swap":
            raise ValueError("Common held-out cohort is not strict resolved measured swaps")
        a, b, native = pair["reference_sequence"], pair["variant_sequence"], parent["reference_sequence"]
        sites = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if sites != pair["swapped_indices"]:
            raise ValueError("Saved mutated positions differ from sequences")
        target, uncertainty = finite(pair["ddg"]), finite(pair["uncertainty"])
        if target == 0 or uncertainty <= 0 or abs(target) <= 2 * uncertainty:
            raise ValueError("Cohort resolution rule failed")
        row = dict(split=parent["split"], pair_id=pair["pair_id"], parent_id=pair["parent_id"],
            hssp_family=parent["hssp_family"], component=parent["homology_group"], target=target,
            uncertainty=uncertainty, resolved=True, reference_sequence=a, variant_sequence=b,
            swapped_indices=" ".join(map(str, sites)), region_indices=" ".join(map(str, pair["region_indices"])),
            restores_wild_type=any(a[i] == native[i] or b[i] == native[i] for i in sites),
            genuine_double_mutants=all(sum(x != y for x, y in zip(sequence, native)) == 2 for sequence in (a, b)))
        grouped[parent["split"]].append(row)
        rows.append(row)
    return {split: validate_truth(grouped[split]) for split in ("validation", "test")}, sorted(rows, key=lambda row: (row["split"], row["pair_id"]))


def collect(run):
    signature, selection, completion, registry, sources = completion_gate(run)
    plan = signature["plan"]
    truths, raw_datasets = {}, {}
    for condition, field in (("swap", "data"), ("mixed", "mixed_data")):
        path = (ROOT / plan[field]).resolve()
        if digest(path) != signature["datasets"][condition]:
            raise ValueError("Source dataset hash differs")
        raw = read_json(path)
        truths[condition], rows = truths_from_manifest(raw)
        raw_datasets[condition] = raw
        sources.append(dict(path=relative(path), role="cohort_manifest", sha256=digest(path)))
    if truths["swap"] != truths["mixed"]:
        raise ValueError("Objectives/data conditions do not share identical held-out examples")
    truth = truths["swap"]
    _, pair_rows = truths_from_manifest(raw_datasets["swap"])
    prediction_rows, history_rows = [], []
    selection_sha = digest(run / "selection.json")

    def export_predictions(record, split, key):
        if record["signature"] != signature:
            raise ValueError("Prediction source signature differs")
        if split == "test" and record["selection_sha256"] != selection_sha:
            raise ValueError("Prediction source predates/differs from frozen selection")
        seen = set()
        for row in sorted(record["predictions"], key=lambda row: row["pair_id"]):
            pid = row["pair_id"]
            if pid in seen or pid not in truth[split]:
                raise ValueError("Unknown/duplicate source prediction ID")
            seen.add(pid)
            expected = truth[split][pid]
            for source_field, expected_field in (("parent_id", "parent_id"), ("family", "hssp_family"), ("component", "component")):
                if row[source_field] != expected[expected_field]:
                    raise ValueError("Source prediction identity/group mismatch")
            require_close(row["target"], expected["target"], "source target")
            require_close(row["d"], -expected["target"], "source native target sign")
            for field in ("swapped_indices", "region_indices"):
                if " ".join(map(str, row[field])) != expected[field]:
                    raise ValueError("Source predicted local region differs")
            if row["restores_wild_type"] != expected["restores_wild_type"]:
                raise ValueError("Source WT-restoring subgroup differs")
            native = finite(row["q"])
            regression = key != "frozen" and registry[key]["objective"] == "regression"
            if regression:
                require_close(row["prediction"], -native, "source regression orientation")
            prediction_rows.append(dict(split=split, run_id=key, pair_id=pid, parent_id=row["parent_id"],
                hssp_family=expected["hssp_family"], component=row["component"], target=row["target"],
                native_d=row["d"], native_q=native, canonical_score=-native,
                regression_prediction=row["prediction"] if regression else "",
                predicted_preference=preference(-native, TIE_TOLERANCE), measured_preference=preference(row["target"]),
                ranking_credit=correctness(-native, row["target"])))
        if seen != set(truth[split]):
            raise ValueError("Incomplete source prediction coverage")

    for key, entry in sorted(registry.items()):
        directory = run / key
        validation = read_json(directory / "validation_metrics.json")
        # Validation files predate the experiment-level frozen selection and
        # contain only metrics/predictions; signature integrity is provided by
        # their hash in the checked completion record.
        export_predictions(dict(validation, signature=signature), "validation", key)
        if validation["metrics"] != entry["validation"]:
            raise ValueError("Completion validation metrics differ")
        if not entry["control"]:
            record = read_json(directory / "test_metrics.json")
            if record["head_sha256"] != entry["head_sha256"] or record["metrics"] != completion["results"][key]:
                raise ValueError("Test source checkpoint/metrics differ")
            export_predictions(record, "test", key)
            entry["test_metrics"] = record["metrics"]
            sources.append(dict(path=relative(directory / "test_metrics.json"), role="test_predictions", sha256=digest(directory / "test_metrics.json")))
        for row in read_json(directory / "history.json"):
            val = row["validation"]
            history_rows.append(dict(run_id=key, epoch=row["epoch"], train_loss=row["train_loss"],
                validation_accuracy=val["family_macro_accuracy"], validation_ranking_loss=val["ranking_loss"],
                validation_mae=val.get("mae", ""), validation_rmse=val.get("rmse", ""),
                stale_epochs=row["stale_epochs"], sampling_sha256=row["sampling_sha256"], seconds=row["seconds"],
                selected_checkpoint=row["epoch"] == entry["best_epoch"]))
    frozen_path = run / "frozen/test_metrics.json"
    frozen = read_json(frozen_path)
    if frozen["score"] != "mean_log_likelihood_variant_minus_reference" or frozen["metrics"] != completion["results"]["frozen"]:
        raise ValueError("Frozen reference orientation/metrics differs")
    if frozen["projection_check"]["verified_against"] != "upstream ProteinMPNN.forward log probabilities":
        raise ValueError("Frozen reference lacks upstream projection verification")
    export_predictions(frozen, "test", "frozen")
    sources.append(dict(path=relative(frozen_path), role="frozen_reference", sha256=digest(frozen_path)))
    selection_view = dict(selected=selection["selected"], mean_validation=selection["mean_validation"],
        source_sha256=selection_sha, policy=selection["selection"], test_opened_when_frozen=selection["test_opened"])
    cohort_counts = {}
    for condition, raw in raw_datasets.items():
        parents = {row["parent_id"]: row for row in raw["parents"]}
        cohort_counts[condition] = dict(Counter(parents[row["parent_id"]]["split"] for row in raw["pairs"]))
    publication = dict(schema_version=1, status="completed_evidence_verified_and_exported", primary_fits=24,
        seeds=plan["seeds"], source_run=relative(run), source_artifacts=sources, cohort_counts=cohort_counts,
        source_dataset_sha256=signature["datasets"], source_code_sha256=signature["code"],
        frozen_source_metrics=frozen["metrics"],
        frozen_projection_check=frozen["projection_check"], source_checkpoint_sha256=signature["checkpoint_sha256"],
        source_protocol_sha256=signature.get("protocol_sha256"),
        native_orientation="A=variant,B=reference; native d=-positive_destabilizing_target; canonical score=-native q",
        requirements="Python standard library only for published verification; checkpoints/full datasets/cache remain local.")
    return pair_rows, prediction_rows, history_rows, registry, selection_view, publication


def publish(run):
    pairs, predictions, histories, registry, selection, manifest = collect(run)
    write_csv(HERE / "heldout_pairs.csv", pairs, list(pairs[0]))
    write_csv(HERE / "heldout_predictions.csv", predictions, list(predictions[0]))
    write_csv(HERE / "training_history.csv", histories, list(histories[0]))
    write_json(HERE / "checkpoint_registry.json", dict(runs=list(registry.values())))
    write_json(HERE / "validation_selection.json", selection)
    names = ("heldout_pairs.csv", "heldout_predictions.csv", "training_history.csv", "checkpoint_registry.json", "validation_selection.json")
    manifest["exports"] = {name: digest(HERE / name) for name in names}
    manifest["analysis_code_sha256"] = {name: digest(HERE / name) for name in ("local_metrics.py", "evaluate_results.py", "publish_results.py", "verify_published.py")}
    write_json(HERE / "publication_manifest.json", manifest)
    report, parents, families = analyze()
    write_outputs(HERE, report, parents, families)
    return dict(status=report["status"], primary_fits=24, test_pairs=report["test_count"],
        test_parents=report["test_parents"], test_families=report["test_hssp_families"],
        selected_architectures=report["selected_architectures"], predictions=len(predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Results/local-heads-20261128")
    args = parser.parse_args()
    print(json.dumps(publish(args.run.resolve()), indent=2))


if __name__ == "__main__":
    main()
