"""Publish a compact history/update audit; no training or model inference."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT.parent / "Project-family-retrain-20261128"
sys.path.insert(0, str(ROOT / "Code"))
from scorer.train_family_heads import EarlyStopping
sys.path.insert(0, str(ROOT / "Analysis"))
from legacy_records import legacy_record


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source(path, base=ROOT, tree="current_repository", recorded_path=None):
    return dict(tree=tree, path=(recorded_path or path).relative_to(base).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def point(row):
    return {k: row[k] for k in ("epoch", "train_mse", "validation_mae")}


def cohort(path):
    raw = read(path)
    parents = {p["parent_id"]: p for p in raw["parents"]}
    result = {}
    for split in ("train", "validation"):
        rows = [p for p in raw["pairs"] if parents[p["parent_id"]]["split"] == split]
        result[split] = dict(pairs=len(rows), parents=len({p["parent_id"] for p in rows}),
            composition_preserving_pairs=sum(Counter(p["reference_sequence"]) == Counter(p["variant_sequence"]) for p in rows),
            zero_prediction_mae_kcal_mol=statistics.mean(abs(p["ddg"]) for p in rows))
    return result


def stopping_replay(history):
    """Replay the actual corrected rule without changing the legacy trajectory."""
    stopper = EarlyStopping(patience=8, min_delta=.001)
    reset_epoch, stop_epoch = None, None
    checkpoint_only_improvements = []
    for row in history:
        previous_reference = stopper.reference
        improved, stopped = stopper.update(row["validation_mae"], row["epoch"])
        if stopper.reference != previous_reference:
            reset_epoch = row["epoch"]
        elif improved:
            checkpoint_only_improvements.append(dict(epoch=row["epoch"], validation_mae=row["validation_mae"],
                improvement_from_patience_reference=previous_reference - row["validation_mae"], stale_epochs=stopper.stale))
        if stopped:
            stop_epoch = row["epoch"]
            break
    full_best = min(history, key=lambda item: item["validation_mae"])
    return dict(counterfactual_replay=True, actual_legacy_early_stopping=False,
        observed_training_end_epoch=history[-1]["epoch"], observed_early_stop_epoch=None,
        stopped_within_available_history=stop_epoch is not None, simulated_stop_epoch=stop_epoch,
        simulated_last_processed_epoch=row["epoch"], selected_epoch=stopper.best_epoch,
        selected_validation_mae=stopper.best, patience_reference_mae_at_end=stopper.reference,
        last_patience_reset_epoch=reset_epoch, stale_epochs_at_end=stopper.stale,
        full_observed_history_best_retained=stopper.best_epoch == full_best["epoch"] and stopper.best == full_best["validation_mae"],
        checkpoint_improvements_without_patience_reset=checkpoint_only_improvements)


def main():
    weights_path = ROOT / "Analysis/training_diagnostics/corrected_epoch_one_weights.json"
    weights = read(weights_path)
    report = dict(schema_version=1, audit_date="2026-11-28",
        scope="Read-only comparison of legacy 30-epoch runs and six corrected all-measured whole-chain MSE runs.",
        training_launched=False, test_predictions_evaluated=False,
        source_trees=dict(current_repository=".", corrected_original="../Project-family-retrain-20261128"),
        source_revisions=dict(legacy_scorer="4752f89275e9cb78a60ec64efd2f1648007a901f",
            corrected_all_measured_publication="efcdc2cb89ed519b5967f2a42923609e44c57608"),
        common_optimizer=dict(name="AdamW", loss="pair MSE", learning_rate=.001, weight_decay=.01,
            pair_batch_size=64, head_widths=[149, 64, 64, 1], validation_orders_averaged=8, backbone_trainable=False),
        legacy=[], corrected=[], corrected_cohorts={})
    for condition, name in (("mixed", "mixed-v2"), ("swap", "swaps-v3")):
        folder = ROOT / "Results" / f"stability-head-{name}-10k"
        config, history = (read(legacy_record(ROOT, folder / name)) for name in ("config.json", "history.json"))
        counts = cohort(legacy_record(ROOT, folder / "dataset.json"))
        updates = math.ceil(counts["train"]["pairs"] / config["batch_size"])
        best = min(history, key=lambda p: p["validation_mae"])
        report["legacy"].append(dict(condition=condition, seed=config["seed"], cohort=counts,
            updates_per_epoch=updates, selected_epoch=best["epoch"], selected_checkpoint_updates=updates * best["epoch"],
            epochs_completed=len(history), total_updates_derived_from_training_loop=updates * len(history),
            early_stopping=False, epoch_numbering="One-based; recorded after optimization.",
            first=point(history[0]), best=point(best), last=point(history[-1]),
            nonzero_head_gradient_verified=config["head_nonzero_gradient_verified"],
            backbone_digest_before=config["backbone_digest_before"], backbone_digest_after=config["backbone_digest_after"],
            inputs=[source(legacy_record(ROOT, folder / name), recorded_path=folder / name) for name in ("config.json", "history.json", "splits.json", "dataset.json")],
            legacy_optimizer_state_available=False, corrected_rule_replay=stopping_replay(history)))
    for condition, sub in (("swap", "swap_only"), ("mixed", "mixed")):
        path = ORIGINAL / "Data/processed/family_retrain_20261128" / sub / "stability_pairs.json"
        report["corrected_cohorts"][condition] = dict(counts=cohort(path), source=source(path, ORIGINAL, "corrected_original"))
    for audited in weights["results"]:
        row = dict(audited)
        folder = ORIGINAL / "Results/family-retrain-20261128" / row["model"] / f"seed-{row['seed']}"
        history = read(folder / "history.json")
        assert row["selected_parameters_changed"] == 13824 and row["optimizer_updates_verified"] == 5697
        assert row["best_epoch"] == 1 and row["epochs_run"] == 9
        row.update(source_run=dict(tree="corrected_original", path=folder.relative_to(ORIGINAL).as_posix()),
                   parameters_total=13824, first=point(history[0]), last=point(history[-1]))
        if row["model"] == "mixed" and row["seed"] == 271:
            row["late_validation_curve"] = [point(p) for p in history[-3:]]
        report["corrected"].append(row)
    report["early_stopping"] = dict(maximum_epochs=100, patience=8, min_delta_kcal_mol=.001,
        checkpoint_selection="Retain every strictly smaller validation MAE.",
        patience_reset="Reset only when validation MAE improves over the patience reference by more than min_delta.",
        observed="All six selected epoch 1 and stopped after epoch 9; no recorded later epoch beat epoch 1.")
    report["interpretation"] = dict(
        learning_evidence="Each selected checkpoint follows 633 updates, differs in all 13,824 head parameters from seeded initialization, and passed the nonzero-gradient check. Training MSE subsequently decreases.",
        validation_pattern="Consistent with worsening validation generalization as training fits improve; the observed curves alone do not establish a unique cause.",
        update_comparison="633/110 = 5.7545 times more updates per corrected epoch. Nine corrected epochs contain 5,697 updates versus 3,300 over 30 legacy epochs. Different cohorts are not equivalent merely because update counts match.",
        validation_endpoint_change="Legacy mixed validation had 198 composition-preserving pairs out of 1,500; corrected mixed uses all 1,500 shared swap pairs. The MAEs are different evaluation endpoints.",
        initialization_difference="Legacy train.py seeds Torch before constructing/loading ProteinMPNN, which consumes initialization RNG before head construction. Corrected fit_one reseeds immediately before constructing the head. Identical seed numbers therefore do not imply identical legacy head initialization.",
        other_differences="Training size, parent cohort, folds, CPU/GPU execution and feature extraction batch size changed. Backbone weights and the 149-channel architecture agree.",
        later_recovery="Early stopping behaved as declared. Recovery beyond epoch 9 remains untested; epoch 1 is best among recorded checkpoints, not proven globally optimal.",
        legacy_replay="Counterfactual replay of the exact corrected EarlyStopping(8,.001) rule preserves the legacy swap best at epoch 11 and stops at 16; it preserves the mixed best at 24 without stopping within 30. Actual legacy runs completed 30 epochs without early stopping. This shows the rule is not a nine-epoch cap, but does not rule out later recovery on the corrected runs.",
        late_mixed_seed271="Validation MAE improves at epochs 7-9 (.591942, .585994, .573961) but stays above epoch 1 (.564282).",
        epoch_zero="Original logs did not record initialized-head validation. The separate read-only diagnostic is now complete in corrected_epoch_zero_validation.json and reconstructs initialized-head validation. The zero-predictor baseline remains distinct from epoch zero.",
        test_status="This audit scores no test predictions. Existing test results were previously inspected, so expanded comparisons remain exploratory internal evaluation.")
    report["evidence_sources"] = [source(ROOT / path) for path in (
        "Code/scorer/train.py", "Code/scorer/train_family_heads.py", "Code/scorer/predictor.py",
        "Code/scorer/data.py", "Code/scorer/run_v3_10k.json", "Code/scorer/run_mixed_10k.json",
        "Code/scorer/run_family_heads.json", "Analysis/family_retraining/training_history.csv",
        "Analysis/family_retraining/protocol.json", "Analysis/training_diagnostics/audit_epoch_one.py",
        "Analysis/training_diagnostics/corrected_epoch_one_weights.json",
        "Analysis/training_diagnostics/corrected_epoch_zero_validation.json",
        "Analysis/training_diagnostics/build_audit_summary.py")]
    report["separate_validation_diagnostic"] = "Analysis/training_diagnostics/corrected_epoch_zero_validation.json"
    report["separate_validation_diagnostic_status"] = "complete"
    output = ROOT / "Analysis/training_diagnostics/audit_summary.json"
    output.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps(dict(path=output.relative_to(ROOT).as_posix(), bytes=output.stat().st_size)))


if __name__ == "__main__":
    main()
