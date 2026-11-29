"""Export compact, independently checkable evidence from completed local runs."""
import argparse
import csv
import json
import math
from pathlib import Path

from summarize import HERE, ROOT, digest, read_json, summarize, test_manifest


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(run):
    # This validates completion, checkpoint/dataset signatures, every target and
    # prediction, and independently recalculates the reported metrics first.
    report, _, _, _ = summarize(run)
    published_summary = read_json(HERE / "summary.json")
    for key in ("count", "parents", "corrected_components", "seeds", "per_seed",
                "aggregate", "zero_baseline", "paired_comparison"):
        if published_summary[key] != report[key]:
            raise ValueError(f"Published summary differs from independently verified {key}")
    signature = report["provenance"]["signature"]
    plan, sources = signature["plan"], []

    def source(path, role):
        path = path.resolve()
        sources.append(dict(path=path.relative_to(ROOT).as_posix(),
                            role=role, sha256=digest(path)))

    raw = read_json(ROOT / plan["datasets"]["swap"])
    truth = test_manifest(raw)
    test_rows = [dict(pair_id=pid, **{key: row[key] for key in
                ("parent_id", "component", "reference_sequence", "variant_sequence", "target")})
                 for pid, row in sorted(truth.items())]
    predictions, histories, checkpoints = [], [], []
    for name in ("swap", "mixed"):
        source(ROOT / plan["datasets"][name], "training_dataset_manifest")
        for seed in plan["seeds"]:
            directory = run / name / f"seed-{seed}"
            complete = read_json(directory / "complete.json")
            history = read_json(directory / "history.json")
            metrics = read_json(directory / "test_metrics.json")
            if [row["epoch"] for row in history] != list(range(1, complete["epochs_run"] + 1)):
                raise ValueError("History epochs are missing, duplicate, or unordered")
            best = min(history, key=lambda row: row["validation_mae"])
            if best["epoch"] != complete["best_epoch"] or not close(best["validation_mae"], complete["best_validation_mae"]):
                raise ValueError("Selected checkpoint is not the minimum validation-MAE epoch")
            for row in history:
                histories.append(dict(model=name, seed=seed, **row,
                                      selected_checkpoint=row["epoch"] == best["epoch"]))
            for row in sorted(metrics["predictions"], key=lambda value: value["pair_id"]):
                predictions.append(dict(model=name, seed=seed, pair_id=row["pair_id"],
                    parent_id=row["parent_id"], component=truth[row["pair_id"]]["component"],
                    target=row["target"], prediction=row["prediction"]))
            checkpoints.append(dict(model=name, seed=seed, best_epoch=complete["best_epoch"],
                best_validation_mae=complete["best_validation_mae"], epochs_run=complete["epochs_run"],
                head_sha256=complete["head_sha256"],
                head_path=(directory / "head.pt").relative_to(ROOT).as_posix()))
            for filename in ("complete.json", "config.json", "history.json", "test_metrics.json", "head.pt"):
                source(directory / filename, "completed_run_evidence")
    source(run / "training_complete.json", "all_training_completion")
    source(run / "test_results.json", "all_test_completion")
    write_csv(HERE / "test_pairs.csv", test_rows,
              ["pair_id", "parent_id", "component", "reference_sequence", "variant_sequence", "target"])
    write_csv(HERE / "test_predictions.csv", predictions,
              ["model", "seed", "pair_id", "parent_id", "component", "target", "prediction"])
    write_csv(HERE / "training_history.csv", histories,
              ["model", "seed", "epoch", "train_mse", "validation_mae", "stale_epochs", "seconds", "selected_checkpoint"])
    publication = dict(schema_version=1, status="exported_from_completed_and_independently_verified_runs",
        source_run=run.relative_to(ROOT).as_posix(), models=["swap", "mixed"], seeds=plan["seeds"],
        test_pair_count=len(test_rows), prediction_rows=len(predictions), history_rows=len(histories),
        units="kcal/mol", sign_convention="positive_destabilizing", checkpoints=checkpoints,
        dataset_manifest_sha256=signature["datasets"], source_artifacts=sources,
        exports={name: digest(HERE / name) for name in
                 ("test_pairs.csv", "test_predictions.csv", "training_history.csv", "summary.json", "split_audit.json")},
        source_code_sha256=signature["code"], backbone_checkpoint_sha256=signature["checkpoint_sha256"],
        export_code_sha256=digest(__file__),
        verification="python -B Analysis/family_retraining/verify_published.py",
        limitations=["Checkpoints, feature cache, and full training manifests remain local; hashes identify the source artifacts.",
            "Published exports support metric and checkpoint-selection verification, not fresh model inference.",
            "Internal evaluation of previously inspected data; unknown remote homology remains possible."])
    (HERE / "publication_manifest.json").write_bytes((json.dumps(publication, indent=2) + "\n").encode("utf-8"))
    return {key: publication[key] for key in ("status", "test_pair_count", "prediction_rows", "history_rows")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "Results/family-retrain-20261128")
    args = parser.parse_args()
    print(json.dumps(export(args.run.resolve()), indent=2))


if __name__ == "__main__":
    main()
