"""Synthetic checks for exact original-baseline reuse and full-cohort reporting."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from full_evaluate import INPUTS, MODELS, analyze, digest, load, read_csv, write_outputs
from local_metrics import correctness, preference, score
from verify_full_published import verify


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(base):
    original, directory = base / "family_retraining", base / "full_local_heads"
    original.mkdir()
    directory.mkdir()
    seeds = [137, 271, 409]
    pairs = [dict(pair_id=f"pair{i}", parent_id=f"parent{i}", hssp_family=f"hssp{i}", component=f"component{i}",
                  reference_sequence="AC", variant_sequence="CA", target=(0. if i == 2 else (1. if i else -1.))) for i in range(3)]
    truth = {row["pair_id"]: row for row in pairs}
    original_pairs = [{key: value for key, value in row.items() if key != "hssp_family"} for row in pairs]
    registry, histories, predictions, old_predictions, checkpoints = [], [], [], [], []
    for index, model in enumerate(MODELS):
        condition, objective, head = model.split("/")
        for seed in seeds:
            key = f"{model}/seed-{seed}"
            fraction = (0.8, 0.9, 1., 0.7)[index]
            values = {pid: fraction * row["target"] for pid, row in truth.items()}
            metric = score(truth, values, regression=True)[0]
            reused = head == "whole_chain_mean"
            entry = dict(run_id=key, condition=condition, objective=objective, head=head, seed=seed, reused=reused,
                         head_sha256=f"digest-{condition}-{head}-{seed}", best_epoch=2, epochs_run=2,
                         validation={"mae": metric["mae"]}, test_metrics={field: metric[field] for field in ("mae", "rmse")})
            registry.append(entry)
            if reused:
                checkpoints.append(dict(model=condition, seed=seed, head_sha256=entry["head_sha256"], best_epoch=2, best_validation_mae=metric["mae"]))
            for epoch in (1, 2):
                histories.append(dict(run_id=key, epoch=epoch, train_mse=.1, validation_mae=metric["mae"] + (2 - epoch),
                                      stale_epochs=0, seconds=.01, selected_checkpoint=epoch == 2))
            for pid, row in truth.items():
                value = values[pid]
                predictions.append(dict(run_id=key, pair_id=pid, parent_id=row["parent_id"], hssp_family=row["hssp_family"],
                    component=row["component"], target=row["target"], prediction=value, native_q=-value, native_d=-row["target"],
                    predicted_preference=preference(value), measured_preference=preference(row["target"]), ranking_credit=correctness(value, row["target"])))
                if reused:
                    old_predictions.append(dict(model=condition, seed=seed, pair_id=pid, parent_id=row["parent_id"],
                                                component=row["component"], target=row["target"], prediction=value))
    write_csv(original / "test_pairs.csv", original_pairs)
    write_csv(original / "test_predictions.csv", old_predictions)
    write_json(original / "publication_manifest.json", {"checkpoints": checkpoints})
    write_csv(directory / "test_pairs.csv", pairs)
    write_csv(directory / "test_predictions.csv", predictions)
    write_csv(directory / "training_history.csv", histories)
    write_json(directory / "checkpoint_registry.json", {"runs": registry})
    write_json(directory / "validation_selection.json", dict(selected="local_attention", test_opened_when_frozen=False,
        mean_validation={head: registry[index * 3]["validation"]["mae"] for index, head in enumerate(("whole_chain_mean", "local_mean", "local_attention"))}))
    manifest = dict(schema_version=1, primary_fits=12, seeds=seeds,
        exports={name: digest(directory / name) for name in INPUTS},
        original_bundle_sha256={name: digest(original / name) for name in ("publication_manifest.json", "test_pairs.csv", "test_predictions.csv")})
    write_json(directory / "publication_manifest.json", manifest)
    return directory, manifest


class FullPublicationTests(unittest.TestCase):
    def test_full_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, _ = fixture(Path(temporary))
            report, parents, families = analyze(directory)
            write_outputs(directory, report, parents, families)
            self.assertEqual(verify(directory)["selected_architecture"], "local_attention")
            self.assertEqual(report["models"][MODELS[2]]["aggregate"]["mae"]["mean"], 0.)
            self.assertEqual(report["reused_fits"], 6)
            metric = report["models"][MODELS[0]]["per_seed"][0]
            self.assertEqual(metric["count"], 3)
            self.assertEqual(metric["eligible_accuracy_pairs"], 2)
            self.assertEqual(metric["zero_target_exclusions"], 1)
            self.assertAlmostEqual(metric["mae"], .4 / 3)

    def test_reused_prediction_changed_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, manifest = fixture(Path(temporary))
            path = directory / "test_predictions.csv"
            rows = read_csv(path)
            value = float(rows[0]["prediction"]) * .99
            rows[0]["prediction"], rows[0]["native_q"] = value, -value
            write_csv(path, rows)
            manifest["exports"][path.name] = digest(path)
            write_json(directory / "publication_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "reused original prediction"):
                load(directory)

    def test_test_target_changed_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, manifest = fixture(Path(temporary))
            path = directory / "test_pairs.csv"
            rows = read_csv(path)
            rows[0]["target"] = float(rows[0]["target"]) + .1
            write_csv(path, rows)
            manifest["exports"][path.name] = digest(path)
            write_json(directory / "publication_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "original test target"):
                load(directory)


if __name__ == "__main__":
    unittest.main()
