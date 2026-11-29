"""Synthetic full publication schema and failure guards; no scientific outcomes."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from evaluate_results import (HEADS, analyze, digest, expected_models, load_publication,
                              read_csv, write_outputs)
from local_metrics import TIE_TOLERANCE, correctness, preference, score
from publish_results import completion_gate
from verify_published import verify


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_metrics(truth, predictions, regression):
    value = score(truth, predictions, regression)[0]
    result = dict(count=value["count"], family_macro_accuracy=value["parent_then_family_accuracy"],
                  ranking_loss=value["ranking_loss"], median_within_parent_spearman=value["median_within_parent_spearman"])
    if regression:
        result.update(mae=value["mae"], rmse=value["rmse"])
    return result


def fixture(directory):
    seeds = [137, 271, 409]
    pairs = []
    for split in ("validation", "test"):
        for i in range(2):
            pairs.append(dict(split=split, pair_id=f"{split}{i}", parent_id=f"{split}_p{i}",
                hssp_family=f"{split}_f{i}", component=f"{split}_c{i}", target=1. if i == 0 else -1.,
                uncertainty=.1, resolved=True, reference_sequence="AC" if split == "validation" else "DE",
                variant_sequence="CA" if split == "validation" else "ED", swapped_indices="0 1", region_indices="0 1",
                restores_wild_type=False, genuine_double_mutants=True))
    truth = {split: {row["pair_id"]: row for row in pairs if row["split"] == split} for split in ("validation", "test")}
    registry, predictions, histories = [], [], []
    runs = [(model, seed) for model in expected_models() for seed in seeds]
    runs.append(("control/ranking/whole_chain_mean", 137))
    for model, seed in runs:
        condition, objective, head = model.split("/")
        run_id, control = f"{model}/seed-{seed}", condition == "control"
        values = {split: {pid: 0. if control else row["target"] for pid, row in rows.items()}
                  for split, rows in truth.items()}
        entry = dict(run_id=run_id, condition=condition, objective=objective, head=head, seed=seed, control=control,
            epochs_run=2, best_epoch=1 if control else 2,
            validation=source_metrics(truth["validation"], values["validation"], objective == "regression"))
        if not control:
            entry["test_metrics"] = source_metrics(truth["test"], values["test"], objective == "regression")
        registry.append(entry)
        for split in (("validation",) if control else ("validation", "test")):
            for pid, row in truth[split].items():
                q = values[split][pid]
                predictions.append(dict(split=split, run_id=run_id, pair_id=pid, parent_id=row["parent_id"],
                    hssp_family=row["hssp_family"], component=row["component"], target=row["target"],
                    native_d=-row["target"], native_q=-q, canonical_score=q,
                    regression_prediction=q if objective == "regression" else "",
                    predicted_preference=preference(q, TIE_TOLERANCE), measured_preference=preference(row["target"]),
                    ranking_credit=correctness(q, row["target"])))
        for epoch in (1, 2):
            best = epoch == 2 and not control
            histories.append(dict(run_id=run_id, epoch=epoch, train_loss=.1,
                validation_accuracy=1. if best else .5, validation_ranking_loss=0. if best else 1.,
                validation_mae=(0. if best else .5) if objective == "regression" else "",
                validation_rmse=(0. if best else .5) if objective == "regression" else "",
                stale_epochs=0, sampling_sha256=f"{objective}/{seed}/{epoch}", seconds=.01,
                selected_checkpoint=epoch == entry["best_epoch"]))
    for pid, row in truth["test"].items():
        q = .5 * row["target"]
        predictions.append(dict(split="test", run_id="frozen", pair_id=pid, parent_id=row["parent_id"],
            hssp_family=row["hssp_family"], component=row["component"], target=row["target"],
            native_d=-row["target"], native_q=-q, canonical_score=q, regression_prediction="",
            predicted_preference=preference(q, TIE_TOLERANCE), measured_preference=preference(row["target"]),
            ranking_credit=correctness(q, row["target"])))
    selection = dict(selected={"regression": HEADS[0], "ranking": HEADS[0]},
        mean_validation={"regression": {head: 0. for head in HEADS}, "ranking": {head: 1. for head in HEADS}},
        test_opened_when_frozen=False)
    write_csv(directory / "heldout_pairs.csv", pairs)
    write_csv(directory / "heldout_predictions.csv", predictions)
    write_csv(directory / "training_history.csv", histories)
    write_json(directory / "checkpoint_registry.json", dict(runs=registry))
    write_json(directory / "validation_selection.json", selection)
    names = ("heldout_pairs.csv", "heldout_predictions.csv", "training_history.csv", "checkpoint_registry.json", "validation_selection.json")
    manifest = dict(schema_version=1, primary_fits=24, seeds=seeds, exports={name: digest(directory / name) for name in names},
                    frozen_source_metrics=source_metrics(truth["test"], {pid: .5 * row["target"] for pid, row in truth["test"].items()}, False))
    write_json(directory / "publication_manifest.json", manifest)
    return manifest


class PublicationTests(unittest.TestCase):
    def test_complete_portable_fixture_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fixture(directory)
            report, parents, families = analyze(directory)
            write_outputs(directory, report, parents, families)
            result = verify(directory)
            self.assertEqual(result["primary_fits"], 24)
            self.assertEqual(result["test_pairs"], 2)
            self.assertEqual(report["models"]["swap/regression/whole_chain_mean"]["aggregate"]["mae"]["mean"], 0.)
            self.assertNotIn("mae", report["models"]["swap/ranking/whole_chain_mean"]["aggregate"])
            self.assertEqual(report["shuffled_control_comparison"]["unshuffled_minus_control"], .5)

    def test_native_orientation_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = fixture(directory)
            path = directory / "heldout_predictions.csv"
            rows = read_csv(path)
            rows[0]["native_q"] = str(-float(rows[0]["native_q"]))
            write_csv(path, rows)
            manifest["exports"][path.name] = digest(path)
            write_json(directory / "publication_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "native score orientation"):
                load_publication(directory)

    def test_nonbest_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = fixture(directory)
            path = directory / "checkpoint_registry.json"
            value = json.loads(path.read_text())
            value["runs"][0]["best_epoch"] = 1
            write_json(path, value)
            manifest["exports"][path.name] = digest(path)
            write_json(directory / "publication_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "validation selection"):
                load_publication(directory)

    def test_source_collection_refuses_incomplete_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "test_results.json").write_text("DO NOT PARSE")
            with self.assertRaisesRegex(ValueError, "must complete"):
                completion_gate(directory)


if __name__ == "__main__":
    unittest.main()
