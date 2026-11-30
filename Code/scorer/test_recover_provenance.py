"""Check that a finished campaign can be made citable after the fact.

The two three-heads campaigns recorded their flags but not their input digests, their
driver commit, or which families landed in which fold. Everything needed is still on
disk, so `recover` reconstructs the record rather than re-running 144 fits.

The load-bearing test is `test_derived_folds_match_the_folds_that_actually_ran`. The
fold assignment is reconstructed from `fold_seed`, which is only trustworthy if it
reproduces the assignment visible in the saved predictions. If those disagree, the
recovered record is fiction and the campaign really would need re-running.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import recover_provenance as rp


CONFIG = {
    "states": "decoder_states.npy", "lengths": "lengths.npy",
    "contrasts": "contrasts.csv", "frozen": "frozen_contrasts.csv",
    "output": "run", "folds": 4, "fold_seed": 7, "seeds": "7,17,27",
    "hidden": 64, "epochs": 60, "max_steps": 400, "patience": 10,
}


def cohort(families=8, per_family=5):
    rows = []
    for f in range(families):
        for i in range(per_family):
            rows.append({"family": "fam%d" % f, "domain": "dom%d" % f,
                         "contrast_id": "c%d_%d" % (f, i)})
    return rows


def write_run(directory, rows, config=None, with_config=True, folds=4, seed=7):
    """A minimal finished campaign: the four inputs, a summary and its predictions."""
    directory = Path(directory)
    settings = dict(CONFIG if config is None else config)
    settings["folds"], settings["fold_seed"] = folds, seed
    for key in ("states", "lengths", "contrasts", "frozen"):
        path = directory / settings[key]
        path.write_bytes(key.encode() * 64)
        settings[key] = str(path)
    with (directory / settings["contrasts"]).open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=["contrast_id", "domain", "family"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"families": 8, "domains": 8, "runs": [{"head": "local_mean", "fold": 0}]}
    if with_config:
        summary["config"] = settings
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    predictions = []
    for fold_index in range(folds):
        _, _, test_rows = rp.partition(rows, folds, fold_index, seed)
        for row in test_rows:
            predictions.append({"contrast_id": row["contrast_id"], "family": row["family"],
                                "fold": fold_index, "head": "local_mean", "seed": 7})
    with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    return settings


class FoldAssignment(unittest.TestCase):
    def test_is_deterministic_and_covers_every_family_exactly_once(self):
        rows = cohort(families=9, per_family=4)
        assignment = rp.fold_assignment(rows, 8, 7)
        self.assertEqual(assignment, rp.fold_assignment(rows, 8, 7))
        tested = [f for index in sorted(assignment) for f in assignment[index]["test"]]
        self.assertEqual(sorted(tested), sorted({r["family"] for r in rows}))
        self.assertEqual(len(tested), len(set(tested)))

    def test_validation_is_disjoint_from_test_within_a_fold(self):
        rows = cohort(families=9, per_family=4)
        for index, split in rp.fold_assignment(rows, 8, 7).items():
            self.assertFalse(set(split["test"]) & set(split["validation"]),
                             "fold %s shares families" % index)

    def test_a_different_seed_gives_a_different_assignment(self):
        rows = cohort(families=9, per_family=4)
        self.assertNotEqual(rp.fold_assignment(rows, 8, 7),
                            rp.fold_assignment(rows, 8, 17))


class Recover(unittest.TestCase):
    def test_writes_hashes_flags_and_the_driver_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, cohort())
            record = rp.recover(Path(directory), "eb106f7")
            self.assertEqual(record["driver_commit"], "eb106f7")
            self.assertEqual(set(record["input_sha256"]),
                             {"states", "lengths", "contrasts", "frozen"})
            self.assertEqual(record["decoding_orders"], 1)
            self.assertEqual(record["config"]["fold_seed"], 7)
            self.assertTrue((Path(directory) / "run_record.json").exists())
            for digest in record["input_sha256"].values():
                self.assertEqual(len(digest), 64)

    def test_derived_folds_match_the_folds_that_actually_ran(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, cohort(families=8, per_family=6))
            record = rp.recover(Path(directory), "eb106f7")
            self.assertTrue(record["fold_assignment_verified"])

    def test_detects_a_predictions_file_that_contradicts_the_fold_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = cohort(families=8, per_family=6)
            write_run(directory, rows)
            path = Path(directory) / "predictions.csv"
            lines = path.read_text(encoding="utf-8").splitlines()
            header, body = lines[0], lines[1:]
            fields = header.split(",")
            fold = fields.index("fold")
            shifted = []
            for line in body:
                cells = line.split(",")
                cells[fold] = str((int(cells[fold]) + 1) % 4)
                shifted.append(",".join(cells))
            path.write_text("\n".join([header] + shifted) + "\n", encoding="utf-8")
            record = rp.recover(Path(directory), "eb106f7")
            self.assertFalse(record["fold_assignment_verified"])

    def test_refuses_a_run_without_a_config_block(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, cohort(), with_config=False)
            with self.assertRaises(ValueError):
                rp.recover(Path(directory), "eb106f7")

    def test_refuses_to_overwrite_an_existing_record(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, cohort())
            rp.recover(Path(directory), "eb106f7")
            with self.assertRaises(FileExistsError):
                rp.recover(Path(directory), "eb106f7")


class CompareConfigs(unittest.TestCase):
    def test_path_only_differences_are_reported_as_comparable(self):
        a = dict(CONFIG, states="x/fullchain/s.npy", output="run/a")
        b = dict(CONFIG, states="x/fullchain2/s.npy", output="run/b")
        verdict = rp.compare_configs(a, b)
        self.assertTrue(verdict["comparable"])
        self.assertEqual(set(verdict["differing"]), {"states", "output"})

    def test_a_hyperparameter_difference_makes_them_incomparable(self):
        a = dict(CONFIG, states="a.npy")
        b = dict(CONFIG, states="b.npy", patience=4)
        verdict = rp.compare_configs(a, b)
        self.assertFalse(verdict["comparable"])
        self.assertIn("patience", verdict["differing"])


if __name__ == "__main__":
    unittest.main()
