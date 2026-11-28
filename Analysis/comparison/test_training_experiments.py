"""Small regression tests; no production training or test-set evaluation."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import bootstrap
sys.path.insert(0, str(bootstrap.PROJECT / "Code/scorer"))
import torch
from test_predictor import TinyDecoder, features
from scorer.predictor import FrozenDecoder, weight_digest
from scorer.cache import FeatureCache
from experiment_support import EarlyStopping, ExperimentCache
from prepare_training_experiments import expanded_manifest, digest
from train_experiments import fit


class ExperimentTests(unittest.TestCase):
    def test_patience_and_best_checkpoint_are_distinct(self):
        stopping = EarlyStopping(2, .01)
        self.assertEqual(stopping.update(.5, 1), (True, False))
        self.assertEqual(stopping.update(.495, 2), (True, False))
        self.assertEqual(stopping.update(.496, 3), (False, True))
        self.assertEqual(stopping.best_epoch, 2)
        with self.assertRaises(ValueError):
            stopping.update(float("nan"), 4)

    def test_expansion_preserves_heldout_and_rejects_changed_labels(self):
        parents = [{"parent_id": s, "split": s, "homology_group": s,
                    "reference_sequence": "ACDE", "pdb_sha256": s} for s in ("train", "validation", "test")]
        pairs = [{"pair_id": s, "parent_id": s, "ddg": 1} for s in ("train", "validation", "test")]
        prior = {"parents": parents, "pairs": pairs}
        full = {"parents": parents, "pairs": pairs + [{"pair_id": "extra", "parent_id": "train", "ddg": 2}]}
        result = expanded_manifest(full, prior)
        self.assertEqual(len(result["pairs"]), 4)
        bad = {**prior, "pairs": [{**p, "ddg": 999} for p in pairs]}
        with self.assertRaises(ValueError):
            expanded_manifest(full, bad)

    def test_existing_cache_is_read_only_and_misses_write_locally(self):
        extractor = FrozenDecoder(TinyDecoder())
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE / ".tmp") as tmp:
            root = Path(tmp)
            source = FeatureCache(root / "source", extractor, {})
            expected = source.get_many(features(), ["ACDE"], [0, 1, 2, 3])[0][0]
            path = source.path
            source.close()
            before = digest(path)
            cache = ExperimentCache(root / "local", root / "source", extractor, {})
            actual = cache.get_many(features(), ["ACDE"], [0, 1, 2, 3])[0][0]
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(cache.stats["extractor_calls"], 0)
            with self.assertRaises(sqlite3.OperationalError):
                cache.db.existing.execute("DELETE FROM features")
            cache.get_many(features(), ["CADE"], [0, 1, 2, 3])
            self.assertEqual(cache.stats["extractor_calls"], 1)
            cache.close()
            self.assertEqual(before, digest(path))

    def test_training_stops_saves_best_and_never_evaluates_test(self):
        torch.manual_seed(7)
        extractor = FrozenDecoder(TinyDecoder())
        parent = {"reference_sequence": "ACDE", "coordinates": features()["X"][0].tolist()}
        pair = {"pair_id": "train", "parent_id": "p", "reference_sequence": "ACDE",
                "variant_sequence": "CADE", "target": 1., "is_swap": True}
        partitions = {s: [{**pair, "pair_id": s}] for s in ("train", "validation", "test")}
        parents, orders = {"p": parent}, {"p": [[0, 1, 2, 3]]}
        plan = {"maximum_epochs": 10, "patience": 2, "min_delta": .01, "device": "cpu",
                "batch_size": 1, "orders": 1, "order_seed": 137,
                "checkpoint": "Runs/vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt"}
        trial = {"id": "tiny", "hidden_width": 8, "lr": .001, "weight_decay": .01}
        seen = []
        def validation(*args):
            seen.append([p["pair_id"] for p in args[3]])
            return {"all": {"mae": [.5, .495, .496][len(seen) - 1]}}
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE / ".tmp") as tmp:
            root = Path(tmp)
            data = root / "data.json"
            data.write_text("{}")
            before = weight_digest(extractor.model)
            cache = FeatureCache(root / "cache", extractor, {})
            try:
                with patch("train_experiments.evaluate", side_effect=validation):
                    fit(plan, trial, 137, (data, {"homology": {}, "parents": []}, parents, partitions), extractor, cache,
                        orders, before, {"test": True}, root / "run")
            finally:
                cache.close()
            result = json.loads((root / "run/complete.json").read_text())
            self.assertEqual(result["epochs_run"], 3)
            self.assertEqual(result["best_epoch"], 2)
            self.assertEqual(seen, [["validation"]] * 3)
            self.assertEqual(before, weight_digest(extractor.model))
            bundle = torch.load(root / "run/head.pt", weights_only=True)
            self.assertTrue(bundle["config"]["head_nonzero_gradient_verified"])


if __name__ == "__main__":
    (bootstrap.HERE / ".tmp").mkdir(exist_ok=True)
    unittest.main()
