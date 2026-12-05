"""Checkpoint, split, cache-equivalence and test-isolation contract tests.

The tiny features below are synthetic software fixtures, never scientific data.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from scorer import train_family_heads as training
from scorer.cache import FeatureCache, cached_predictions
from scorer.data import fixed_orders
from scorer.predictor import FrozenDecoder, StabilityHead, weight_digest
from test_predictor import TinyDecoder


class FixtureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(3, 3)
        self.model.weight.data.fill_(0.1)
        self.model.bias.data.zero_()
        self.width, self.vocabulary = 3, "ACD"
        self.requires_grad_(False)
        self.eval()


class FixtureBackend:
    def __init__(self):
        self.orders = {"p": [[0, 1], [1, 0]]}
        self.seen = []

    def predict(self, head, pairs, indices):
        self.seen.extend(p["split"] for p in pairs)
        if any(p["split"] == "test" for p in pairs):
            raise AssertionError("Test inference during training")
        values = torch.tensor([[[0.2, 0.4, 0.1], [0.7, 0.1, 0.2]],
                               [[0.6, 0.3, 0.5], [0.1, 0.5, 0.9]]])
        output = []
        for pair, index in zip(pairs, indices):
            scores = head(values + index * 0.05, torch.ones(2, 2))
            output.append((scores[1] - scores[0]) * pair.get("scale", 1))
        return torch.stack(output)


def fixture_dataset():
    rows = {split: [dict(pair_id=f"{split}-{i}", parent_id="p", split=split,
                         reference_sequence="AC", variant_sequence="CA", is_swap=True,
                         target=target, scale=i + 1) for i, target in enumerate((0.3, -0.1, 0.7))]
            for split in ("train", "validation", "test")}
    return dict(raw={"homology": {"method": "fixture"}, "parents": []}, partitions=rows)


def fixture_plan():
    return dict(training.DEFAULTS, device="cpu", hidden_width=4, seeds=[137], orders=2,
                batch_size=2, maximum_epochs=5, patience=20, lr=0.01)


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.signature = {"checkpoint_sha256": "fixture", "datasets": {"swap": "fixture"}}

    def test_best_validation_checkpoint_not_last_and_no_test_access(self):
        plan = dict(fixture_plan(), maximum_epochs=10, patience=2)
        backend, extractor = FixtureBackend(), FixtureExtractor()
        saved = []
        def fake_evaluate(head, rows, *_args):
            self.assertTrue(all(row["split"] == "validation" for row in rows))
            saved.append(copy.deepcopy(head.state_dict()))
            return {"all": {"mae": (0.4, 0.6, 0.7)[len(saved) - 1]}, "predictions": []}
        with tempfile.TemporaryDirectory() as temp, patch.object(training, "evaluate_head", fake_evaluate):
            output = Path(temp) / "run"
            training.fit_one(plan, "swap", 137, fixture_dataset(), extractor, backend, self.signature, output)
            checkpoint = torch.load(output / "head.pt", weights_only=True)
            self.assertEqual(checkpoint["config"]["best_epoch"], 1)
            self.assertEqual(checkpoint["config"]["epochs_run"], 3)
            self.assertTrue(checkpoint["config"]["early_stopped"])
            for key, value in checkpoint["head_state_dict"].items():
                self.assertTrue(torch.equal(value, saved[0][key]))
            self.assertTrue(any(not torch.equal(saved[0][k], saved[-1][k]) for k in saved[0]))
            self.assertNotIn("test", backend.seen)
            self.assertFalse((output / "test_metrics.json").exists())

    def test_subthreshold_improvement_still_saves_best(self):
        stopper = training.EarlyStopping(2, 0.001)
        self.assertEqual(stopper.update(0.5, 1), (True, False))
        self.assertEqual(stopper.update(0.4998, 2), (True, False))
        self.assertEqual(stopper.update(0.4997, 3), (True, True))
        self.assertEqual(stopper.best_epoch, 3)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            stopper.update(float("nan"), 4)

    def test_interrupted_optimizer_rng_resume_matches_uninterrupted(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as temp:
            full, interrupted = Path(temp) / "full", Path(temp) / "interrupted"
            training.fit_one(plan, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(), self.signature, full)
            def interrupt(epoch):
                if epoch == 2:
                    raise InterruptedError("simulated interruption after checkpoint")
            with self.assertRaises(InterruptedError):
                training.fit_one(plan, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(),
                                 self.signature, interrupted, epoch_callback=interrupt)
            with self.assertRaisesRegex(ValueError, "Incomplete output"):
                training.fit_one(plan, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(),
                                 self.signature, interrupted)
            altered = dict(self.signature, changed=True)
            with self.assertRaisesRegex(ValueError, "signature differs"):
                training.fit_one(plan, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(),
                                 altered, interrupted, resume=True)
            training.fit_one(plan, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(),
                             self.signature, interrupted, resume=True)
            a = torch.load(full / "last.pt", weights_only=True)
            b = torch.load(interrupted / "last.pt", weights_only=True)
            for key in a["head_state_dict"]:
                self.assertTrue(torch.equal(a["head_state_dict"][key], b["head_state_dict"][key]))
                self.assertTrue(torch.equal(a["best_state"][key], b["best_state"][key]))
            for left, right in zip(a["history"], b["history"]):
                self.assertEqual(left["validation_mae"], right["validation_mae"])
                self.assertEqual(left["train_mse"], right["train_mse"])
            self.assertEqual(a["python_rng"], b["python_rng"])
            self.assertEqual(a["epoch"], 5)
            training.verify_complete(interrupted, self.signature)
            (interrupted / "head.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "changed"):
                training.verify_complete(interrupted, self.signature)

    def test_test_evaluation_requires_completed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "Every prespecified"):
                training.verify_complete(Path(temp), self.signature)

    def test_nonfinite_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            for key in ("lr", "weight_decay", "feature_memory_gib", "min_delta"):
                path.write_text(json.dumps({key: float("nan")}))
                with self.assertRaises(ValueError):
                    training.load_plan(path)


class SplitContractTests(unittest.TestCase):
    def datasets(self):
        parents, partitions = {}, {}
        for split, ref, var in (("train", "ACDE", "CADE"), ("validation", "FGHI", "GFHI"), ("test", "KLMN", "LKMN")):
            parents[split] = dict(reference_sequence=ref, pdb_sha256=split, chain="A", split=split, homology_group=split)
            partitions[split] = [dict(pair_id=split, parent_id=split, reference_sequence=ref,
                                      variant_sequence=var, target=0.3, is_swap=True)]
        return {name: dict(parents=copy.deepcopy(parents), partitions=copy.deepcopy(partitions))
                for name in ("swap", "mixed")}

    def test_common_heldout_labels_and_size_required(self):
        data = self.datasets()
        training.validate_datasets(data)
        data["mixed"]["partitions"]["validation"][0]["target"] = 0.4
        with self.assertRaisesRegex(ValueError, "Held-out"):
            training.validate_datasets(data)
        data = self.datasets()
        data["mixed"]["partitions"]["train"] *= 2
        with self.assertRaisesRegex(ValueError, "counts must match"):
            training.validate_datasets(data)
        data = self.datasets()
        del data["mixed"]["parents"]["train"]
        with self.assertRaisesRegex(ValueError, "identical parent cohort"):
            training.validate_datasets(data)

    def test_cross_manifest_family_and_reference_leakage_rejected(self):
        data = self.datasets()
        data["mixed"]["parents"]["extra"] = dict(reference_sequence="PQRS", pdb_sha256="x", chain="A",
                                                   split="train", homology_group="test")
        with self.assertRaisesRegex(ValueError, "Family crosses"):
            training.validate_datasets(data)
        data = self.datasets()
        data["mixed"]["parents"]["extra"] = dict(reference_sequence="GFHI", pdb_sha256="x", chain="A",
                                                   split="train", homology_group="extra")
        with self.assertRaisesRegex(ValueError, "reference crosses"):
            training.validate_datasets(data)


class FeatureBankTests(unittest.TestCase):
    def test_memory_bank_matches_cached_predictions_and_gradients(self):
        torch.manual_seed(9)
        extractor = FrozenDecoder(TinyDecoder())
        head = StabilityHead(extractor.width, 6)
        parents = {"p": {"reference_sequence": "ACDE", "coordinates": torch.zeros(4, 4, 3).tolist()},
                   "q": {"reference_sequence": "ACDEFG", "coordinates": torch.zeros(6, 4, 3).tolist()}}
        orders = {p: fixed_orders(len(v["reference_sequence"]), 2, 137, p) for p, v in parents.items()}
        pairs = [dict(parent_id="p", reference_sequence="ACDE", variant_sequence="CADE"),
                 dict(parent_id="q", reference_sequence="ACDEFG", variant_sequence="CADEFG")]
        indices = [0, 1]
        with tempfile.TemporaryDirectory() as temp:
            cache = FeatureCache(temp, extractor, {"weights": weight_digest(extractor.model)}, memory_entries=0)
            bank = training.MemoryFeatureBank(cache, parents, orders, "cpu", memory_gib=0.01)
            expected = cached_predictions(cache, head, parents, pairs, orders, indices, "cpu")
            expected.square().sum().backward()
            gradients = [p.grad.clone() for p in head.parameters()]
            head.zero_grad(set_to_none=True)
            actual = bank.predict(head, pairs, indices)
            actual.square().sum().backward()
            self.assertTrue(torch.equal(expected, actual))
            for left, right in zip(gradients, head.parameters()):
                self.assertTrue(torch.equal(left, right.grad))
            calls = cache.stats.copy()
            bank.predict(head, pairs, indices)
            self.assertEqual(calls, cache.stats)
            self.assertLessEqual(bank.used_bytes, bank.maximum_bytes)
            cache.close()


if __name__ == "__main__":
    unittest.main()
