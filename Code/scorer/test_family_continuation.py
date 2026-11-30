"""Synthetic continuation parity, interruption, original-prefix and evidence tests."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from scorer import continue_family_heads as continuation
from scorer import train_family_heads as original
from scorer.test_family_training import FixtureExtractor, FixtureBackend, fixture_dataset, fixture_plan


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.old_signature = {"checkpoint_sha256": "fixture", "datasets": {"swap": "fixture"}}

    def source(self, root, epochs=2, patience=20):
        settings = dict(fixture_plan(), maximum_epochs=epochs, patience=patience)
        path = root / "source"
        original.fit_one(settings, "swap", 137, fixture_dataset(), FixtureExtractor(), FixtureBackend(), self.old_signature, path)
        plan = dict(source_epoch=epochs, target_epoch=6, output="fixture-output")
        evidence = {f: continuation.sha256(path / f) for f in continuation.SOURCE_FILES}
        signature = dict(plan=plan, source_runs={"swap/seed-137": dict(files=evidence, original_updates=epochs * 2)})
        return settings, plan, path, signature

    def run_continuation(self, settings, plan, source, signature, output, **kwargs):
        backend = FixtureBackend()
        continuation.continue_one(settings, plan, "swap", 137, fixture_dataset(), FixtureExtractor(), backend,
                                  signature, source, output, **kwargs)
        self.assertNotIn("test", backend.seen)

    def test_continuation_matches_uninterrupted_original_training_bitwise(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings, plan, source, signature = self.source(root)
            old_bytes = {p.name: p.read_bytes() for p in source.iterdir()}
            full = root / "full"
            original.fit_one(dict(settings, maximum_epochs=6), "swap", 137, fixture_dataset(), FixtureExtractor(),
                             FixtureBackend(), self.old_signature, full)
            output = root / "continued"
            self.run_continuation(settings, plan, source, signature, output)
            expected, actual = [torch.load(p / "last.pt", weights_only=True) for p in (full, output)]
            for field in ("head_state_dict", "optimizer_state_dict", "python_rng", "torch_rng", "cuda_rng", "best_state", "best_validation", "stopping"):
                self.assertTrue(continuation.state_equal(expected[field], actual[field]), field)
            for a, b in zip(expected["history"], actual["history"]):
                self.assertEqual({k: v for k, v in a.items() if k != "seconds"}, {k: v for k, v in b.items() if k != "seconds"})
            self.assertEqual(old_bytes, {p.name: p.read_bytes() for p in source.iterdir()})
            self.assertEqual(continuation.verify_complete(output, signature)["total_updates"], 12)
            self.assertFalse((output / "test_metrics.json").exists())

    def test_interruption_resume_and_original_prefix_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings, plan, source, signature = self.source(root)
            full, interrupted = root / "full", root / "interrupted"
            self.run_continuation(settings, plan, source, signature, full)
            def interrupt(epoch):
                if epoch == 4:
                    raise InterruptedError("fixture interruption")
            with self.assertRaises(InterruptedError):
                self.run_continuation(settings, plan, source, signature, interrupted, epoch_callback=interrupt)
            with self.assertRaisesRegex(ValueError, "requires --resume"):
                self.run_continuation(settings, plan, source, signature, interrupted)
            checkpoint = torch.load(interrupted / "last.pt", weights_only=True)
            bad = copy.deepcopy(checkpoint)
            bad["history"][0]["validation_mae"] += .1
            torch.save(bad, interrupted / "last.pt")
            with self.assertRaisesRegex(ValueError, "original history prefix"):
                self.run_continuation(settings, plan, source, signature, interrupted, resume=True)
            torch.save(checkpoint, interrupted / "last.pt")
            self.run_continuation(settings, plan, source, signature, interrupted, resume=True)
            a, b = [torch.load(p / "last.pt", weights_only=True) for p in (full, interrupted)]
            for field in ("head_state_dict", "optimizer_state_dict", "python_rng", "torch_rng", "cuda_rng", "best_state", "best_validation", "stopping"):
                self.assertTrue(continuation.state_equal(a[field], b[field]), field)

    def test_fixed_duration_ignores_patience_and_retains_original_best(self):
        def metric(value):
            return lambda *_args: {"all": {"mae": value}, "predictions": []}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Two original epochs: epoch one wins, then the patience-one rule stops.
            values = iter((.2, .3))
            with patch.object(original, "evaluate_head", lambda *_a: metric(next(values))()):
                settings, plan, source, signature = self.source(root, patience=1)
            with patch.object(continuation, "evaluate_head", metric(.4)):
                self.run_continuation(settings, plan, source, signature, root / "continued")
            complete = continuation.verify_complete(root / "continued", signature)
            self.assertEqual((complete["epochs_run"], complete["best_epoch"], complete["best_validation_mae"]), (6, 1, .2))
            old = torch.load(source / "head.pt", weights_only=True)
            new = torch.load(root / "continued/head.pt", weights_only=True)
            self.assertTrue(continuation.state_equal(old["head_state_dict"], new["head_state_dict"]))

    def test_source_evidence_update_counter_and_sampler_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings, plan, source, signature = self.source(root)
            state = torch.load(source / "last.pt", weights_only=True)
            history = continuation.read_json(source / "history.json")
            continuation.validate_prefix(state, history, 2, 3, 2, 137, 2)
            bad = copy.deepcopy(state)
            next(iter(bad["optimizer_state_dict"]["state"].values()))["step"] += 1
            with self.assertRaisesRegex(ValueError, "optimizer update"):
                continuation.validate_prefix(bad, history, 2, 3, 2, 137, 2)
            with self.assertRaisesRegex(ValueError, "sampling RNG"):
                continuation.validate_prefix(state, history, 2, 3, 2, 271, 2)
            (source / "history.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "source evidence changed"):
                self.run_continuation(settings, plan, source, signature, root / "continued")


if __name__ == "__main__":
    unittest.main()
