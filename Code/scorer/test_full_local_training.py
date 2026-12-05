"""Full-cohort protocol parity and reuse/test-isolation checks on tiny fixtures."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scorer import train_family_heads as original
from scorer import train_full_local_heads as full
from test_family_training import FixtureExtractor, FixtureBackend


def dataset():
    partitions = {split: [dict(pair_id=f"{split}-{i}", parent_id="p", split=split,
        reference_sequence="AC", variant_sequence="CA", pair_kind="reference_variant", is_swap=True,
        target=value, family="f", component="c", d=-value, region_indices=[0, 1], swapped_indices=[0, 1],
        restores_wild_type=True, scale=i + 1) for i, value in enumerate((0., .3, -.2))]
        for split in ("train", "validation", "test")}
    return dict(partitions=partitions, raw={"homology": {"method": "fixture"}, "parents": []})


class FixtureLocalBank(FixtureBackend):
    def predict(self, head, pairs, indices, head_name):
        return super().predict(head, pairs, indices)


def plan():
    return dict(full.DEFAULTS, device="cpu", hidden_width=4, maximum_epochs=4,
                patience=20, orders=2, seeds=[137], lr=.01, batch_size=2)


class FullTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.signature = {"checkpoint_sha256": "fixture", "datasets": {"swap": "fixture"}}

    def test_full_mask_local_fit_matches_original_sampling_loss_and_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            old, new = Path(temp) / "old", Path(temp) / "new"
            configured = plan()
            original.fit_one(configured, "swap", 137, dataset(), FixtureExtractor(), FixtureBackend(), self.signature, old)
            full.fit_local(configured, "local_mean", 137, dataset(), FixtureExtractor(), FixtureLocalBank(), self.signature, new)
            a, b = (torch.load(path / "last.pt", weights_only=True) for path in (old, new))
            self.assertEqual(a["python_rng"], b["python_rng"])
            for key in a["head_state_dict"]:
                self.assertTrue(torch.equal(a["head_state_dict"][key], b["head_state_dict"][key]))
                self.assertTrue(torch.equal(a["best_state"][key], b["best_state"][key]))
            for x, y in zip(a["history"], b["history"]):
                self.assertEqual(x["train_mse"], y["train_mse"])
                self.assertEqual(x["validation_mae"], y["validation_mae"])
            self.assertFalse((new / "test_metrics.json").exists())

    def test_attention_optimizer_rng_resume_and_zero_target_retained(self):
        configured = plan()
        with tempfile.TemporaryDirectory() as temp:
            uninterrupted, resumed = Path(temp) / "full", Path(temp) / "resume"
            bank = FixtureLocalBank()
            full.fit_local(configured, "local_attention", 137, dataset(), FixtureExtractor(), bank,
                           self.signature, uninterrupted)
            def interrupt(epoch):
                if epoch == 2:
                    raise InterruptedError("fixture")
            with self.assertRaises(InterruptedError):
                full.fit_local(configured, "local_attention", 137, dataset(), FixtureExtractor(), FixtureLocalBank(),
                               self.signature, resumed, epoch_callback=interrupt)
            with self.assertRaisesRegex(ValueError, "requires --resume"):
                full.fit_local(configured, "local_attention", 137, dataset(), FixtureExtractor(), FixtureLocalBank(),
                               self.signature, resumed)
            full.fit_local(configured, "local_attention", 137, dataset(), FixtureExtractor(), FixtureLocalBank(),
                           self.signature, resumed, resume=True)
            a, b = (torch.load(p / "last.pt", weights_only=True) for p in (uninterrupted, resumed))
            for key in a["head_state_dict"]:
                self.assertTrue(torch.equal(a["head_state_dict"][key], b["head_state_dict"][key]))
            self.assertEqual(a["python_rng"], b["python_rng"])
            result = full.read_json(uninterrupted / "validation_metrics.json")
            self.assertEqual(result["metrics"]["count"], 3)
            self.assertTrue(any(r["target"] == 0 for r in result["predictions"]))
            self.assertNotIn("test", bank.seen)

    def test_reused_predictions_preserve_values_and_reject_changed_truth(self):
        rows = dataset()["partitions"]["test"]
        source = dict(all={"count": 3, "mae": .1}, predictions=[
            dict(pair_id=r["pair_id"], parent_id="p", target=r["target"], prediction=r["target"] + .1, is_swap=True)
            for r in rows])
        converted = full.convert_reused_test(rows, source)
        self.assertEqual([p["prediction"] for p in converted["predictions"]], [p["prediction"] for p in source["predictions"]])
        self.assertTrue(all(p["q"] == -p["prediction"] and p["d"] == -p["target"] for p in converted["predictions"]))
        source["predictions"][0]["target"] = 9
        with self.assertRaisesRegex(ValueError, "identity/target"):
            full.convert_reused_test(rows, source)

    def test_all12fit_gate_and_hyperparameter_drift_rejection(self):
        configured = copy.deepcopy(full.DEFAULTS)
        self.assertEqual(len(full.planned_runs(configured)), 12)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "All six local"):
                full.select(configured, self.signature, Path(temp))
            path = Path(temp) / "plan.json"
            path.write_text(json.dumps({"lr": .002}))
            with self.assertRaisesRegex(ValueError, "preserve original setting"):
                full.load_plan(path)


if __name__ == "__main__":
    unittest.main()
