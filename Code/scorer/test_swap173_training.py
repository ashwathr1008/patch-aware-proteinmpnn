"""Training recovery and test-gate checks without scientific model execution."""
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
from baseline.run_baseline import sha256
from scorer import train_local_heads as original
from scorer import train_swap173 as trainer
from scorer.train_family_heads import write_json


def row(i=0, split="train"):
    target = (0.3, -0.2, 0.6)[i % 3]
    return dict(pair_id=f"{split}-{i}", parent_id="p", split=split, family="f", component="c",
                target=target, d=-target, region_indices=[0, 1], swapped_indices=[0, 1],
                restores_wild_type=True, reference_sequence="AC", variant_sequence="CA", is_swap=True)


class FixtureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(2, 2)
        self.model.weight.data.fill_(0.1)
        self.model.bias.data.zero_()
        self.width, self.vocabulary = 173, "ACDEFGHIKLMNPQRSTVWYX"
        self.requires_grad_(False)
        self.eval()


class FixtureBank:
    orders = {"p": [[0, 1], [1, 0]]}

    def __init__(self):
        self.seen = []
        self.features = torch.arange(4 * 173, dtype=torch.float32).reshape(2, 2, 173) / 700.

    def predict(self, head, pairs, indices, name):
        self.seen.extend(pair["split"] for pair in pairs)
        if "test" in self.seen:
            raise AssertionError("Test data opened while training")
        values = []
        for pair, order in zip(pairs, indices):
            scores = head(self.features + order * .01, torch.ones(2, 2))
            values.append(scores[1] - scores[0])
        return torch.stack(values)


def small_plan():
    plan = copy.deepcopy(original.DEFAULTS)
    plan.update(device="cpu", seeds=[137], orders=2, maximum_epochs=3, hidden_width=4, batch_size=2)
    for options in plan["objectives"].values():
        options["patience"] = 10
    return plan


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_173_continuation_preserves_parameters_sampling_and_test_gate(self):
        dataset = dict(partitions={split: [row(i, split) for i in range(3)]
                                  for split in ("train", "validation", "test")})
        plan = small_plan()
        signature = dict(datasets={"swap": "data"}, checkpoint_sha256="weights", plan=plan)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for objective in trainer.OBJECTIVES:
                full, interrupted = root / objective / "full", root / objective / "resume"
                expected = ("swap", objective, "local_mean", 137, False)
                bank = FixtureBank()
                original.fit_one(plan, objective, "local_mean", 137, dataset, FixtureExtractor(), bank,
                                 signature, full)
                def stop(epoch):
                    if epoch == 1:
                        raise RuntimeError("simulated interruption")
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    original.fit_one(plan, objective, "local_mean", 137, dataset, FixtureExtractor(), FixtureBank(),
                                     signature, interrupted, epoch_callback=stop)
                original.fit_one(plan, objective, "local_mean", 137, dataset, FixtureExtractor(), FixtureBank(),
                                 signature, interrupted, resume=True)
                for destination in (full, interrupted):
                    trainer.seal_complete(destination, signature, expected)
                    trainer.verify_complete(destination, signature, expected)
                a = torch.load(full / "head.pt", weights_only=True)
                b = torch.load(interrupted / "head.pt", weights_only=True)
                self.assertTrue(all(torch.equal(a["head_state_dict"][key], b["head_state_dict"][key])
                                    for key in a["head_state_dict"]))
                histories = [json.loads((destination / "history.json").read_text()) for destination in (full, interrupted)]
                self.assertEqual([epoch["sampling_sha256"] for epoch in histories[0]],
                                 [epoch["sampling_sha256"] for epoch in histories[1]])
                self.assertNotIn("test", bank.seen)
                changed = json.loads((full / "history.json").read_text())
                changed[0]["seconds"] += 1
                write_json(full / "history.json", changed)
                with self.assertRaisesRegex(ValueError, "evidence"):
                    trainer.verify_complete(full, signature, expected)


class SelectionTests(unittest.TestCase):
    def fake_run(self, root, signature, identity):
        destination = root / trainer.run_id(*identity)
        destination.mkdir(parents=True)
        metrics = dict(mae=.5, family_macro_accuracy=.7)
        config = dict(input_width=173, feature_standardization="none", head_nonzero_gradient_verified=True,
                      backbone_digest_before="same", backbone_digest_after="same", best_validation=metrics,
                      best_epoch=1, epochs_run=1)
        write_json(destination / "config.json", config)
        write_json(destination / "history.json", [dict(epoch=1, validation=metrics)])
        write_json(destination / "signature.json", signature)
        write_json(destination / "validation_metrics.json", dict(metrics=metrics, predictions=[]))
        (destination / "head.pt").write_bytes(b"fixture checkpoint")
        write_json(destination / "complete.json", dict(signature=signature, condition=identity[0], objective=identity[1],
                   head=identity[2], seed=identity[3], control=False, best_epoch=1, epochs_run=1, validation=metrics,
                   head_sha256=sha256(destination / "head.pt"), validation_sha256=sha256(destination / "validation_metrics.json")))
        trainer.seal_complete(destination, signature, (*identity, False))
        return destination

    def test_gate_requires_all_twelve_and_detects_checkpoint_mutation(self):
        plan = copy.deepcopy(original.DEFAULTS)
        signature = dict(plan=plan)
        identities = trainer.planned_runs(plan)
        self.assertEqual(len(identities), 12)
        self.assertTrue(all(identity[0] == "swap" for identity in identities))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for identity in identities[:-1]:
                self.fake_run(root, signature, identity)
            with self.assertRaisesRegex(ValueError, "complete"):
                trainer.select_architectures(plan, signature, root)
            self.assertFalse((root / "selection.json").exists())
            last = self.fake_run(root, signature, identities[-1])
            selection = trainer.select_architectures(plan, signature, root)
            self.assertEqual(selection["primary_head"], "local_mean")
            self.assertEqual(selection["selected"], dict(regression="whole_chain_mean", ranking="whole_chain_mean"))
            self.assertFalse(selection["test_opened"])
            self.assertEqual(trainer.select_architectures(plan, signature, root), selection)
            (last / "head.pt").write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "changed"):
                trainer.select_architectures(plan, signature, root)

    def test_feature_settings_and_historical_optimizer_are_pinned(self):
        config = json.loads((trainer.ROOT / "Code/scorer/run_swap173.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            write_json(path, config)
            self.assertEqual(trainer.load_plan(path)["input_width"], 173)
            config["objectives"]["ranking"]["weight_decay"] = .01
            write_json(path, config)
            with self.assertRaisesRegex(ValueError, "Historical protocol"):
                trainer.load_plan(path)

    def test_hook_failure_does_not_discard_verified_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(trainer.subprocess, "run", side_effect=OSError("temporarily unavailable")):
                trainer.after_fit(["publisher"], root)
            self.assertEqual(json.loads((root / "publication_hook.json").read_text())["returncode"], -1)


class FrozenTests(unittest.TestCase):
    def test_reuse_requires_same_labels_masks_and_scores(self):
        rows = [{**row(i, "test"), "q": .15 * (-1 if i % 2 else 1)} for i in range(3)]
        historical = dict(predictions=rows, metrics=original.summarize_predictions(rows, "ranking"))
        recalculated = copy.deepcopy(historical)
        self.assertEqual(trainer.validate_frozen_parity(recalculated, historical)["count"], 3)
        recalculated["predictions"][0]["target"] += .01
        with self.assertRaisesRegex(ValueError, "label"):
            trainer.validate_frozen_parity(recalculated, historical)
        recalculated = copy.deepcopy(historical)
        recalculated["predictions"][0]["q"] += .01
        with self.assertRaisesRegex(ValueError, "scores differ"):
            trainer.validate_frozen_parity(recalculated, historical)
        recalculated = copy.deepcopy(historical)
        recalculated["predictions"][0]["q"] *= -1
        with self.assertRaisesRegex(ValueError, "decisions"):
            trainer.validate_frozen_parity(recalculated, historical)


if __name__ == "__main__":
    unittest.main()
