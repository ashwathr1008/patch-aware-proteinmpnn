"""Small deterministic contract tests; no scientific model runs are launched."""
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from baseline.run_baseline import sha256
from scorer.cache import FeatureCache
from scorer.data import fixed_orders
from scorer.local_heads import HEADS, build_head, local_region
from scorer.predictor import FrozenDecoder, StabilityHead, weight_digest
from scorer import train_local_heads as trainer
from test_predictor import TinyDecoder


def row(i=0, parent="p", split="train", target=0.3):
    return dict(pair_id=f"{split}-{parent}-{i}", parent_id=parent, split=split,
                family="f", component="c", reference_sequence="AC", variant_sequence="CA",
                target=target, d=-target, is_swap=True, region_indices=[0, 1], swapped_indices=[0, 1],
                restores_wild_type=True)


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
        self.orders, self.seen = {"p": [[0, 1], [1, 0]]}, []

    def predict(self, head, pairs, indices, name):
        self.seen.extend(p["split"] for p in pairs)
        if "test" in self.seen:
            raise AssertionError("Test access during fitting")
        features = torch.tensor([[[0.2, 0.4, 0.1], [0.7, 0.1, 0.2]],
                                 [[0.6, 0.3, 0.5], [0.1, 0.5, 0.9]]])
        return torch.stack([(lambda scores: scores[1] - scores[0])(
            head(features + index * 0.05, torch.ones(2, 2))) for index in indices])


def plan():
    return {**copy.deepcopy(trainer.DEFAULTS), "device": "cpu", "hidden_width": 4,
            "seeds": [137], "orders": 2, "batch_size": 2, "maximum_epochs": 4,
            "objectives": {"regression": dict(lr=0.01, weight_decay=0.01, patience=20, min_delta=0.001),
                           "ranking": dict(lr=0.01, weight_decay=0.0001, patience=20)}}


def dataset():
    return {"partitions": {split: [row(i, split=split, target=value)
                                  for i, value in enumerate((0.3, -0.1, 0.7))]
                           for split in ("train", "validation", "test")}}


class RegionAndHeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_geometry_tie_break_and_short_chain(self):
        coordinates = [[[float(i), 0., 0.] for _ in range(4)] for i in range(12)]
        changed, region = local_region(coordinates, "ACDEFGHIKLMN", "CADEFGHIKLMN")
        self.assertEqual(changed, [0, 1])
        self.assertEqual(region, list(range(10)))
        coordinates = [[[0., 0., 0.] for _ in range(4)] for _ in range(12)]
        self.assertEqual(local_region(coordinates, "ACDEFGHIKLMN", "ACDEFGHIKLNM")[1], list(range(8)) + [10, 11])
        self.assertEqual(local_region(coordinates[:2], "AC", "CA")[1], [0, 1])
        with self.assertRaisesRegex(ValueError, "exchange"):
            local_region(coordinates[:2], "AC", "DE")

    def test_mean_heads_identical_and_attention_padding_permutation(self):
        torch.manual_seed(4)
        whole = build_head("whole_chain_mean", 5, 8)
        local = build_head("local_mean", 5, 8)
        local.load_state_dict(whole.state_dict())
        x, mask = torch.randn(3, 6, 5), torch.ones(3, 6)
        self.assertTrue(torch.equal(whole(x, mask), local(x, mask)))
        self.assertEqual(set(whole.state_dict()), set(StabilityHead(5, 8).state_dict()))
        for name in HEADS:
            head = build_head(name, 5, 8)
            padded = torch.cat((x, torch.randn(3, 4, 5) * 100), dim=1)
            padded_mask = torch.cat((mask, torch.zeros(3, 4)), dim=1)
            self.assertTrue(torch.allclose(head(x, mask), head(padded, padded_mask), atol=1e-6))
            permutation = [5, 3, 1, 0, 4, 2]
            self.assertTrue(torch.allclose(head(x, mask), head(x[:, permutation], mask), atol=1e-6))

    def test_cached_region_fullchain_parity_and_pair_reversal(self):
        torch.manual_seed(7)
        extractor = FrozenDecoder(TinyDecoder())
        parents = {"p": dict(reference_sequence="ACDE", coordinates=torch.zeros(4, 4, 3).tolist())}
        orders = {"p": fixed_orders(4, 2, 137, "p")}
        pair = dict(parent_id="p", reference_sequence="ACDE", variant_sequence="CADE", region_indices=[0, 1, 2, 3])
        reverse = {**pair, "reference_sequence": pair["variant_sequence"], "variant_sequence": pair["reference_sequence"]}
        identical = {**pair, "variant_sequence": pair["reference_sequence"]}
        with tempfile.TemporaryDirectory() as temp:
            cache = FeatureCache(temp, extractor, {}, memory_entries=0)
            bank = trainer.LocalFeatureBank(cache, parents, orders, "cpu", 0.01)
            head = build_head("whole_chain_mean", extractor.width, 8)
            a = bank.predict(head, [pair], [0], "whole_chain_mean")
            b = bank.predict(head, [pair], [0], "local_mean")
            self.assertTrue(torch.equal(a, b))
            for name in HEADS:
                head = build_head(name, extractor.width, 8)
                values = bank.predict(head, [pair, reverse, identical], [0, 0, 0], name)
                self.assertAlmostEqual(values[0].item(), -values[1].item(), places=6)
                self.assertEqual(values[2].item(), 0.)
            cache.close()


class ProtocolTests(unittest.TestCase):
    def test_hierarchy_signs_ties_and_ranking_no_mae(self):
        rows = []
        for i in range(100):
            rows.append({**row(i), "q": -1., "prediction": 1.})
        rows.append({**row(0, parent="q"), "q": 1., "prediction": -1.})
        rows.append({**row(0, parent="r"), "family": "g", "component": "z", "q": 0., "prediction": 0.})
        metrics = trainer.summarize_predictions(rows, "ranking")
        self.assertEqual(metrics["family_macro_accuracy"], 0.5)
        self.assertNotIn("mae", metrics)
        regression = trainer.summarize_predictions([{**row(), "q": -0.3, "prediction": 0.3}], "regression")
        self.assertEqual(regression["mae"], 0.)
        self.assertEqual(regression["family_macro_accuracy"], 1.)

    def test_parent_balanced_sampling_and_shared_schedule(self):
        rows = [row(i, "large") for i in range(990)] + [row(i, "small") for i in range(10)]
        sampled, orders = trainer.sample_epoch(rows, "ranking", random.Random(137), 8)
        fraction = sum(r["parent_id"] == "small" for r in sampled) / len(sampled)
        self.assertTrue(0.4 < fraction < 0.6)
        other, other_orders = trainer.sample_epoch(rows, "ranking", random.Random(137), 8)
        self.assertEqual([r["pair_id"] for r in sampled], [r["pair_id"] for r in other])
        self.assertEqual(orders, other_orders)
        plain, _ = trainer.sample_epoch(rows, "regression", random.Random(137), 8)
        self.assertEqual(len({r["pair_id"] for r in plain}), len(rows))

    def test_shuffle_preserves_parent_sign_counts_and_magnitudes(self):
        rows = [row(i, parent=parent, target=(i + 0.1) * (-1 if i % 3 else 1))
                for parent in ("p", "q") for i in range(12)]
        shuffled = trainer.shuffled_training(rows, 99)
        self.assertEqual([abs(r["d"]) for r in rows], [abs(r["d"]) for r in shuffled])
        for parent in ("p", "q"):
            self.assertEqual(sum(r["d"] > 0 for r in rows if r["parent_id"] == parent),
                             sum(r["d"] > 0 for r in shuffled if r["parent_id"] == parent))
        self.assertNotEqual([r["d"] for r in rows], [r["d"] for r in shuffled])
        self.assertTrue(all(r["target"] == -r["d"] for r in shuffled))

    def test_ranking_stop_tiebreak(self):
        stopping = trainer.RankingStop(2)
        self.assertEqual(stopping.update(dict(family_macro_accuracy=.5, ranking_loss=.3), 1), (True, False))
        self.assertEqual(stopping.update(dict(family_macro_accuracy=.5, ranking_loss=.2), 2), (True, False))
        self.assertEqual(stopping.update(dict(family_macro_accuracy=.4, ranking_loss=.1), 3), (False, False))
        self.assertEqual(stopping.update(dict(family_macro_accuracy=.4, ranking_loss=.1), 4), (False, True))
        self.assertEqual(stopping.best_epoch, 2)

    def test_all24fits_and_control_gate_selection(self):
        configured = copy.deepcopy(trainer.DEFAULTS)
        self.assertEqual(len(trainer.planned_runs(configured)), 24)
        signature = {"fixture": True}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with self.assertRaisesRegex(ValueError, "All prespecified"):
                trainer.select_architectures(configured, signature, output)
            paths = [(f"{condition}/{objective}/{head}/seed-{seed}", objective)
                     for condition, objective, head, seed in trainer.planned_runs(configured)]
            paths.append(("control/ranking/whole_chain_mean/seed-137", "ranking"))
            for relative, objective in paths:
                path = output / relative
                path.mkdir(parents=True)
                (path / "head.pt").write_bytes(b"fixture")
                (path / "validation_metrics.json").write_text("{}")
                pieces = relative.split("/")
                trainer.write_json(path / "complete.json", dict(signature=signature,
                    condition="swap" if pieces[0] == "control" else pieces[0], objective=objective,
                    head=pieces[2], seed=int(pieces[3].split("-")[-1]), control=pieces[0] == "control",
                    head_sha256=sha256(path / "head.pt"), validation_sha256=sha256(path / "validation_metrics.json"),
                    validation={"mae": .5, "family_macro_accuracy": .5}))
            selected = trainer.select_architectures(configured, signature, output)
            self.assertEqual(selected["selected"], {"ranking": "whole_chain_mean", "regression": "whole_chain_mean"})
            (output / paths[0][0] / "validation_metrics.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                trainer.select_architectures(configured, signature, output)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.signature = dict(checkpoint_sha256="fixture", datasets={"swap": "fixture"})

    def test_seed_before_init_resume_and_no_test_for_both_objectives(self):
        configured = plan()
        for objective in trainer.OBJECTIVES:
            with self.subTest(objective=objective), tempfile.TemporaryDirectory() as temp:
                full, resumed = Path(temp) / "full", Path(temp) / "resume"
                backend = FixtureBackend()
                trainer.fit_one(configured, objective, "whole_chain_mean", 137, dataset(), FixtureExtractor(),
                                backend, self.signature, full)
                def interrupt(epoch):
                    if epoch == 2:
                        raise InterruptedError("fixture")
                torch.manual_seed(98765)
                with self.assertRaises(InterruptedError):
                    trainer.fit_one(configured, objective, "whole_chain_mean", 137, dataset(), FixtureExtractor(),
                                    FixtureBackend(), self.signature, resumed, epoch_callback=interrupt)
                trainer.fit_one(configured, objective, "whole_chain_mean", 137, dataset(), FixtureExtractor(),
                                FixtureBackend(), self.signature, resumed, resume=True)
                a, b = (torch.load(path / "last.pt", weights_only=True) for path in (full, resumed))
                for key in a["head_state_dict"]:
                    self.assertTrue(torch.equal(a["head_state_dict"][key], b["head_state_dict"][key]))
                    self.assertTrue(torch.equal(a["best_state"][key], b["best_state"][key]))
                self.assertEqual([h["sampling_sha256"] for h in a["history"]], [h["sampling_sha256"] for h in b["history"]])
                self.assertEqual([h["validation"] for h in a["history"]], [h["validation"] for h in b["history"]])
                self.assertNotIn("test", backend.seen)
                self.assertFalse((full / "test_metrics.json").exists())

    def test_best_validation_weights_not_last(self):
        configured = plan()
        configured["objectives"]["regression"]["patience"] = 2
        states = []
        def evaluate(head, *_args):
            states.append(copy.deepcopy(head.state_dict()))
            return dict(metrics=dict(mae=(.1, .3, .4)[len(states) - 1], family_macro_accuracy=.5), predictions=[])
        with tempfile.TemporaryDirectory() as temp, patch.object(trainer, "evaluate_head", evaluate):
            output = Path(temp) / "run"
            trainer.fit_one(configured, "regression", "whole_chain_mean", 137, dataset(), FixtureExtractor(),
                            FixtureBackend(), self.signature, output)
            bundle = torch.load(output / "head.pt", weights_only=True)
            self.assertEqual(bundle["config"]["best_epoch"], 1)
            self.assertEqual(bundle["config"]["epochs_run"], 3)
            for key in states[0]:
                self.assertTrue(torch.equal(bundle["head_state_dict"][key], states[0][key]))


if __name__ == "__main__":
    unittest.main()
