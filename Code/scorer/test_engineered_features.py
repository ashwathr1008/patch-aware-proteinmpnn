"""Feature/order contracts without scientific training or downloaded weights."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from scorer.cache import FeatureCache
from scorer.data import backbone_features, fixed_orders
from scorer.engineered_features import (
    EngineeredDecoder, EngineeredFeatureBank, FrozenEngineeredFeatures)
from scorer.local_heads import HEADS, build_head
from scorer.predictor import FrozenDecoder, VOCABULARY, weight_digest
from scorer.train_family_heads import assert_frozen


class Tiny128Decoder(nn.Module):
    """Order-dependent stand-in with the production projection dimensions."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(21, 128)
        self.W_out = nn.Linear(128, 21)
        self.calls = 0
        self.latest = None

    def forward(self, X, S, mask, chain_M, residue_idx, encoding, noise,
                use_input_decoding_order, decoding_order):
        self.calls += 1
        embedded = self.embedding(S)
        rank = torch.argsort(decoding_order, dim=1)
        previous = rank[:, :, None] > rank[:, None, :]
        hidden = embedded + torch.bmm(previous.float(), embedded) / S.shape[1]
        self.latest = self.W_out(hidden).log_softmax(-1)
        return self.latest


class EngineeredFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.projection = nn.Linear(128, 21)
        self.augment = FrozenEngineeredFeatures(self.projection)
        hidden = torch.randn(2, 4, 128)
        self.tokens = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        self.vectors = torch.cat((hidden, torch.nn.functional.one_hot(self.tokens, 21).float()), -1)
        self.mask = torch.ones(2, 4)

    def test_exact_projection_channels_and_identity_retention(self):
        actual = self.augment(self.vectors, self.mask)
        expected = self.projection(self.vectors[..., :128]).log_softmax(-1)
        placed = expected.gather(-1, self.tokens.unsqueeze(-1))
        self.assertEqual(tuple(actual.shape), (2, 4, 173))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual[..., :149], self.vectors))
        self.assertTrue(torch.equal(actual[..., 149:170], expected))
        self.assertTrue(torch.equal(actual[..., 170:171], placed))
        self.assertTrue(torch.equal(actual[..., 171:172], -(expected.exp() * expected).sum(-1, keepdim=True)))
        self.assertTrue(torch.equal(actual[..., 172:173], placed - expected.max(-1, keepdim=True).values))
        self.assertTrue(torch.allclose(actual[..., 149:170].logsumexp(-1), torch.zeros(2, 4), atol=1e-6))
        self.assertTrue(bool((actual[..., 172] <= 0).all()))
        self.assertFalse(actual.requires_grad)
        self.assertEqual(list(self.augment.parameters()), [])

    def test_padding_is_zero_and_cannot_change_any_head(self):
        self.mask[:, 2:] = 0
        original = self.augment(self.vectors, self.mask)
        self.vectors[:, 2:] = float("nan")
        padded = self.augment(self.vectors, self.mask)
        self.assertTrue(torch.equal(original, padded))
        self.assertTrue(torch.equal(padded[:, 2:], torch.zeros(2, 2, 173)))
        for name in HEADS:
            head = build_head(name, 173, hidden=8, heads=4)
            self.assertTrue(torch.allclose(head(padded, self.mask), head(padded[:, :2], self.mask[:, :2]), atol=1e-6))

    def test_rejects_bad_width_dtype_mask_and_valid_values(self):
        for bad, mask, message in (
            (self.vectors[..., :148], self.mask, "149"),
            (self.vectors.half(), self.mask, "float32"),
            (self.vectors, torch.ones(2, 3), "shape"),
            (self.vectors, self.mask * .5, "binary"),
            (self.vectors, self.mask * 0, "empty"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.augment(bad, mask)
        broken = self.vectors.clone()
        broken[0, 0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.augment(broken, self.mask)
        broken = self.vectors.clone()
        broken[0, 0, 128:149] = 0
        with self.assertRaisesRegex(ValueError, "one-hot"):
            self.augment(broken, self.mask)
        broken[0, 0, 148] = 1
        with self.assertRaisesRegex(ValueError, "canonical"):
            self.augment(broken, self.mask)

    def test_projection_copied_and_bad_projection_rejected(self):
        before = self.augment(self.vectors, self.mask)
        with torch.no_grad():
            self.projection.weight.add_(3.)
        self.assertTrue(torch.equal(before, self.augment(self.vectors, self.mask)))
        for bad in (nn.Linear(128, 20), nn.Linear(127, 21), nn.Linear(128, 21, bias=False), nn.Linear(128, 21).double()):
            with self.assertRaises(ValueError):
                FrozenEngineeredFeatures(bad)

    def test_bank_preserves_pair_order_local_masks_and_cache(self):
        raw = FrozenDecoder(Tiny128Decoder())
        view = EngineeredDecoder(raw)
        self.assertEqual(view.width, 173)
        self.assertEqual(view.vocabulary, VOCABULARY)
        view.train(True)
        assert_frozen(view)
        parents = {"p": dict(reference_sequence="ACDE", coordinates=torch.zeros(4, 4, 3).tolist())}
        orders = {"p": fixed_orders(4, 2, 137, "p")}
        pair = dict(parent_id="p", reference_sequence="ACDE", variant_sequence="CADE", region_indices=[0, 2])
        reverse = {**pair, "reference_sequence": "CADE", "variant_sequence": "ACDE"}
        identical = {**pair, "variant_sequence": "ACDE"}
        before = weight_digest(raw.model)
        with tempfile.TemporaryDirectory() as folder:
            cache = FeatureCache(folder, raw, {}, memory_entries=0)
            try:
                bank = EngineeredFeatureBank(cache, parents, orders, "cpu", .01, projection=raw.model.W_out)
                for name in HEADS:
                    head = build_head(name, 173, 8)
                    values = bank.predict(head, [pair, reverse, identical, pair], [0, 0, 1, 1], name)
                    self.assertTrue(torch.allclose(values[0], -values[1], atol=1e-6))
                    self.assertEqual(values[2].item(), 0.)
                    expected = []
                    for index in (0, 1):
                        vectors, mask = view(backbone_features(parents["p"], "cpu"), ["ACDE", "CADE"], orders["p"][index])
                        self.assertTrue(torch.equal(vectors[..., 149:170], raw.model.latest))
                        if name != "whole_chain_mean":
                            vectors, mask = vectors[:, [0, 2]], mask[:, [0, 2]]
                        scores = head(vectors, mask)
                        expected.append(scores[1] - scores[0])
                    self.assertTrue(torch.allclose(values[[0, 3]], torch.stack(expected), atol=1e-6))
                    values.sum().backward()
                    self.assertTrue(any(p.grad is not None for p in head.parameters()))
                    assert_frozen(view)
                calls = raw.model.calls
                bank.predict(head, [pair, pair], [1, 0], "local_attention")
                self.assertEqual(raw.model.calls, calls)
                self.assertEqual(cache.db.execute("SELECT DISTINCT width FROM features").fetchall(), [(149,)])
            finally:
                cache.close()
        self.assertEqual(before, weight_digest(raw.model))


if __name__ == "__main__":
    unittest.main()
