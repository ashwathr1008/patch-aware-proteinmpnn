import unittest

import torch
from torch.nn import functional as F

from scorer.frozen_local_baseline import FrozenLogLikelihood


class FrozenLikelihoodTests(unittest.TestCase):
    def test_matches_cross_entropy_and_ignores_padding(self):
        torch.manual_seed(11)
        projection = torch.nn.Linear(3, 4)
        head = FrozenLogLikelihood(projection)
        hidden = torch.randn(2, 5, 3)
        tokens = torch.tensor([[0, 2, 1, 3, 0], [2, 2, 1, 0, 0]])
        identities = F.one_hot(tokens, 4).float()
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]).float()
        features = torch.cat([hidden, identities], -1)
        loss = F.cross_entropy(projection(hidden).transpose(1, 2), tokens,
                               reduction="none")
        expected = -(loss * mask).sum(1) / mask.sum(1)
        torch.testing.assert_close(head(features, mask), expected)
        changed = features.clone()
        changed[1, 3:, :3] = 1000
        torch.testing.assert_close(head(changed, mask), expected)
        self.assertEqual(list(head.parameters()), [])

    def test_reversal_and_tie(self):
        projection = torch.nn.Linear(2, 3)
        head = FrozenLogLikelihood(projection)
        features = torch.cat([torch.randn(2, 4, 2),
                              F.one_hot(torch.tensor([[0, 1, 2, 0], [2, 1, 0, 2]]), 3)], -1)
        scores = head(features, torch.ones(2, 4))
        self.assertEqual(float(scores[0] - scores[1]), -float(scores[1] - scores[0]))
        self.assertEqual(float(scores[0] - scores[0]), 0.)
        with self.assertRaises(ValueError):
            head(features, torch.zeros(2, 4))


if __name__ == "__main__":
    unittest.main()
