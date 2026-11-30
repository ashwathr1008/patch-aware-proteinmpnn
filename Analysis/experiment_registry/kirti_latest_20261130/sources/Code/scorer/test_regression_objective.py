"""The regression arm differs from ranking in five ways, and each one can fail silently.

Swapping the loss is the obvious change and the least likely to go wrong. The ones that
produce plausible numbers while being wrong are the other four: sampling without
replacement instead of drawing with it, the patience clock that restarts only on a real
gain, the MAE endpoint's sign convention, and the fact that a saved checkpoint and a reset
patience counter are no longer the same event.

The last of those is the subtle one. For ranking, every improvement both saves and resets.
For regression the spec saves on any strictly lower validation MAE but restarts patience
only when MAE falls more than 0.001 kcal/mol below the MAE at the last reset. Collapsing
them lets a run drift on improvements of 1e-9, which is exactly the kind of defect that
shows up as "it trained longer than it should have" and nothing else.
"""
import random
import unittest

import train_three_heads as t3


class Args:
    """Just the fields the sampler and selection read."""

    def __init__(self, objective="regression", batch_size=4, patience=8, max_steps=400):
        self.objective = objective
        self.batch_size = batch_size
        self.patience = patience
        self.max_steps = max_steps


def rows(count=10, domains=("a", "b")):
    return [{"contrast_id": "c%d" % i, "domain": domains[i % len(domains)],
             "family": "f%d" % (i % 2), "d": float(i + 1) - count / 2.0}
            for i in range(count)]


class PairMae(unittest.TestCase):
    def test_error_is_measured_against_d(self):
        data = [{"d": 1.0}, {"d": -2.0}, {"d": 0.5}]
        self.assertAlmostEqual(t3.pair_mae(data, [1.0, -2.0, 0.5]), 0.0)
        self.assertAlmostEqual(t3.pair_mae(data, [0.0, 0.0, 0.0]), (1.0 + 2.0 + 0.5) / 3)

    def test_the_sign_convention_is_symmetric(self):
        """|q - d| equals |(-q) - ddg| because d = -ddg; the published prediction is -q."""
        data = [{"d": -1.5}, {"d": 2.0}]
        q = [-1.2, 1.4]
        direct = t3.pair_mae(data, q)
        as_ddg = sum(abs((-value) - (-row["d"])) for row, value in zip(data, q)) / len(data)
        self.assertAlmostEqual(direct, as_ddg)

    def test_the_zero_predictor_is_the_mean_absolute_effect(self):
        data = [{"d": 1.0}, {"d": -3.0}]
        self.assertAlmostEqual(t3.zero_predictor_mae(data), 2.0)

    def test_a_perfect_head_beats_the_zero_predictor(self):
        data = rows(6)
        perfect = [r["d"] for r in data]
        self.assertLess(t3.pair_mae(data, perfect), t3.zero_predictor_mae(data))


class RegressionCheckpointing(unittest.TestCase):
    def setUp(self):
        self.selection = t3.RegressionSelection()

    def step(self, mae):
        measured = {"val_mae": mae, "val_family_macro_accuracy": 0.5,
                    "val_ranking_loss": None}
        if not self.selection.improved(measured):
            return "ignored"
        return "reset" if self.selection.accept(measured) else "saved"

    def test_the_first_evaluation_saves_and_resets(self):
        self.assertEqual(self.step(1.0), "reset")

    def test_a_tiny_improvement_saves_without_resetting_patience(self):
        self.step(1.0)
        self.assertEqual(self.step(0.9995), "saved")

    def test_a_real_improvement_resets_patience(self):
        self.step(1.0)
        self.assertEqual(self.step(0.9), "reset")

    def test_improvements_accumulate_against_the_reset_reference_not_the_best(self):
        """Three 0.0006 gains total 0.0018, which must eventually cross the threshold.

        Comparing against the best-so-far instead of the reset reference would reset on
        none of them and stop the run early; comparing wrongly the other way would reset on
        all three and let it run forever.
        """
        self.assertEqual(self.step(1.0), "reset")       # reference = 1.0
        self.assertEqual(self.step(0.9994), "saved")    # 0.0006 < 0.001
        self.assertEqual(self.step(0.9988), "reset")    # 0.0012 below reference
        self.assertEqual(self.step(0.9982), "saved")    # 0.0006 below new reference

    def test_a_worse_evaluation_is_ignored(self):
        self.step(1.0)
        self.assertEqual(self.step(1.2), "ignored")

    def test_an_equal_evaluation_is_ignored(self):
        self.step(1.0)
        self.assertEqual(self.step(1.0), "ignored")


class RankingCheckpointing(unittest.TestCase):
    """Ranking keeps the old behaviour: every save also resets."""

    def test_an_accuracy_gain_saves_and_resets(self):
        selection = t3.RankingSelection()
        data = rows(8)
        measured = selection.measure(data, [r["d"] for r in data])
        self.assertTrue(selection.improved(measured))
        self.assertTrue(selection.accept(measured))

    def test_a_tie_is_broken_by_the_hinge_loss(self):
        selection = t3.RankingSelection()
        data = rows(8)
        strong = selection.measure(data, [3.0 * r["d"] for r in data])
        selection.accept(strong)
        weak = dict(strong, val_ranking_loss=strong["val_ranking_loss"] + 1.0)
        self.assertFalse(selection.improved(weak))
        better = dict(strong, val_ranking_loss=strong["val_ranking_loss"] - 1.0)
        self.assertTrue(selection.improved(better))

    def test_measure_reports_mae_as_well(self):
        selection = t3.RankingSelection()
        data = rows(8)
        self.assertIn("val_mae", selection.measure(data, [r["d"] for r in data]))


class Sampling(unittest.TestCase):
    def test_regression_covers_every_pair_before_repeating_any(self):
        data = rows(12)
        draw = t3.make_sampler(data, Args(batch_size=4), random.Random(7))
        seen = [i for _ in range(3) for i in draw()]      # exactly one pass
        self.assertEqual(sorted(seen), list(range(12)))

    def test_regression_reshuffles_rather_than_stopping(self):
        data = rows(12)
        draw = t3.make_sampler(data, Args(batch_size=4), random.Random(7))
        taken = [i for _ in range(6) for i in draw()]     # two passes
        self.assertEqual(sorted(taken), sorted(list(range(12)) * 2))

    def test_the_regression_cursor_survives_a_partial_pass(self):
        """A batch that straddles the end of a pass must not drop or duplicate rows."""
        data = rows(10)
        draw = t3.make_sampler(data, Args(batch_size=4), random.Random(3))
        taken = [i for _ in range(5) for i in draw()]     # 20 draws over 10 rows
        self.assertEqual(sorted(taken), sorted(list(range(10)) * 2))

    def test_regression_order_is_deterministic_for_a_seed(self):
        data = rows(12)
        first = [i for _ in range(5)
                 for i in t3.make_sampler(data, Args(), random.Random(11))()]
        second = [i for _ in range(5)
                  for i in t3.make_sampler(data, Args(), random.Random(11))()]
        self.assertEqual(first, second)

    def test_ranking_draws_with_replacement(self):
        """Over many draws from two domains, repeats must appear."""
        data = rows(12)
        draw = t3.make_sampler(data, Args(objective="ranking", batch_size=8),
                               random.Random(5))
        taken = [i for _ in range(20) for i in draw()]
        self.assertGreater(len(taken), len(set(taken)))

    def test_ranking_balances_domains_rather_than_rows(self):
        """One huge domain and one tiny one should still be drawn about equally."""
        data = ([{"contrast_id": "x%d" % i, "domain": "big", "family": "f", "d": 1.0}
                 for i in range(100)]
                + [{"contrast_id": "y", "domain": "small", "family": "f", "d": 1.0}])
        draw = t3.make_sampler(data, Args(objective="ranking", batch_size=64),
                               random.Random(5))
        taken = [i for _ in range(20) for i in draw()]
        small = sum(1 for i in taken if data[i]["domain"] == "small")
        self.assertGreater(small / len(taken), 0.4)

    def test_the_two_objectives_do_not_share_a_scheme(self):
        data = rows(12)
        a = [i for _ in range(3)
             for i in t3.make_sampler(data, Args(), random.Random(9))()]
        b = [i for _ in range(3)
             for i in t3.make_sampler(data, Args(objective="ranking"),
                                      random.Random(9))()]
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
