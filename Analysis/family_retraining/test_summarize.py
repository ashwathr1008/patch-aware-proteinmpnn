"""Small analytic fixtures for grouped metrics and leakage-sensitive coverage."""
import math
from pathlib import Path
import tempfile
import unittest

from summarize import basic_metrics, component_bootstrap, completion_gate, score, validate_predictions


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.truth = {
            "a": dict(parent_id="p1", component="f1", target=1.),
            "b": dict(parent_id="p1", component="f1", target=-1.),
            "c": dict(parent_id="p2", component="f1", target=1.),
            "d": dict(parent_id="p3", component="f2", target=1.),
        }

    def test_macro_metrics_differ_from_pair_weighting(self):
        values = dict(a=1., b=-1., c=1., d=5.)
        result, parents, families = score(self.truth, values)
        self.assertEqual(result["mae"], 1.)
        self.assertEqual(result["rmse"], 2.)
        self.assertAlmostEqual(result["parent_macro_mae"], 4 / 3)
        self.assertEqual(result["family_macro_mae"], 2.)
        self.assertEqual((len(parents), len(families)), (3, 2))

    def test_wrong_target_or_missing_pair_rejected(self):
        rows = [dict(pair_id=pid, parent_id=r["parent_id"], target=r["target"],
                     prediction=0., is_swap=True) for pid, r in self.truth.items()]
        validate_predictions(rows, self.truth)
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_predictions(rows[:-1], self.truth)
        rows[0]["target"] = 9.
        with self.assertRaisesRegex(ValueError, "target"):
            validate_predictions(rows, self.truth)

    def test_bootstrap_draws_whole_components_not_pairs(self):
        seeds = [137, 271, 409]
        predictions = {
            "swap": {s: dict(a=1., b=-1., c=1., d=5.) for s in seeds},
            "mixed": {s: dict(a=1., b=-1., c=1., d=1.) for s in seeds},
        }
        result = component_bootstrap(self.truth, predictions, seeds)
        self.assertEqual(result["difference"], 1.)
        # Resampling f1/f1 gives 0 and f2/f2 gives 4; each occurs ~25%.
        self.assertEqual(result["interval_95_percentile"], [0., 4.])
        self.assertEqual(result["components"], 2)

    def test_zero_target_exclusion_and_tie_credit(self):
        truth = {"a": dict(target=0.), "b": dict(target=2.)}
        result = basic_metrics(list(truth), truth, {"a": 0., "b": 0.})
        self.assertEqual(result["sign_accuracy"], .5)
        self.assertEqual(result["nonzero_target_count"], 1)

    def test_incomplete_training_refuses_test_inspection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "test_results.json").write_text("INVALID MUST NOT BE READ")
            with self.assertRaisesRegex(ValueError, "training_complete"):
                completion_gate(root)


if __name__ == "__main__":
    unittest.main()
