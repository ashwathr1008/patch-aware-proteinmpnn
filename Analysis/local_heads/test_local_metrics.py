import unittest

from local_metrics import (aggregate_seed_metrics, correctness, paired_bootstrap,
                           preference, score, spearman, validate_predictions, validate_truth)


class LocalMetricTests(unittest.TestCase):
    def test_sign_ties_and_exact_zero_target(self):
        self.assertEqual(preference(1), "reference_A")
        self.assertEqual(preference(-1), "variant_B")
        self.assertEqual(correctness(1e-8, -2), .5)
        self.assertEqual(correctness(-1, -2), 1.)
        self.assertEqual(correctness(1, -2), 0.)
        self.assertIsNone(correctness(10, 0))

    def test_nested_parent_family_weighting(self):
        truth = {str(i): dict(parent_id="large", hssp_family="f1", component="c1", target=1.) for i in range(9)}
        truth.update(small=dict(parent_id="small", hssp_family="f1", component="c1", target=1.),
                     last=dict(parent_id="last", hssp_family="f2", component="c2", target=1.))
        predictions = {pid: 1. for pid in truth}
        predictions["small"] = -1.
        metrics, _, _ = score(truth, predictions)
        self.assertEqual(metrics["parent_then_family_accuracy"], .75)
        self.assertAlmostEqual(metrics["pair_weighted_accuracy_diagnostic"], 10 / 11)
        self.assertNotIn("mae", metrics)

    def test_multiple_families_inside_component_are_retained(self):
        truth = {name: dict(parent_id=name, hssp_family=name, component="c1" if name != "f3" else "c2", target=1.)
                 for name in ("f1", "f2", "f3")}
        seeds = [7, 17, 27]
        left = {s: dict(f1=1., f2=1., f3=-1.) for s in seeds}
        right = {s: dict(f1=-1., f2=-1., f3=-1.) for s in seeds}
        result = paired_bootstrap(truth, left, right, seeds)
        self.assertAlmostEqual(result["difference"], 2 / 3)  # not .5 from equally weighting components
        self.assertEqual(result["interval_95_percentile"], [0., 1.])
        self.assertEqual((result["corrected_components"], result["nested_units"]), (2, 3))

    def test_seed_accuracy_not_accuracy_of_average_prediction(self):
        truth = {"p": dict(parent_id="p", hssp_family="f", component="c", target=1.)}
        metrics = [score(truth, {"p": q})[0] for q in (100., -1., -1.)]
        self.assertAlmostEqual(aggregate_seed_metrics(metrics)["parent_then_family_accuracy"]["mean"], 1 / 3)

    def test_spearman_twenty_and_exact_ties(self):
        self.assertIsNone(spearman(list(range(19)), list(range(19)))[0])
        self.assertEqual(spearman(list(range(20)), list(range(20))), (1., []))
        self.assertEqual(spearman([1., 1., 2., 3.] * 5, [2., 2., 4., 6.] * 5), (1., []))
        self.assertIn("constant_predictions", spearman(list(range(20)), [1.] * 20)[1])

    def test_wrong_target_and_grouping_rejected(self):
        rows = [dict(pair_id="p", parent_id="parent", hssp_family="family", component="component", target=1.)]
        truth = validate_truth(rows)
        with self.assertRaisesRegex(ValueError, "experimental target"):
            validate_predictions([dict(rows[0], target=-1., prediction=2.)], truth)
        with self.assertRaisesRegex(ValueError, "HSSP family"):
            validate_truth(rows + [dict(rows[0], pair_id="other", parent_id="other", component="other")])


if __name__ == "__main__":
    unittest.main()
