import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a


class AuditTests(unittest.TestCase):
    def fixture(self):
        truth = {str(i): dict(pair_id=str(i), parent_id="p" + str(i), hssp_family="f" + str(i),
                             component="c" + str(i), target=t, restores_wild_type="False")
                 for i, t in enumerate([1., -2., 0.])}
        rows = [dict(contrast_id=pid, domain=t["parent_id"], family=t["hssp_family"], head="h", seed=str(seed),
                     fold="0", d=str(-t["target"]), q_learned=str(-t["target"]), q_frozen="0", restores_wild_type="False")
                for seed in [1, 2, 3] for pid, t in truth.items()]
        return truth, rows

    def test_orientation_tie_zero(self):
        truth, rows = self.fixture()
        predictions, frozen, count = a.canonical_rows(rows, truth, [1, 2, 3], ["h"])
        self.assertEqual(count, 9)
        self.assertEqual(a.m.score(truth, predictions["h", 1], True)[0]["mae"], 0)
        self.assertEqual(a.m.score(truth, frozen)[0]["parent_then_family_accuracy"], .5)
        self.assertEqual(a.m.score(truth, frozen)[0]["zero_target_exclusions"], 1)

    def test_coverage_and_truth_fail_closed(self):
        truth, rows = self.fixture()
        bad = copy.deepcopy(rows); bad[0]["d"] = "1"
        bad_frozen = copy.deepcopy(rows); bad_frozen[3]["q_frozen"] = "1"
        for altered in [rows[:-1], rows + [rows[0]], bad, bad_frozen]:
            with self.assertRaises(ValueError):
                a.canonical_rows(altered, truth, [1, 2, 3], ["h"])

    def test_mean_seed_not_ensemble(self):
        truth = {"p": dict(pair_id="p", parent_id="p", hssp_family="f", component="c", target=1)}
        predictions = [{"p": v} for v in [10., -1., -1.]]
        means = a.m.aggregate_seed_metrics([a.m.score(truth, p)[0] for p in predictions])
        self.assertAlmostEqual(means["parent_then_family_accuracy"]["mean"], 1 / 3)
        self.assertEqual(a.m.score(truth, a.ensemble(predictions))[0]["parent_then_family_accuracy"], 1)

    def test_nested_weighting_and_paired_bootstrap(self):
        truth = a.m.validate_truth([dict(pair_id=str(i), parent_id=p, hssp_family=f, component=c, target=1.)
                                   for i, (p, f, c) in enumerate([("p", "f", "c"), ("p", "f", "c"),
                                                                 ("q", "f", "c"), ("r", "g", "d")])])
        left = {s: dict(zip(truth, [1., 1., -1., -1.])) for s in a.SEEDS}
        right = {s: dict.fromkeys(truth, 0.) for s in a.SEEDS}
        result = a.m.paired_bootstrap(truth, left, right, a.SEEDS, "accuracy", 1000, 137)
        self.assertAlmostEqual(result["difference"], -.25)  # raw pair weighting would be zero
        same = a.m.paired_bootstrap(truth, left, left, a.SEEDS, "mae", 1000, 137)
        self.assertEqual(same["interval_95_percentile"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
