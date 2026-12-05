import copy
import unittest

import analyze


class NativePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = analyze.load_inputs()

    def test_zero_and_near_zero_prediction_ties(self):
        self.assertEqual([analyze.preference(x) for x in (0, 1e-8, -1e-8, 2e-8, -2e-8)], [.5, .5, .5, 1, 0])

    def test_duplicate_or_missing_order_is_rejected(self):
        for raw in (self.data["raw"]+[self.data["raw"][0]], self.data["raw"][:-1]):
            with self.assertRaisesRegex(ValueError, "Duplicate|coverage"):
                analyze.validate(raw, self.data["pairs"], self.data["decomposition"])

    def test_duplicate_pair_and_broken_decomposition_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze.validate(self.data["raw"], self.data["pairs"]+[self.data["pairs"][0]], self.data["decomposition"])
        for field in ("delta_joint_total", "outside_patch_fo_gap"):
            changed = copy.deepcopy(self.data["decomposition"])
            changed[0][field] = str(float(changed[0][field])+.01)
            with self.assertRaisesRegex(ValueError, "zero invariant"):
                analyze.validate(self.data["raw"], self.data["pairs"], changed)

    def test_pair_weighted_and_equal_domain_estimands_differ(self):
        rows = [dict(pairs=9, value=1.), dict(pairs=1, value=0.)]
        self.assertEqual(analyze.estimate(rows, "value", "pair_weighted"), .9)
        self.assertEqual(analyze.estimate(rows, "value", "equal_domain"), .5)
        # An intact-domain draw repeats all nine pairs, not an individual pair.
        self.assertEqual(analyze.estimate([rows[0], rows[0]], "value", "pair_weighted"), 1.)


if __name__ == "__main__":
    unittest.main()
