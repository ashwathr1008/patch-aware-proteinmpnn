"""Boundary checks for the report's descriptive counts; standard library only."""

import unittest

from summarize_report_geometry import summarize


def pair(change, target, parent="p", family="f"):
    return {
        "median_between_variant_change": change,
        "measured_A_minus_B": target,
        "parent": parent,
        "family": family,
    }


class ReportGeometryTests(unittest.TestCase):
    def test_exact_median_ties_go_to_lower_group(self):
        result = summarize([pair(1, 0), pair(2, 0), pair(2, 0), pair(3, 0)])
        self.assertEqual(result["pooled_median_change_angstrom"], 2)
        self.assertEqual(result["pairs_exactly_at_median"], 2)
        self.assertEqual(result["lower_change_group"]["pairs"], 3)

    def test_absolute_effect_threshold_is_inclusive_and_pair_weighted(self):
        result = summarize([
            pair(1, -1, "p1", "f1"),
            pair(1, 1, "p1", "f1"),
            pair(1, 0.999999, "p2", "f2"),
            pair(1, -0.999999, "p2", "f2"),
            pair(1, 2, "p3", "f2"),
        ])["substantial_effects_in_lower_group"]
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["fraction_of_lower_group"], 3 / 5)
        self.assertEqual(result["parents"], 2)
        self.assertEqual(result["families"], 2)
        self.assertEqual(result["pair_counts_by_family"], {"f1": 2, "f2": 1})


if __name__ == "__main__":
    unittest.main()
