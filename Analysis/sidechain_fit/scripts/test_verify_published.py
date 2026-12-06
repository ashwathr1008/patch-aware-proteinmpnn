"""Check weighting, ties, and the direct-RMSD threshold in the downstream verifier."""

import unittest

from verify_published import endpoint, subsets


def row(parent, family, prediction=1, rmsd=0.5):
    return {"parent": parent, "family": family, "prediction": prediction, "target": 1,
            "zero_zero_all_seeds": False, "median_direct_patch_rmsd_AB": rmsd,
            "max_direct_patch_rmsd_AB": rmsd, "median_parent_patch_rmsd_A": 0.1,
            "median_parent_patch_rmsd_B": 0.1, "consistent_nonzero_clash_sign": True}


class PublishedVerificationTests(unittest.TestCase):
    def test_parent_then_family_weighting_and_ties(self):
        rows = [row("p1", "f1")] * 10 + [row("p2", "f1", -1), row("p3", "f2", 0)]
        result = endpoint(rows, "prediction", "target", draws=20)
        self.assertEqual(result["family_balanced_concordance"], 0.5)
        self.assertEqual(result["raw_counts"]["predicted_ties"], 1)
        self.assertEqual(result["raw_counts"]["non_tie_agreements"], 10)
        self.assertEqual(result["interval_95_percent"], [50, 50])

    def test_direct_rmsd_cutoff_is_inclusive_not_parent_relative(self):
        rows = [row("p1", "f1", rmsd=0.5), row("p2", "f1", rmsd=0.500001)]
        for p in rows:
            p["median_parent_relative_patch_difference"] = 0
        groups = subsets(rows)
        self.assertEqual(groups["primary_similar_backbone_0.5A"], rows[:1])
        self.assertEqual(groups["complementary_above_0.5A"], rows[1:])


if __name__ == "__main__":
    unittest.main()
