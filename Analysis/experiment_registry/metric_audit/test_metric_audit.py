"""Small mathematical checks against the pinned, reviewed legacy metric functions."""
import json
import unittest

import audit


class MetricAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = audit.source_texts()
        cls.examples = audit.counterexamples(cls.texts["train_patch_head.py"])

    def test_accuracy_interval_cannot_be_spearman_interval(self):
        case = self.examples["accuracy_is_not_spearman"]
        self.assertEqual(case["model_a_accuracy"], 1)
        self.assertEqual(case["model_b_accuracy"], 1)
        self.assertEqual(case["legacy_accuracy_bootstrap"]["ci95"], [0, 0])
        self.assertEqual(case["difference_in_spearman"], -2)

    def test_unequal_domains_change_bootstrap_estimand(self):
        case = self.examples["unequal_domain_weighting"]
        self.assertEqual(case["parent_then_family_accuracy_difference"], 0)
        self.assertAlmostEqual(case["legacy_accuracy_bootstrap"]["observed_mean_difference"], .8)
        self.assertEqual(case["legacy_accuracy_bootstrap"]["ci95"], [.8, .8])

    def test_seed_score_pooling_differs_from_metric_average(self):
        case = self.examples["seed_pooling_is_not_seed_metric_average"]
        self.assertEqual(case["accuracy_of_mean_score"], 1)
        self.assertEqual(case["mean_per_seed_accuracy"], 1/3)

    def test_relabeling_preserves_every_original_interval(self):
        source = json.loads(self.texts["endpoints.json"])
        rows = audit.relabel(source)
        self.assertEqual(len(rows), len(source["within_arm"])+len(source["cross_arm"]))
        for row in rows:
            _, section, index = row["source_pointer"].split("/")
            self.assertEqual(row["original_family_bootstrap"], source[section][int(index)]["family_bootstrap"])
            self.assertIsNone(row["spearman"]["family_cluster_interval"])
            self.assertIsNone(row["corrected_parent_then_family_accuracy_interval"])


if __name__ == "__main__":
    unittest.main()
