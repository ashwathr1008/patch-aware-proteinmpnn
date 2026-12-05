import csv
import gzip
from pathlib import Path
import tempfile
import unittest

import analyze_s3 as audit


class S3MetricTests(unittest.TestCase):
    def fixture(self):
        return [dict(contrast_id="pair", domain="domain", family="family", head=head, fold=0, seed=seed,
            d=1., q_learned=1., q_frozen=1., restores_wild_type="False") for head in audit.HEADS for seed in audit.SEEDS]

    def load_fixture(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"predictions.csv.gz"
            with gzip.open(path, "wt", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            return audit.load_predictions(path, enforce_counts=False)

    def test_duplicate_missing_seed_and_changed_truth_rejected(self):
        good = self.fixture()
        self.assertEqual(self.load_fixture(good)[2]["rows"], 9)
        for rows in (good+[good[0]], good[:-1]):
            with self.assertRaisesRegex(ValueError, "duplicate|coverage"):
                self.load_fixture(rows)
        changed = [dict(row) for row in good]
        changed[-1]["d"] = -1.
        with self.assertRaisesRegex(ValueError, "target"):
            self.load_fixture(changed)

    def test_orientation_ties_and_zero_labels(self):
        self.assertEqual(audit.correctness(2., 1.), audit.correctness(-2., -1.))
        self.assertEqual(audit.correctness(0., -1.), .5)
        self.assertEqual(audit.correctness(1e-8, 1.), .5)
        with self.assertRaisesRegex(ValueError, "Zero"):
            audit.correctness(1., 0.)

    def test_spearman_ties_and_eligibility(self):
        values = [1.]*10+[2.]*10
        self.assertAlmostEqual(audit.spearman(values, values)[0], 1.)
        self.assertAlmostEqual(audit.spearman(values, list(reversed(values)))[0], -1.)
        self.assertEqual(audit.spearman(values[:19], values[:19]), (None, "fewer_than_20"))
        self.assertEqual(audit.spearman(values, [1.]*20), (None, "constant"))

    def test_bootstrap_matches_nested_accuracy_and_spearman_statistic(self):
        truth = {str(i): dict(domain="large", family="f", fold=0, d=float(i+1)) for i in range(20)}
        truth["small"] = dict(domain="small", family="f", fold=0, d=1.)
        left = {cid: row["d"] for cid, row in truth.items()}; left["small"] = -1.
        right = {cid: -value for cid, value in left.items()}
        _, ld, lf = audit.metrics(truth, left)
        _, rd, rf = audit.metrics(truth, right)
        result = audit.paired(ld, lf, rd, rf, {"f": "f"}, draws=50)
        self.assertEqual(result["accuracy"]["point"], 0.)
        self.assertEqual(result["accuracy"]["interval_95"], [0., 0.])
        self.assertAlmostEqual(lf["f"]["pair_weighted_accuracy"]-rf["f"]["pair_weighted_accuracy"], 19/21)
        self.assertEqual(result["spearman"]["point"], 2.)
        self.assertEqual(result["spearman"]["interval_95"], [2., 2.])
        self.assertEqual(result["spearman"]["excluded_domains"], ["small"])

    def test_component_draw_keeps_linked_families_together(self):
        mapping = {"a": "linked", "b": "linked", "c": "other"}
        for draw in audit.draws_for(mapping, 100, 137):
            self.assertEqual(draw.count("a"), draw.count("b"))

    def test_difference_of_medians_is_not_median_paired_difference(self):
        left = {str(i): dict(family="f", spearman=x) for i, x in enumerate((0., .9, 1.))}
        right = {str(i): dict(family="f", spearman=x) for i, x in enumerate((0., .8, -1.))}
        families = {"f": dict(accuracy=.5)}
        result = audit.paired(left, families, right, families, {"f": "f"}, draws=20)["spearman"]
        self.assertAlmostEqual(result["point"], .9)
        self.assertAlmostEqual(result["median_paired_domain_difference"], .1)
        self.assertEqual(result["interval_95"], [.9, .9])


if __name__ == "__main__":
    unittest.main()
