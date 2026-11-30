"""Check the subgroup split the three-heads campaigns never emitted.

Swaps that restore a wild-type residue are ProteinMPNN's structural easy wins: its
training objective is the native sequence, so it scores them well for a reason that
has nothing to do with patch locality. An aggregate that mixes them with genuine
double mutants flatters every arm equally and hides which arm is better at the hard
cases.

`predictions.csv` already carries `restores_wild_type` per row, so the split needs no
GPU and no refitting.

The load-bearing test is `test_per_seed_and_pooled_conventions_are_both_reported`.
The published summaries average `q_learned` across seeds before scoring, which is not
the same as averaging per-seed scores and is the opposite of Ashwath's stated
convention. Reporting both is what lets the two bundles be compared at all.
"""
import csv
import io
import tempfile
import unittest
from pathlib import Path

import subgroup_endpoints as se


HEAD = "local_mean"


def row(contrast, domain, family, seed, d, q, frozen, wild=False, head=HEAD, fold=0):
    return {"contrast_id": contrast, "domain": domain, "family": family, "head": head,
            "fold": fold, "seed": seed, "d": d, "q_learned": q, "q_frozen": frozen,
            "restores_wild_type": "True" if wild else "False"}


def cohort(domains=3, per_domain=25, seeds=(7, 17, 27)):
    """Enough contrasts per domain to clear the 20-contrast Spearman floor."""
    rows = []
    for dom in range(domains):
        for i in range(per_domain):
            d = (i % 5) - 2.0 or 1.0
            wild = i % 5 == 0
            for seed in seeds:
                rows.append(row("c%d_%d" % (dom, i), "dom%d" % dom, "fam%d" % (dom % 2),
                                seed, d, d * 0.5 + 0.01 * seed, d * 0.4, wild))
    return rows


def as_csv(rows):
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


class LoadPredictions(unittest.TestCase):
    def test_round_trips_types_from_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            path.write_text(as_csv(cohort(domains=1, per_domain=21)), encoding="utf-8")
            loaded = se.load_predictions(path)
            self.assertIsInstance(loaded[0]["d"], float)
            self.assertIsInstance(loaded[0]["q_learned"], float)
            self.assertIsInstance(loaded[0]["seed"], int)
            self.assertIsInstance(loaded[0]["restores_wild_type"], bool)

    def test_a_missing_frozen_column_becomes_none(self):
        rows = cohort(domains=1, per_domain=21)
        for r in rows:
            r["q_frozen"] = ""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            path.write_text(as_csv(rows), encoding="utf-8")
            self.assertIsNone(se.load_predictions(path)[0]["q_frozen"])


class Subgroups(unittest.TestCase):
    def setUp(self):
        self.metrics = se.subgroup_metrics(cohort(), [HEAD], draws=50, seed=7)

    def test_subgroups_partition_the_cohort(self):
        block = self.metrics["heads"][HEAD]
        self.assertEqual(
            block["restores_wild_type"]["contrasts"] + block["genuine_double"]["contrasts"],
            block["all"]["contrasts"])

    def test_contrast_counts_are_deduplicated_across_seeds(self):
        # 3 domains x 25 contrasts, scored under 3 seeds, is 75 contrasts not 225.
        self.assertEqual(self.metrics["heads"][HEAD]["all"]["contrasts"], 75)

    def test_per_seed_and_pooled_conventions_are_both_reported(self):
        block = self.metrics["heads"][HEAD]["all"]
        self.assertIn("pooled", block)
        self.assertIn("per_seed", block)
        self.assertIn("family_macro_accuracy", block["pooled"])
        self.assertEqual(len(block["per_seed"]["family_macro_accuracy_by_seed"]), 3)

    def test_per_seed_mean_is_the_mean_of_the_per_seed_values(self):
        per_seed = self.metrics["heads"][HEAD]["all"]["per_seed"]
        values = list(per_seed["family_macro_accuracy_by_seed"].values())
        self.assertAlmostEqual(per_seed["family_macro_accuracy_mean"],
                               sum(values) / len(values), places=12)

    def test_frozen_is_reported_once_per_subgroup(self):
        self.assertIn("frozen", self.metrics["heads"][HEAD]["all"])

    def test_a_subgroup_with_too_few_contrasts_reports_no_median(self):
        rows = cohort(domains=1, per_domain=21, seeds=(7,))
        for r in rows:
            r["restores_wild_type"] = "False"
        metrics = se.subgroup_metrics(rows, [HEAD], draws=10, seed=7)
        wild = metrics["heads"][HEAD]["restores_wild_type"]
        self.assertEqual(wild["contrasts"], 0)
        self.assertIsNone(wild["pooled"]["per_domain_spearman"]["median"])

    def test_unknown_head_raises(self):
        with self.assertRaises(ValueError):
            se.subgroup_metrics(cohort(), ["no_such_head"], draws=10, seed=7)

    def test_comparisons_against_frozen_are_emitted_per_subgroup(self):
        labels = [c["contrast"] for c in self.metrics["comparisons"]]
        self.assertIn("local_mean vs frozen [all]", labels)
        self.assertIn("local_mean vs frozen [genuine_double]", labels)


class WildFlag(unittest.TestCase):
    def test_the_string_false_is_not_truthy(self):
        self.assertFalse(se.wild_flag("False"))
        self.assertTrue(se.wild_flag("True"))
        self.assertFalse(se.wild_flag(False))

    def test_an_unrecognised_value_raises_rather_than_guessing(self):
        for value in ("", "0", "yes", None, 1):
            with self.assertRaises(ValueError):
                se.wild_flag(value)

    def test_a_raw_csv_row_splits_the_same_way_as_a_parsed_one(self):
        raw = cohort(domains=2, per_domain=25, seeds=(7,))
        parsed = [dict(r, restores_wild_type=se.wild_flag(r["restores_wild_type"]))
                  for r in raw]
        a = se.subgroup_metrics(raw, [HEAD], draws=10, seed=7)["heads"][HEAD]
        b = se.subgroup_metrics(parsed, [HEAD], draws=10, seed=7)["heads"][HEAD]
        for subgroup in se.SUBGROUPS:
            self.assertEqual(a[subgroup]["contrasts"], b[subgroup]["contrasts"])


class LocalityContrast(unittest.TestCase):
    def test_locality_contrast_is_emitted_when_both_heads_are_present(self):
        rows = cohort() + [dict(r, head="whole_chain_mean", q_learned=r["q_learned"] * 0.9)
                           for r in cohort()]
        metrics = se.subgroup_metrics(rows, ["local_mean", "whole_chain_mean"],
                                      draws=50, seed=7)
        labels = [c["contrast"] for c in metrics["comparisons"]]
        self.assertIn("local_mean vs whole_chain_mean [all]", labels)
        self.assertIn("local_mean vs whole_chain_mean [genuine_double]", labels)


class LoadPredictionsCoercion(unittest.TestCase):
    """load_predictions must go through wild_flag, not an inline comparison.

    A predictions.csv round-tripped through pandas or Excel renders the column as
    1/0, and a stray leading space is equally plausible. An inline
    `str(v).lower() == "true"` maps both to False, which puts the whole cohort in
    genuine_double, empties the WT subgroup, and writes a subgroups.json whose
    numbers look entirely reasonable.
    """

    def _write(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "predictions.csv"
        path.write_text(as_csv(rows), encoding="utf-8")
        return path

    def test_numeric_booleans_raise_rather_than_defaulting_to_genuine_double(self):
        rows = cohort(domains=1, per_domain=21, seeds=(7,))
        for r in rows:
            r["restores_wild_type"] = "1" if r["restores_wild_type"] == "True" else "0"
        with self.assertRaises(ValueError):
            se.load_predictions(self._write(rows))

    def test_surrounding_whitespace_is_tolerated_consistently(self):
        rows = cohort(domains=1, per_domain=21, seeds=(7,))
        expected = sum(1 for r in rows if r["restores_wild_type"] == "True")
        for r in rows:
            r["restores_wild_type"] = " %s " % r["restores_wild_type"]
        loaded = se.load_predictions(self._write(rows))
        self.assertEqual(sum(1 for r in loaded if r["restores_wild_type"]), expected)

    def test_an_empty_cell_raises(self):
        rows = cohort(domains=1, per_domain=21, seeds=(7,))
        for r in rows:
            r["restores_wild_type"] = ""
        with self.assertRaises(ValueError):
            se.load_predictions(self._write(rows))

    def test_the_wt_subgroup_is_not_silently_emptied(self):
        rows = cohort(domains=2, per_domain=25, seeds=(7,))
        loaded = se.load_predictions(self._write(rows))
        metrics = se.subgroup_metrics(loaded, [HEAD], draws=10, seed=7)
        block = metrics["heads"][HEAD]
        self.assertGreater(block["restores_wild_type"]["contrasts"], 0)
        self.assertNotEqual(block["genuine_double"]["contrasts"], block["all"]["contrasts"])


class BlockShape(unittest.TestCase):
    """An empty subgroup must have the same shape as a populated one."""

    def setUp(self):
        rows = cohort(domains=2, per_domain=25, seeds=(7, 17))
        for r in rows:
            r["restores_wild_type"] = "False"
        self.metrics = se.subgroup_metrics(rows, [HEAD], draws=10, seed=7)
        self.block = self.metrics["heads"][HEAD]

    def test_the_empty_subgroup_is_actually_empty(self):
        self.assertEqual(self.block["restores_wild_type"]["contrasts"], 0)

    def test_empty_and_populated_blocks_carry_the_same_keys(self):
        self.assertEqual(sorted(self.block["restores_wild_type"]),
                         sorted(k for k in self.block["genuine_double"]
                                if k != "frozen"))

    def test_domains_and_families_are_present_and_zero(self):
        empty = self.block["restores_wild_type"]
        self.assertEqual(empty["domains"], 0)
        self.assertEqual(empty["families"], 0)

    def test_standard_deviations_keep_one_type_across_both_paths(self):
        empty = self.block["restores_wild_type"]["per_seed"]
        full = self.block["genuine_double"]["per_seed"]
        self.assertIsInstance(full["family_macro_accuracy_sd"], float)
        self.assertIsInstance(empty["family_macro_accuracy_sd"], float)

    def test_frozen_is_gated_the_same_way_in_both_paths(self):
        self.assertNotIn("frozen", self.block["restores_wild_type"])
        self.assertIn("frozen", self.block["genuine_double"])

    def test_wild_type_gap_is_none_rather_than_zero_when_a_subgroup_is_empty(self):
        self.assertIsNone(se.wild_type_gap(self.metrics, HEAD)["pooled"])


if __name__ == "__main__":
    unittest.main()
