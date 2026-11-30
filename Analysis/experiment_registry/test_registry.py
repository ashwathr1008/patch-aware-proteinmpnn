"""Guard against misleading cross-experiment comparisons and invented results."""
import copy
import csv
import io
import json
import unittest
from build_registry import build, validate, verify_recomputed_point


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs=build()
        cls.registry=json.loads(cls.outputs["registry.json"])
        cls.rows=list(csv.DictReader(io.StringIO(cls.outputs["results.csv"].decode())))

    def test_reported_results_and_plans_are_separate(self):
        self.assertEqual(len(self.rows),68)
        self.assertFalse(any(r["experiment_id"]=="full_mixed_173_proposal" for r in self.rows))
        experiments={e["id"]:e for e in self.registry["experiments"]}
        self.assertEqual(experiments["full_local_extension"]["new_learned_fits"],6)
        self.assertEqual(experiments["full_local_extension"]["reused_learned_fits"],6)
        self.assertEqual(experiments["duration_check"]["new_learned_fits"],0)
        self.assertEqual(experiments["full_mixed_173"]["new_learned_fits"],24)

    def test_new_artifacts_upgrade_only_the_supported_claims(self):
        experiments={e["id"]:e for e in self.registry["experiments"]}
        for name,width in (("s3","3"),("s24","24")):
            rows=[r for r in self.rows if r["experiment_id"]=="kirti_"+name]
            self.assertEqual(len(rows),3)
            self.assertTrue(all(r["feature_width"]==width for r in rows))
            self.assertEqual(experiments["kirti_"+name]["published_fit_records"],72)
        self.assertEqual(experiments["kirti_s3"]["status"],"published_predictions_recomputed")
        self.assertEqual(experiments["kirti_s24"]["status"],"published_predictions_recomputed")
        self.assertEqual(sum(e.get("published_fit_records",0) for e in experiments.values()),600)
        self.assertFalse(self.registry["audit_summary"]["all_kirti_run_artifacts_verified"])
        self.assertTrue(self.registry["audit_summary"]["all_ten_cv_prediction_tables_verified"])
        mixed=[r for r in self.rows if r["comparison_group"]=="kirti_mixed_173_screened_885"]
        self.assertEqual(len(mixed),10)
        trained=[r for r in mixed if r["objective"] in ("regression","ranking")]
        self.assertEqual({r["training_pairs"] for r in trained},{"26408","111900"})
        self.assertTrue(all(r["seed_aggregation"]=="mean of separately computed seed metrics" for r in trained))

    def test_uncalibrated_scores_never_receive_mae(self):
        for r in self.rows:
            if r["objective"] in ("ranking","margin_ranking","frozen_likelihood"):
                self.assertEqual(r["mae_kcal_mol"],"")

    def test_recomputed_claim_requires_matching_metrics(self):
        published={"family_macro_accuracy":0.7,"per_domain_spearman":{"median":0.5}}
        with self.assertRaisesRegex(ValueError,"accuracy differs"):
            verify_recomputed_point(published,{"family_macro_accuracy":0.8,"median_domain_spearman":0.5})
        with self.assertRaisesRegex(ValueError,"Spearman differs"):
            verify_recomputed_point(published,{"family_macro_accuracy":0.7,"median_domain_spearman":0.6})

    def test_native_preference_is_not_labelled_stability_accuracy(self):
        native=[r for r in self.rows if r["comparison_group"]=="native_compatibility_85"]
        self.assertEqual(len(native),2)
        for r in native:
            self.assertEqual(r["accuracy"],"")
            self.assertEqual(r["mae_kcal_mol"],"")
            self.assertAlmostEqual(float(r["native_preference_fraction"]),84/85)

    def test_same_predictions_keep_distinct_cohort_and_seed_definitions(self):
        ours=[r for r in self.rows if r["model"].endswith("swap/regression/whole_chain_mean")]
        self.assertEqual({r["evaluation_pairs"] for r in ours},{"885","1500"})
        self.assertEqual(len({r["comparison_group"] for r in ours}),2)
        kirti=[r for r in self.rows if r["model"]=="b173/whole_chain_mean"][0]
        self.assertIn("before scoring",kirti["seed_aggregation"])
        self.assertEqual(kirti["evidence_status"],"all_ten_cv_prediction_tables_verified")

    def test_validation_cannot_be_reported_as_test(self):
        # Convert CSV's blank fields to None for the in-memory validator.
        r={k:(None if v=="" else v) for k,v in self.rows[-1].items()}
        r.update(comparison_group="corrected_full_1500",phase="validation_only")
        with self.assertRaisesRegex(ValueError,"Validation evidence"):
            validate([r],self.registry["experiments"])

    def test_duplicate_reused_rows_are_rejected(self):
        r=copy.deepcopy(self.rows[0])
        with self.assertRaisesRegex(ValueError,"Duplicate result"):
            validate([r,r],self.registry["experiments"])


if __name__=="__main__":
    unittest.main()
