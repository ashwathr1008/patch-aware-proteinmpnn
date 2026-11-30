"""Guard against misleading cross-experiment comparisons and invented results."""
import copy
import csv
import io
import json
import unittest
from build_registry import build, validate


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs=build()
        cls.registry=json.loads(cls.outputs["registry.json"])
        cls.rows=list(csv.DictReader(io.StringIO(cls.outputs["results.csv"].decode())))

    def test_reported_results_and_plans_are_separate(self):
        self.assertEqual(len(self.rows),52)
        self.assertFalse(any(r["experiment_id"] in ("kirti_s3","kirti_s24","full_mixed_173_proposal") for r in self.rows))
        experiments={e["id"]:e for e in self.registry["experiments"]}
        self.assertEqual(experiments["full_local_extension"]["new_learned_fits"],6)
        self.assertEqual(experiments["full_local_extension"]["reused_learned_fits"],6)
        self.assertEqual(experiments["duration_check"]["new_learned_fits"],0)

    def test_uncalibrated_scores_never_receive_mae(self):
        for r in self.rows:
            if r["objective"] in ("ranking","margin_ranking","frozen_likelihood"):
                self.assertEqual(r["mae_kcal_mol"],"")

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
        self.assertEqual(kirti["evidence_status"],"aggregate_transcribed_not_raw_prediction_verified")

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
