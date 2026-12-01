"""Guard against misleading cross-experiment comparisons and invented results."""
import copy
import csv
import io
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from build_registry import ROOT, build, table_bytes, validate, verify_recomputed_point
from swap173_registry import EXPERIMENT, GROUP, PINS, SWAP173_COMMIT, verify_compatibility, verify_file, verify_pair_coverage


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs=build()
        cls.registry=json.loads(cls.outputs["registry.json"])
        cls.rows=list(csv.DictReader(io.StringIO(cls.outputs["results.csv"].decode())))

    def test_reported_results_and_plans_are_separate(self):
        self.assertEqual(len(self.rows),72)
        self.assertFalse(any(r["experiment_id"]=="full_mixed_173_proposal" for r in self.rows))
        experiments={e["id"]:e for e in self.registry["experiments"]}
        self.assertEqual(experiments["full_local_extension"]["new_learned_fits"],6)
        self.assertEqual(experiments["full_local_extension"]["reused_learned_fits"],6)
        self.assertEqual(experiments["duration_check"]["new_learned_fits"],0)
        self.assertEqual(experiments["full_mixed_173"]["new_learned_fits"],24)
        self.assertEqual(experiments[EXPERIMENT]["new_learned_fits"],12)
        self.assertEqual(experiments[EXPERIMENT]["historical_comparison_fits"],12)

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

    def test_all_68_historical_rows_are_byte_identical(self):
        old = [r for r in self.rows if r["experiment_id"] != EXPERIMENT]
        self.assertEqual(len(old), 68)
        self.assertEqual(hashlib.sha256(table_bytes(old)).hexdigest(),
                         "add7cba71c1263cb25075b291e8a8dd78893ea327164c84ff67e551c9cc632dc")

    def test_swap173_adds_only_four_new_aggregates_without_duplicate_references(self):
        new = [r for r in self.rows if r["experiment_id"] == EXPERIMENT]
        self.assertEqual(len(new), 4)
        self.assertEqual({r["objective"] for r in new}, {"ranking", "regression"})
        for r in new:
            self.assertEqual((r["comparison_group"], r["feature_width"], r["training_pairs"], r["evaluation_pairs"]),
                             (GROUP, "173", "26408", "885"))
            self.assertEqual(r["seeds"], "137;271;409")
            self.assertEqual(r["seed_aggregation"], "mean of separately computed seed metrics")
            self.assertIn("per-order", r["feature_order_convention"])
            self.assertIn("no standardization", r["feature_order_convention"])
            if r["objective"] == "ranking":
                self.assertEqual((r["mae_kcal_mol"], r["rmse_kcal_mol"]), ("", ""))
            else:
                self.assertGreater(float(r["mae_kcal_mol"]), 0)
        grouped = [r for r in self.rows if r["comparison_group"] == GROUP]
        for name in ("frozen_ProteinMPNN", "zero_ddg"):
            self.assertEqual(sum(r["model"] == name for r in grouped), 1)
        self.assertEqual(self.registry["source_revisions"]["corrected_swap173"], SWAP173_COMMIT)
        self.assertFalse(self.registry["audit_summary"]["all_experiments_standardized"])
        self.assertEqual(self.registry["audit_summary"]["latest_completed_study"], EXPERIMENT)

    def compatibility_inputs(self):
        def read(name):
            return json.loads((ROOT / name).read_bytes())
        return [read("Analysis/swap173/results_summary.json"), read("Analysis/swap173/protocol.json"),
                read("Analysis/local_heads/publication_manifest.json"),
                read("Analysis/swap173/historical_frozen_source.json"), read("Analysis/swap173/verification.json")]

    def test_same_group_requires_exact_cohort_orders_sampling_and_metric_units(self):
        mutations = [
            (lambda r: r["source_signature"]["datasets"].update(swap="different"), "cohort identity"),
            (lambda r: r["source_signature"]["plan"].update(orders=7), "order/seed/training"),
            (lambda r: r["historical_sampling_audit"].update(all_common_epoch_hashes_match=False), "sampling"),
            (lambda r: r["models"]["features173/swap/ranking/local_mean"]["aggregate"].update(mae={"mean":.2}), "uncalibrated"),
        ]
        for mutate, message in mutations:
            with self.subTest(message=message):
                args = self.compatibility_inputs()
                mutate(args[0])
                with self.assertRaisesRegex(ValueError, message):
                    verify_compatibility(*args)

    def test_tampered_publication_or_export_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "Analysis/swap173/protocol.json"
            path.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / "Analysis/swap173/protocol.json", path)
            verify_file(root, {}, "Analysis/swap173/protocol.json", PINS["protocol.json"])
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_file(root, {}, "Analysis/swap173/protocol.json", PINS["protocol.json"])
            with self.assertRaisesRegex(ValueError, "escapes"):
                verify_file(root, {}, "../outside", "unused")

    def test_changed_pair_truth_cannot_join_corrected_group(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("Analysis/local_heads/heldout_pairs.csv", "Analysis/swap173/heldout_predictions.csv"):
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            verify_pair_coverage(root)
            destination = root / "Analysis/swap173/heldout_predictions.csv"
            records = list(csv.DictReader(io.StringIO(destination.read_text(encoding="utf-8"))))
            records[0]["target"] = str(float(records[0]["target"]) + .1)
            with destination.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            with self.assertRaisesRegex(ValueError, "truth/score"):
                verify_pair_coverage(root)


if __name__=="__main__":
    unittest.main()
