"""Config, fit-grid and feature-schema corruption tests; no model imports."""
import copy
import unittest

import audit


class FeatureUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources=audit.HERE.parent/"sources"
        cls.semantics={}
        manifest=audit.load(audit.HERE/"source_extras/manifest.json")
        for row in manifest["files"]:
            cls.semantics[row["source_commit"][:7]]=audit.source_semantics((audit.ROOT/row["path"]).read_text())

    def records(self, arm):
        base=self.sources/audit.META/arm
        return audit.load(base/"summary.json"),audit.load(base/"run_record.json")

    def validate(self,arm,summary,record):
        return audit.validate_arm(arm,summary,record,self.semantics[record["driver_commit"]])

    def test_all_ten_fit_grids_and_exact_three_input_s3(self):
        reports={arm:self.validate(arm,*self.records(arm)) for arm in audit.ARMS}
        self.assertEqual(sum(r["fit_records"] for r in reports.values()),600)
        self.assertEqual(reports["s3"]["original_channel_indices"],[170,171,172])
        self.assertEqual(reports["s3"]["source_defined_feature_width"],3)
        self.assertEqual(reports["s3"]["reported_parameter_counts"]["whole_chain_mean"],[4480])
        self.assertEqual(reports["c152"]["original_channel_indices"],list(range(149))+[170,171,172])
        self.assertFalse(reports["s3"]["input_tensor_bytes_verified"])
        self.assertFalse(reports["s3"]["optimizer_execution_independently_verified"])

    def test_shared_summary_record_cannot_hide_duplicate_fit(self):
        summary,record=self.records("s3")
        summary["runs"][1]=copy.deepcopy(summary["runs"][0])
        record["runs"]=copy.deepcopy(summary["runs"])
        with self.assertRaisesRegex(ValueError,"Incomplete/duplicate fit-record grid"):
            self.validate("s3",summary,record)

    def test_parameter_count_disambiguates_three_from_152_inputs(self):
        summary,record=self.records("s3")
        summary["runs"][0]["parameters"]=14016
        record["runs"]=copy.deepcopy(summary["runs"])
        with self.assertRaisesRegex(ValueError,"Parameter count disagrees"):
            self.validate("s3",summary,record)

    def test_record_and_summary_config_must_agree(self):
        summary,record=self.records("s24")
        record["config"]["channels"]="s3"
        with self.assertRaisesRegex(ValueError,"Summary/run-record mismatch"):
            self.validate("s24",summary,record)

    def test_source_steps_distinguish_matched_and_coupled_runs(self):
        matched=self.validate("d25",*self.records("d25"))
        coupled=self.validate("d25-stepcoupled",*self.records("d25-stepcoupled"))
        self.assertEqual(matched["source_derived_steps_per_epoch"],[400])
        self.assertEqual(min(coupled["source_derived_steps_per_epoch"]),154)
        self.assertEqual(max(coupled["source_derived_steps_per_epoch"]),222)
        self.assertTrue(matched["steps_explicitly_recorded"])
        self.assertFalse(coupled["steps_explicitly_recorded"])

    def test_wrong_recorded_steps_rejected_even_when_both_files_agree(self):
        summary,record=self.records("c152")
        summary["runs"][0]["steps_per_epoch"]=399
        record["runs"]=copy.deepcopy(summary["runs"])
        with self.assertRaisesRegex(ValueError,"Recorded/source step count mismatch"):
            self.validate("c152",summary,record)

    def test_inconsistent_stop_epoch_rejected(self):
        summary,record=self.records("s3")
        summary["runs"][0]["epochs_run"]+=1
        record["runs"]=copy.deepcopy(summary["runs"])
        with self.assertRaisesRegex(ValueError,"Stopping record inconsistent"):
            self.validate("s3",summary,record)

    def test_first_149_column_comparison_is_not_tensor_verified(self):
        report=audit.derive(self.sources)
        self.assertFalse(report["extraction_provenance"]["tensor_files_or_headers_available"])
        self.assertFalse(report["extraction_provenance"]["extraction_run_records_available"])
        self.assertEqual(report["prediction_bytes_present"],["s3"])
        self.assertTrue(report["previous_eight_arm_aggregate_values_unchanged"])
        difference=next(r for r in report["step_coupling_summary_differences"]
                        if r["arm"]=="d25" and r["head"]=="local_mean")
        self.assertAlmostEqual(difference["difference"],.0218277956087621)


if __name__=="__main__":
    unittest.main()
