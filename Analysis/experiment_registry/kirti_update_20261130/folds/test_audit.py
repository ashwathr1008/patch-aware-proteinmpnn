import copy
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import audit


def fixture():
    membership = {"domain%d" % i: "family%d" % i for i in range(8)}
    assignment = audit.prior.buckets(membership.values())
    config = {"folds": 8, "fold_seed": 7, "heads": "mean,attention", "seeds": "7,17", "train_fraction": 1.0}
    record = {"config": config, "cohort_contrasts": 8, "driver_commit": "example",
              "fold_assignment_verified": True, "input_sha256": {}, "folds_observed": list(range(8)),
              "fold_assignment": {str(i): {"test": sorted(f for f, b in assignment.items() if b == i),
                                          "validation": sorted(f for f, b in assignment.items() if b == (i + 1) % 8)}
                                  for i in range(8)}}
    predictions, fits = [], []
    for head in ("mean", "attention"):
        for seed in (7, 17):
            for domain, family in membership.items():
                fold = assignment[family]
                predictions.append({"contrast_id": domain + ":1:2:AC", "domain": domain, "family": family,
                                    "head": head, "seed": seed, "fold": fold,
                                    "d": 1, "q_frozen": 0.2, "q_learned": 0.3, "restores_wild_type": "False"})
                fits.append({"head": head, "seed": seed, "fold": fold, "test": 1, "train": 6,
                             "test_families": 1, "train_fraction": 1.0})
    record["runs"] = fits
    summary = {"config": copy.deepcopy(config), "runs": copy.deepcopy(fits), "contrasts": 8,
               "domains": 8, "families": 8}
    return membership, assignment, record, summary, predictions


def write_predictions(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class UpdateAuditTests(unittest.TestCase):
    def check_predictions(self, rows, record, membership):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv.gz"
            write_predictions(path, rows)
            return audit.prediction_audit(path, record, membership)[0]

    def test_complete_saved_assignment_passes_without_certifying_execution(self):
        membership, assignment, record, summary, rows = fixture()
        result = self.check_predictions(rows, record, membership)
        self.assertTrue(result["saved_prediction_assignment_verified"])
        self.assertEqual(result["rows"], 32)
        self.assertFalse(result["checkpoint_execution_verified"])
        self.assertFalse(result["prepared_input_bytes_independently_verified"])
        self.assertTrue(audit.validate_record(record, summary, assignment,
                                             {f: 1 for f in assignment}, 8)["record_and_summary_internally_consistent"])

    def test_duplicate_row_fails_even_with_all_ids_present(self):
        membership, _, record, _, rows = fixture()
        rows.append(copy.deepcopy(rows[0]))
        result = self.check_predictions(rows, record, membership)
        self.assertFalse(result["saved_prediction_assignment_verified"])
        self.assertEqual(result["problem_counts"]["duplicate_contrast_head_seed"], 1)

    def test_missing_row_and_fold_are_detected(self):
        membership, _, record, _, rows = fixture()
        result = self.check_predictions(rows[:-1], record, membership)
        self.assertIn("incomplete_head_seed_pair_coverage", result["problem_counts"])
        self.assertIn("missing_or_extra_fit", result["problem_counts"])

    def test_wrong_observed_fold_detected(self):
        membership, _, record, _, rows = fixture()
        rows[0]["fold"] = (rows[0]["fold"] + 1) % 8
        result = self.check_predictions(rows, record, membership)
        self.assertIn("test_fold_mismatch", result["problem_counts"])

    def test_changed_target_detected_across_heads_seeds(self):
        membership, _, record, _, rows = fixture()
        rows[-1]["d"] = -1
        result = self.check_predictions(rows, record, membership)
        self.assertIn("contrast_metadata_changes_across_fits", result["problem_counts"])

    def test_domain_family_and_identifier_cannot_be_silently_reassigned(self):
        membership, _, record, _, rows = fixture()
        rows[0]["domain"] = "domain1"
        result = self.check_predictions(rows, record, membership)
        self.assertIn("domain_family_mapping_mismatch", result["problem_counts"])
        self.assertIn("contrast_id_domain_mismatch", result["problem_counts"])

    def test_validation_bucket_must_follow_test(self):
        membership, _, record, _, _ = fixture()
        record["fold_assignment"]["0"]["validation"] = record["fold_assignment"]["0"]["test"]
        with self.assertRaisesRegex(ValueError, "next-bucket"):
            audit.assignment_from_record(record, membership)

    def test_duplicate_family_in_records_is_rejected(self):
        membership, _, record, _, _ = fixture()
        record["fold_assignment"]["1"]["test"] += record["fold_assignment"]["0"]["test"]
        with self.assertRaisesRegex(ValueError, "multiple declared test folds"):
            audit.assignment_from_record(record, membership)

    def test_summary_record_disagreement_detected(self):
        _, assignment, record, summary, _ = fixture()
        summary["runs"][0]["train"] = 0
        result = audit.validate_record(record, summary, assignment, {f: 1 for f in assignment}, 8)
        self.assertIn("record_summary_fit_records_mismatch", result["problems"])

    def test_wrong_train_count_and_duplicate_fit_fail(self):
        _, assignment, record, summary, _ = fixture()
        record["runs"][0]["train"] = 5
        record["runs"][-1] = copy.deepcopy(record["runs"][0])
        summary["runs"] = copy.deepcopy(record["runs"])
        result = audit.validate_record(record, summary, assignment, {f: 1 for f in assignment}, 8)
        self.assertIn("missing_duplicate_or_unexpected_fit_record", result["problems"])
        self.assertIn("fit_counts_do_not_match_s3_cohort_and_fraction_rule", result["problems"])

    def test_known_blocks_preserve_transitive_links_and_label_fallbacks(self):
        constraints = {"merged_hssp_family_components": [{"families": ["A", "B"]}, {"families": ["B", "C"]}],
                       "replayed_domains_with_inherited_group_metadata": 3,
                       "domains_without_inherited_group_metadata": ["d4"]}
        result = audit.known_blocks(constraints, {"d1": "A", "d2": "B", "d3": "C", "d4": "D"})
        self.assertEqual(result["blocks"], 2)
        self.assertEqual(result["family_to_block"]["A"], result["family_to_block"]["C"])
        fallback = next(g for g in result["groups"] if g["families"] == ["D"])
        self.assertEqual(fallback["basis"], "fallback_hssp_family")

    def test_modified_driver_rule_cannot_pass_hash_verification(self):
        value = json.loads((audit.OUT / "driver_rule_evidence.json").read_text())
        value["drivers"][0]["functions"][0]["source"] += "\n    return None"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "differs from hash"):
                audit.validate_driver_rules(path, {"example": {"driver_commit": "23a7186"}})


if __name__ == "__main__":
    unittest.main()
