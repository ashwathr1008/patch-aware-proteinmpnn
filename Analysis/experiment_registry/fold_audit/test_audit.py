"""Meaningful guards for conditional fold auditing and provenance verification."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import audit


def source(names, links, components=None):
    return {"parent_mapping": [{"parent_id": n + ".pdb"} for n in names],
            "links": [{"parents": [a + ".pdb", b + ".pdb"], "reason": reason}
                      for a, b, reason in links],
            "components": components or {"component": [n + ".pdb" for n in names]}}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class FoldAuditTests(unittest.TestCase):
    def test_exact_partition_matches_pinned_function(self):
        assignment = audit.buckets(["f%03d" % i for i in range(84)])
        self.assertTrue(audit.verify_partition_source(
            audit.SOURCE / "train_patch_head.py", assignment, 8, 7))

    def test_reversed_input_order_does_not_change_buckets(self):
        families = ["f%d" % i for i in range(20)]
        self.assertEqual(audit.buckets(families), audit.buckets(list(reversed(families))))

    def test_bridge_outside_cohort_is_not_discarded(self):
        data = source(["A", "bridge", "B"],
                      [("A", "bridge", "inherited_group"), ("bridge", "B", "exact_sequence")])
        result = audit.constraint_audit({"A": "fa", "B": "fb"}, data, {"fa": 0, "fb": 2})
        self.assertEqual(len(result["combined_constraint_cross_bucket_components"]), 1)
        self.assertEqual(result["recorded_edge_checks"]["exact_sequence"]["both_domains_in_replay"], 0)
        self.assertEqual(result["combined_constraint_cross_bucket_components"][0]["all_linked_domains"],
                         ["A", "B", "bridge"])

    def test_distinct_families_in_same_bucket_are_not_a_violation(self):
        data = source(["A", "B"], [("A", "B", "inherited_group")])
        result = audit.constraint_audit({"A": "fa", "B": "fb"}, data, {"fa": 7, "fb": 7})
        self.assertFalse(result["combined_constraint_cross_bucket_components"])
        self.assertEqual(len(result["merged_hssp_family_components"]), 1)

    def test_hssp_membership_extends_source_bridge_to_missing_parent(self):
        data = source(["A", "B"], [("A", "B", "exact_sequence")])
        result = audit.constraint_audit({"A": "fa", "A2": "fa", "B": "fb"},
                                        data, {"fa": 0, "fb": 1})
        self.assertIn("A2", result["combined_constraint_cross_bucket_components"][0]["cohort_domains"])
        self.assertEqual(result["domains_without_inherited_group_metadata"], ["A2"])

    def test_unknown_edge_parent_rejected(self):
        data = source(["A"], [("A", "missing", "exact_sequence")])
        with self.assertRaisesRegex(ValueError, "unknown source parent"):
            audit.constraint_audit({"A": "fa"}, data, {"fa": 0})

    def test_exact_endpoint_detects_reversed_arrangement_duplicate(self):
        rows = [{"contrast_id": "a", "domain": "A", "family": "fa"},
                {"contrast_id": "b", "domain": "B", "family": "fb"}]
        result = audit.endpoint_audit(rows, {"fa": 0, "fb": 1},
                                     {"a": ["ACDE", "ACED"], "b": ["ACED", "ACDE"]})
        self.assertEqual(len(result["cross_bucket_sequences"]), 2)
        self.assertEqual(result["unique_endpoint_sequences_checked"], 2)

    def test_missing_endpoint_is_unknown_not_zero_overlap(self):
        row = {"contrast_id": "a", "domain": "A", "family": "fa"}
        result = audit.endpoint_audit([row], {"fa": 0})
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["contrasts_missing_full_sequences"], 1)

    def test_driver_filters_before_family_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, frozen = Path(tmp) / "contrasts.csv", Path(tmp) / "frozen.csv"
            rows = [{"contrast_id": str(i), "domain": str(i), "family": str(i),
                     "resolved": resolved, "d": d} for i, (resolved, d) in enumerate(
                         [("True", 1), ("False", 1), ("True", 0), ("true", 1), ("True", 2)])]
            write_csv(path, rows)
            write_csv(frozen, [{"contrast_id": str(i)} for i in range(4)])
            self.assertEqual([r["contrast_id"] for r in audit.read_cohort(path, frozen)], ["0"])

    def prediction_fixture(self, directory):
        rows = [{"contrast_id": str(i), "domain": str(i), "family": "f%d" % i,
                 "resolved": "True", "d": "1"} for i in range(8)]
        assignment = audit.buckets([r["family"] for r in rows])
        path, predictions = directory / "cohort.csv", directory / "predictions.csv"
        write_csv(path, rows)
        pred_rows = [{"contrast_id": r["contrast_id"], "domain": r["domain"], "family": r["family"],
                      "fold": assignment[r["family"]], "head": "whole_chain_mean", "seed": 7} for r in rows]
        write_csv(predictions, pred_rows)
        record = {"config": {"folds": 8, "fold_seed": 7, "heads": "whole_chain_mean", "seeds": "7"},
                  "input_sha256": {"contrasts": audit.digest(path)}}
        return rows, assignment, path, predictions, pred_rows, record

    def test_saved_predictions_verified_but_not_checkpoint_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, assignment, path, pred, _, record = self.prediction_fixture(Path(tmp))
            result = audit.verify_predictions(rows, assignment, pred, record, path, None)
            self.assertTrue(result["actual_saved_prediction_assignment_verified"])
            self.assertFalse(result["actual_checkpoint_fold_verified"])

    def test_truncated_predictions_or_wrong_fold_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, assignment, path, pred, pred_rows, record = self.prediction_fixture(Path(tmp))
            pred_rows[0]["fold"] = (pred_rows[0]["fold"] + 1) % 8
            write_csv(pred, pred_rows[:-1])
            result = audit.verify_predictions(rows, assignment, pred, record, path, None)
            self.assertFalse(result["actual_saved_prediction_assignment_verified"])
            self.assertIn("incomplete_or_duplicate_predictions", result["problems"])
            self.assertTrue(any(p.startswith("prediction_fold_mismatch") for p in result["problems"]))

    def test_wrong_input_hash_blocks_provenance_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, assignment, path, pred, _, record = self.prediction_fixture(Path(tmp))
            record["input_sha256"]["contrasts"] = "0" * 64
            result = audit.verify_predictions(rows, assignment, pred, record, path, None)
            self.assertFalse(result["actual_saved_prediction_assignment_verified"])
            self.assertIn("missing_or_mismatched_input_sha256:contrasts", result["problems"])

    def test_unrecorded_frozen_filter_blocks_provenance_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, assignment, path, pred, _, record = self.prediction_fixture(Path(tmp))
            frozen = Path(tmp) / "frozen.csv"
            write_csv(frozen, [{"contrast_id": r["contrast_id"]} for r in rows])
            result = audit.verify_predictions(rows, assignment, pred, record, path, frozen)
            self.assertFalse(result["actual_saved_prediction_assignment_verified"])
            self.assertIn("frozen_reference_configuration_mismatch", result["problems"])


if __name__ == "__main__":
    unittest.main()
