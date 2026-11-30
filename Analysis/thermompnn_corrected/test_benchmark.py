"""Pure-data tests; no model download, inference, or outcome access."""
import unittest

from bench_common import mutations
from infer_cpu import predict_model


class FakeModel:
    mode = "epistatic"

    def predict_pairs(self, parent, path, rows, batch_size):
        assert all(set(row) == {"pair_id", "reference_sequence", "variant_sequence"} for row in rows)
        return [dict(pair_id=row["pair_id"], reference_anchor_ddg=1., variant_anchor_ddg=3., prediction_ddg_kcal_mol=2.) for row in rows]

    def verify_unchanged(self):
        return True


class BenchmarkTests(unittest.TestCase):
    def test_parent_anchor_mutation_codes(self):
        self.assertEqual(mutations("ACDE", "ACDE"), [])
        self.assertEqual(mutations("ACDE", "CADE"), ["A1C", "C2A"])
        with self.assertRaises(ValueError):
            mutations("ACDE", "ACD")

    def test_labels_never_passed_and_failures_explicit(self):
        base = dict(parent_id="p", parent_sequence="ACDE", reference_sequence="ACDE", variant_sequence="CADE", target=999., supported_by_mutation_count="True", preflight_failure_reason="")
        rows = [dict(base, pair_id="good"), dict(base, pair_id="unsupported", supported_by_mutation_count="False", preflight_failure_reason="unsupported")]
        values, failed = predict_model(FakeModel(), rows, {"p": dict(reference_sequence="ACDE", pdb_path="unused")}, 16)
        self.assertEqual([row["pair_id"] for row in values], ["good"])
        self.assertEqual(values[0]["prediction"], 2.)
        self.assertEqual(failed[0]["pair_id"], "unsupported")
        self.assertNotIn("prediction", failed[0])


if __name__ == "__main__":
    unittest.main()
