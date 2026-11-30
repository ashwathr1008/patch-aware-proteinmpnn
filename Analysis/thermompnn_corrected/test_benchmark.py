"""Pure-data tests; no model download, inference, or outcome access."""
import unittest

from bench_common import mutations
from infer_cpu import predict_model
from evaluate_thermo import validate_native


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

    def test_native_anchoring_and_truth_guard(self):
        truth = {"p": dict(parent_id="parent", target=2.)}
        rows = [dict(mode=mode, pair_id="p", parent_id="parent", member=1, target=2.,
                     reference_anchor_ddg=1., variant_anchor_ddg=3., prediction=2.) for mode in ("epistatic", "additive")]
        values, failed = validate_native(rows, [], truth)
        self.assertEqual(values["epistatic"]["p"], 2.)
        rows[0]["prediction"] = -2.
        with self.assertRaisesRegex(ValueError, "anchored subtraction"):
            validate_native(rows, [], truth)
        rows[0]["prediction"], rows[0]["target"] = 2., 999.
        with self.assertRaisesRegex(ValueError, "experimental target"):
            validate_native(rows, [], truth)

    def test_failed_predictions_not_imputed(self):
        truth = {"p": dict(parent_id="parent", target=0.)}
        failures = [dict(mode=mode, pair_id="p", parent_id="parent", reason="unsupported") for mode in ("epistatic", "additive")]
        values, failed = validate_native([], failures, truth)
        self.assertEqual(values, {"epistatic": {}, "additive": {}})
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_native([], failures[:1], truth)


if __name__ == "__main__":
    unittest.main()
