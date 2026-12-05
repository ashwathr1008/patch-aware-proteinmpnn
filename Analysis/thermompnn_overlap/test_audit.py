"""Focused checks of mutation mapping, source quirks and alignment coverage."""
import io
from pathlib import Path
import pickle
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from audit import DataUnpickler, alignment_stats, mutation_kind, restore_parent


class AuditTests(unittest.TestCase):
    def test_mutation_reversal_checks_sequence_identity_and_position(self):
        self.assertEqual(restore_parent("CADF", "A1C:E4F"), "AADE")
        with self.assertRaises(ValueError):
            restore_parent("CADF", "A1G")
        with self.assertRaises(ValueError):
            restore_parent("CADF", "A9F")

    def test_native_filter_keeps_second_site_hidden_single(self):
        # Preserve the audited pinned-loader behavior, rather than fixing it here.
        self.assertEqual(mutation_kind("A1C:E4E"), "double")
        self.assertIsNone(mutation_kind("A1A:E4F"))
        self.assertIsNone(mutation_kind("A1C:E4F:G7W"))
        self.assertEqual(mutation_kind("A1C"), "single")

    def test_pickle_rejects_code_constructors(self):
        with self.assertRaises(ValueError):
            DataUnpickler(io.BytesIO(pickle.dumps(eval))).load()
        self.assertEqual(DataUnpickler(io.BytesIO(pickle.dumps({"train": ["x.pdb"]}))).load(), {"train": ["x.pdb"]})

    def test_short_exact_fragment_does_not_have_full_target_coverage(self):
        class Alignment:
            score = 20
            aligned = ([[0, 4]], [[2, 6]])
        stats = alignment_stats(Alignment(), "ACDE", "XXACDEYY")
        self.assertEqual(stats["identity"], 1)
        self.assertEqual(stats["query_coverage"], 1)
        self.assertEqual(stats["target_coverage"], .5)


if __name__ == "__main__":
    unittest.main()
