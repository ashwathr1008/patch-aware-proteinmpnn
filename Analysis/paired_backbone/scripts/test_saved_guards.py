"""Portable input and fixed-baseline guards, without model execution."""
import tempfile
from pathlib import Path
import unittest

import paired_backbone as PB


class SavedGuards(unittest.TestCase):
    def test_pdb_sequence_is_checked_against_expected_endpoint(self):
        lines = []
        for residue, name in enumerate(('MET', 'ALA'), 1):
            for atom in PB.BACKBONE_ATOMS:
                lines.append(f'ATOM  {len(lines)+1:5d} {atom:<4s} {name:>3s} A{residue:4d}    '
                             f'{1.:8.3f}{2.:8.3f}{3.:8.3f}{1.:6.2f}{90.:6.2f}')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'endpoint.pdb'
            path.write_text('\n'.join(lines) + '\n')
            coordinates, error = PB.read_af2_backbone(path, 2, 'MA')
            self.assertIsNone(error)
            self.assertEqual(len(coordinates), 2)
            self.assertEqual(PB.read_af2_backbone(path, 2, 'AM'), (None, 'sequence_mismatch'))

    def test_fixed_guard_rejects_mismatched_or_nonfinite_scores(self):
        valid = {'max_absolute_score_difference': 4.172325134277344e-7,
                 'pairs_with_changed_preference': 0,
                 'reproduced_family_balanced_accuracy': .7461095731925996,
                 'published_family_balanced_accuracy': .7461095731925996}
        PB.validate_fixed_reproduction(valid)
        for value in (1.01e-5, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PB.validate_fixed_reproduction(dict(valid, max_absolute_score_difference=value))
        with self.assertRaises(ValueError):
            PB.validate_fixed_reproduction(dict(valid, pairs_with_changed_preference=1))
        with self.assertRaises(ValueError):
            PB.validate_fixed_reproduction(dict(valid, reproduced_family_balanced_accuracy=.7))


if __name__ == '__main__':
    unittest.main()
