"""Ensure known-invalid auxiliary computations cannot be reused silently."""

import unittest
import warnings

from geometry_sidechain import shared_endpoint_patch
from sidechain_fit import select_hbonds, select_clashes


class AuxiliaryGuardTests(unittest.TestCase):
    def test_hydrogen_bond_proxy_requires_opt_in_and_warns(self):
        # HH11 and HH21 have different Arg donor atoms, NH1 and NH2.
        records = [{"res1": 10, "resname1": "ARG", "atom1": h,
                    "res2": 20, "resname2": "ASP", "atom2": "OD1"}
                   for h in ("HH11", "HH21")]
        with self.assertRaisesRegex(ValueError, "disabled"):
            select_hbonds(records, [9])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            historical_proxy = select_hbonds(records, [9], allow_legacy=True)
        self.assertEqual(historical_proxy, 1)
        self.assertTrue(any("not a validated" in str(w.message) for w in caught))
        # The primary contact-selection path remains usable without opt-in.
        self.assertEqual(len(select_clashes(records, [9])), 2)

    def test_endpoint_context_requires_identical_patch_sets(self):
        self.assertEqual(shared_endpoint_patch([[1, 2, 3], [3, 2, 1]]), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "different"):
            shared_endpoint_patch([[1, 2, 3], [2, 3, 4]])


if __name__ == "__main__":
    unittest.main()
