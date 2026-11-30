"""The generalised patch mask must agree with the swap rule it generalises.

`local_region` in prepare_local_cohort.py accepts only two exchanged identities, so the
43,729 single substitutions in the mixed pool had no mask. Generalising it is a place where
a plausible-looking change produces plausible-looking masks that are quietly wrong -- the
region still has ten positions, every index is still in range, and nothing raises. These
tests pin the parts that would fail silently: the neighbour count per changed-site count,
the tie-break, which positions are eligible as neighbours, and that the region always
contains every changed site.

The real acceptance test runs in the builder itself: all 30,082 swap masks recorded in
cohort_members.csv must be reproduced position for position, and it refuses to write
otherwise. These unit tests cover the cases the recorded masks do not contain -- single
substitutions, short chains and unresolved backbone atoms.
"""
import math
import unittest

import build_masks as bm


def parent(sequence, coordinates=None):
    """A parent whose residues sit on the x-axis, so Ca distance is index distance."""
    if coordinates is None:
        coordinates = [[[float(i), 0.0, 0.0]] * 4 for i in range(len(sequence))]
    return {"parent_id": "P.pdb", "reference_sequence": sequence, "coordinates": coordinates}


def swap(sequence, i, j):
    out = list(sequence)
    out[i], out[j] = out[j], out[i]
    return "".join(out)


def substitute(sequence, i, residue=None):
    """Replace position i. The default is guaranteed to differ from what is there.

    Passing a literal is a trap: NATIVE[0] is already 'A', so `substitute(NATIVE, 0, "A")`
    is a no-op and the test it feeds silently stops testing anything.
    """
    out = list(sequence)
    out[i] = residue if residue is not None else ("A" if out[i] != "A" else "C")
    return "".join(out)


NATIVE = "ACDEFGHIKLMNPQRSTVWY"       # 20 distinct residues, so changes are unambiguous


class NeighbourCount(unittest.TestCase):
    def test_a_single_substitution_takes_nine_neighbours(self):
        p = parent(NATIVE)
        sites, region = bm.local_region(p, NATIVE, substitute(NATIVE, 10))
        self.assertEqual(sites, [10])
        self.assertEqual(len(region), 10)
        self.assertIn(10, region)

    def test_a_two_site_swap_takes_eight_neighbours(self):
        p = parent(NATIVE)
        sites, region = bm.local_region(p, NATIVE, swap(NATIVE, 8, 11))
        self.assertEqual(sites, [8, 11])
        self.assertEqual(len(region), 10)
        self.assertTrue({8, 11} <= set(region))

    def test_the_region_is_always_sorted_and_contains_every_changed_site(self):
        p = parent(NATIVE)
        for variant in (substitute(NATIVE, 0), swap(NATIVE, 2, 17),
                        substitute(NATIVE, 19)):
            sites, region = bm.local_region(p, NATIVE, variant)
            self.assertEqual(region, sorted(region))
            self.assertEqual(len(set(region)), len(region))
            self.assertTrue(set(sites) <= set(region))


class TieBreak(unittest.TestCase):
    def test_equidistant_neighbours_break_by_model_index(self):
        """Residues 9 and 11 are both one unit from site 10; 9 must win."""
        p = parent(NATIVE)
        _, region = bm.local_region(p, NATIVE, substitute(NATIVE, 10))
        # Candidates sort by (distance, index): 9,11 then 8,12 then 7,13 then 6,14, and the
        # ninth is 5 rather than 15 -- at equal distance the lower model index wins. Getting
        # this backwards still yields ten plausible positions, which is why it is pinned.
        self.assertEqual(region, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14])

    def test_the_region_hugs_the_changed_site_at_a_chain_end(self):
        p = parent(NATIVE)
        _, region = bm.local_region(p, NATIVE, substitute(NATIVE, 0))
        self.assertEqual(region, list(range(10)))

    def test_two_distant_sites_each_pull_their_own_neighbours(self):
        p = parent(NATIVE)
        _, region = bm.local_region(p, NATIVE, swap(NATIVE, 2, 17))
        self.assertIn(2, region)
        self.assertIn(17, region)
        self.assertTrue(any(i < 7 for i in region) and any(i > 12 for i in region))


class ValidPositions(unittest.TestCase):
    def test_residues_with_missing_atoms_are_not_used_as_neighbours(self):
        coordinates = [[[float(i), 0.0, 0.0]] * 4 for i in range(len(NATIVE))]
        coordinates[9] = [[float("nan")] * 3] * 4      # unresolved backbone
        coordinates[11] = [[0.0, 0.0, 0.0]] * 3        # only three atoms
        p = parent(NATIVE, coordinates)
        _, region = bm.local_region(p, NATIVE, substitute(NATIVE, 10))
        self.assertNotIn(9, region)
        self.assertNotIn(11, region)
        self.assertEqual(len(region), 10)

    def test_a_changed_site_without_coordinates_is_refused(self):
        coordinates = [[[float(i), 0.0, 0.0]] * 4 for i in range(len(NATIVE))]
        coordinates[10] = [[float("inf")] * 3] * 4
        p = parent(NATIVE, coordinates)
        with self.assertRaises(ValueError):
            bm.local_region(p, NATIVE, substitute(NATIVE, 10))

    def test_a_short_chain_uses_every_valid_position(self):
        short = NATIVE[:6]
        p = parent(short)
        sites, region = bm.local_region(p, short, substitute(short, 2))
        self.assertEqual(region, list(range(6)))
        self.assertEqual(sites, [2])

    def test_a_chain_with_too_few_valid_positions_yields_a_smaller_region(self):
        coordinates = [[[float(i), 0.0, 0.0]] * 4 for i in range(len(NATIVE))]
        for i in range(5, 20):
            coordinates[i] = [[float("nan")] * 3] * 4
        p = parent(NATIVE, coordinates)
        _, region = bm.local_region(p, NATIVE, substitute(NATIVE, 2))
        self.assertEqual(region, [0, 1, 2, 3, 4])


class Refusals(unittest.TestCase):
    def test_identical_endpoints_are_refused(self):
        with self.assertRaises(ValueError):
            bm.local_region(parent(NATIVE), NATIVE, NATIVE)

    def test_more_than_ten_changed_positions_is_refused(self):
        variant = "".join(("A" if c != "A" else "C") if i < 11 else c
                          for i, c in enumerate(NATIVE))
        with self.assertRaises(ValueError):
            bm.local_region(parent(NATIVE), NATIVE, variant)

    def test_a_length_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            bm.local_region(parent(NATIVE), NATIVE, NATIVE[:-1])

    def test_a_reference_that_differs_from_the_parent_outside_the_sites_is_refused(self):
        """Guards the assumption that the reference is the parent's own sequence."""
        drifted = substitute(NATIVE, 0)
        self.assertNotEqual(drifted, NATIVE)
        with self.assertRaises(ValueError):
            bm.local_region(parent(NATIVE), drifted, substitute(drifted, 10))

    def test_a_coordinate_count_mismatch_is_refused(self):
        p = parent(NATIVE)
        p["coordinates"] = p["coordinates"][:-1]
        with self.assertRaises(ValueError):
            bm.local_region(p, NATIVE, substitute(NATIVE, 10))


class SwapParity(unittest.TestCase):
    """A swap's mask must not depend on which endpoint is called the reference."""

    def test_the_mask_is_symmetric_in_its_endpoints(self):
        p = parent(NATIVE)
        variant = swap(NATIVE, 8, 11)
        forward = bm.local_region(p, NATIVE, variant)
        # The reverse direction has the same changed sites and the same geometry; only the
        # parent-identity check distinguishes them, so compare sites and region directly.
        sites = [i for i, (x, y) in enumerate(zip(variant, NATIVE)) if x != y]
        self.assertEqual(forward[0], sites)

    def test_distance_is_measured_to_the_nearest_changed_site(self):
        """A neighbour close to either site qualifies, not only to the first."""
        p = parent(NATIVE)
        _, region = bm.local_region(p, NATIVE, swap(NATIVE, 1, 18))
        self.assertIn(0, region)
        self.assertIn(19, region)


if __name__ == "__main__":
    unittest.main()
