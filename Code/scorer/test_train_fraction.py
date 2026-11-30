"""Check the training-data subsample that the learning curve depends on.

The curve asks whether more data helps. That only works if the fraction changes the
amount of data and nothing else. Two ways it silently stops being true:

  * A uniform draw over training rows drops small families entirely at 25%, so
    "less data" becomes "fewer families" and the curve measures family coverage.
  * The channel standardiser is fitted on the training split. If it keeps seeing the
    full split while the fits see a subsample, full-data moments leak into the
    small-data arm.

The load-bearing test is `test_fraction_one_is_the_identity`: the 100% point of the
curve comes from the already-finished th-cv-nested campaign, so a subsampler that is
not exactly the identity at 1.0 would make the curve's own endpoint incomparable.
"""
import unittest

import train_patch_head as tph


def rows(families=10, per_family=10, prefix="c"):
    out = []
    for f in range(families):
        for i in range(per_family):
            out.append({"family": "fam%d" % f, "domain": "dom%d" % f,
                        "contrast_id": "%s%d_%d" % (prefix, f, i)})
    return out


def skewed():
    """One family with a single contrast, one with many -- the case that breaks."""
    return ([{"family": "solo", "domain": "d0", "contrast_id": "s0"}]
            + [{"family": "big", "domain": "d1", "contrast_id": "b%d" % i}
               for i in range(99)])


class Identity(unittest.TestCase):
    def test_fraction_one_is_the_identity(self):
        original = rows()
        self.assertEqual(tph.subsample_within_family(original, 1.0, 7), original)

    def test_identity_preserves_order_and_object_identity(self):
        original = rows()
        kept = tph.subsample_within_family(original, 1.0, 7)
        self.assertEqual([r["contrast_id"] for r in kept],
                         [r["contrast_id"] for r in original])


class Coverage(unittest.TestCase):
    def test_every_family_survives_the_smallest_fraction(self):
        original = rows(families=20, per_family=10)
        kept = tph.subsample_within_family(original, 0.25, 7)
        self.assertEqual({r["family"] for r in kept}, {r["family"] for r in original})

    def test_a_single_contrast_family_is_always_kept(self):
        kept = tph.subsample_within_family(skewed(), 0.25, 7)
        self.assertTrue(any(r["family"] == "solo" for r in kept))

    def test_every_family_survives_an_extreme_fraction(self):
        original = rows(families=30, per_family=3)
        kept = tph.subsample_within_family(original, 0.01, 7)
        self.assertEqual({r["family"] for r in kept}, {r["family"] for r in original})


class Proportion(unittest.TestCase):
    def test_fraction_is_approximately_honoured(self):
        original = rows(families=10, per_family=100)
        kept = tph.subsample_within_family(original, 0.5, 7)
        self.assertEqual(len(kept), 500)

    def test_per_family_counts_are_proportional(self):
        kept = tph.subsample_within_family(rows(families=4, per_family=40), 0.25, 7)
        counts = {}
        for row in kept:
            counts[row["family"]] = counts.get(row["family"], 0) + 1
        self.assertEqual(set(counts.values()), {10})

    def test_result_is_a_subset_of_the_input(self):
        original = rows()
        ids = {r["contrast_id"] for r in original}
        kept = tph.subsample_within_family(original, 0.3, 7)
        self.assertTrue({r["contrast_id"] for r in kept} <= ids)
        self.assertEqual(len({r["contrast_id"] for r in kept}), len(kept))


class Determinism(unittest.TestCase):
    def test_same_seed_and_fraction_give_the_same_draw(self):
        original = rows()
        self.assertEqual(tph.subsample_within_family(original, 0.5, 7),
                         tph.subsample_within_family(original, 0.5, 7))

    def test_different_seeds_give_different_draws(self):
        original = rows(families=10, per_family=50)
        a = tph.subsample_within_family(original, 0.5, 7)
        b = tph.subsample_within_family(original, 0.5, 17)
        self.assertNotEqual([r["contrast_id"] for r in a], [r["contrast_id"] for r in b])

    def test_a_familys_draw_does_not_depend_on_other_families(self):
        """Seeding per family, not per call, keeps one family's draw stable."""
        base = rows(families=3, per_family=40)
        extra = base + rows(families=2, per_family=40, prefix="x")
        for row in extra:
            if row["contrast_id"].startswith("x"):
                row["family"] = "other_" + row["family"]
        a = [r["contrast_id"] for r in tph.subsample_within_family(base, 0.5, 7)
             if r["family"] == "fam1"]
        b = [r["contrast_id"] for r in tph.subsample_within_family(extra, 0.5, 7)
             if r["family"] == "fam1"]
        self.assertEqual(a, b)


class Guards(unittest.TestCase):
    def test_a_fraction_outside_zero_to_one_raises(self):
        for fraction in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                tph.subsample_within_family(rows(), fraction, 7)

    def test_an_empty_input_raises(self):
        with self.assertRaises(ValueError):
            tph.subsample_within_family([], 0.5, 7)


class Digest(unittest.TestCase):
    def test_digest_is_stable_and_order_independent(self):
        kept = tph.subsample_within_family(rows(), 0.5, 7)
        first = tph.subsample_digest(kept)
        self.assertEqual(first, tph.subsample_digest(list(reversed(kept))))
        self.assertEqual(len(first["sha256"]), 64)
        self.assertEqual(first["contrasts"], len(kept))

    def test_digest_distinguishes_different_draws(self):
        original = rows(families=10, per_family=50)
        a = tph.subsample_digest(tph.subsample_within_family(original, 0.5, 7))
        b = tph.subsample_digest(tph.subsample_within_family(original, 0.5, 17))
        self.assertNotEqual(a["sha256"], b["sha256"])

    def test_digest_records_per_family_counts(self):
        kept = tph.subsample_within_family(rows(families=4, per_family=40), 0.25, 7)
        self.assertEqual(tph.subsample_digest(kept)["families"],
                         {"fam0": 10, "fam1": 10, "fam2": 10, "fam3": 10})


if __name__ == "__main__":
    unittest.main()
