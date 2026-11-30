"""The device-resident path must be a pure speedup, and seeding must be position-free.

Two independent claims are checked here.

`DeviceCache` exists only to stop the GPU idling at 3% while Python marshals rows one at a
time. It is worth nothing if it also changes the numbers, so `Equivalence` compares it
against the host path element by element on the same inputs. Both do a float32 subtract then
a float32 divide in that order, so they are expected to agree exactly, not approximately --
`assertEqual` on the raw tensors, no tolerance.

`Seeding` covers the defect that made the published campaigns irreproducible: `fit` built the
head before calling `torch.manual_seed`, so initial weights came from whatever RNG state the
process held. The load-bearing test is
`test_pooled_heads_share_initial_weights_at_the_same_seed`. `whole_chain_mean` and
`local_mean` are the same module under two masks, and the locality contrast is only the
mask-only test the spec claims if they start from identical weights.
"""
import random
import unittest

import torch

import three_heads as th
import train_three_heads as t3


MAX_LENGTH = 9
WIDTH = t3.STATE_CHANNELS + t3.IDENTITY_CHANNELS + 4


def cohort(arrangements=40, contrasts=12, seed=3):
    """A small cohort with the fields `gather` reads, including ragged regions."""
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(arrangements, MAX_LENGTH, WIDTH, generator=generator).numpy()
    rows = []
    for index in range(contrasts):
        length = rng.randint(4, MAX_LENGTH)
        region = sorted(rng.sample(range(length), rng.randint(1, length)))
        rows.append({
            "contrast_id": "c%d" % index, "domain": "dom%d" % (index % 3),
            "family": "fam%d" % (index % 2), "index": index,
            "row_a": rng.randrange(arrangements), "row_b": rng.randrange(arrangements),
            "d": 1.0 + index, "length": length, "region": region,
            "restores_wild_type": False,
        })
    lengths = [MAX_LENGTH] * arrangements
    return states, lengths, rows


def standardizer(width=WIDTH):
    import numpy
    mean = numpy.full(width, 0.25, dtype=numpy.float32)
    scale = numpy.full(width, 2.5, dtype=numpy.float32)
    return mean, scale


class Equivalence(unittest.TestCase):
    def setUp(self):
        self.states, self.lengths, self.rows = cohort()
        self.mean, self.scale = standardizer()
        self.cache = t3.DeviceCache(self.states, self.rows, MAX_LENGTH, th.HEADS,
                                    torch, "cpu")

    def both(self, rows, indices, side, head_name):
        host = t3.gather(self.states, self.lengths, rows, indices, side, self.mean,
                         self.scale, MAX_LENGTH, head_name, torch, "cpu")
        fast = t3.gather(self.states, self.lengths, rows, indices, side, self.mean,
                         self.scale, MAX_LENGTH, head_name, torch, "cpu", self.cache)
        return host, fast

    def test_states_and_mask_match_the_host_path_for_every_head(self):
        indices = list(range(len(self.rows)))
        for head_name in th.HEADS:
            for side in ("row_a", "row_b"):
                (hx, hm), (fx, fm) = self.both(self.rows, indices, side, head_name)
                self.assertEqual(hx.shape, fx.shape)
                self.assertTrue(torch.equal(hx, fx),
                                "states differ for %s/%s" % (head_name, side))
                self.assertTrue(torch.equal(hm, fm),
                                "mask differs for %s/%s" % (head_name, side))

    def test_matches_on_a_repeated_and_out_of_order_batch(self):
        """Training batches are sampled with replacement, so duplicates are the norm."""
        indices = [5, 0, 5, 11, 2, 2, 2, 7]
        for head_name in th.HEADS:
            (hx, hm), (fx, fm) = self.both(self.rows, indices, "row_a", head_name)
            self.assertTrue(torch.equal(hx, fx))
            self.assertTrue(torch.equal(hm, fm))

    def test_matches_on_a_split_that_is_a_subset_of_the_cohort(self):
        """`partition` hands `fit` a sublist; masks are keyed by cohort position, not
        by position within the split, and getting that wrong misaligns every region."""
        split = [self.rows[i] for i in (9, 1, 4, 10)]
        indices = list(range(len(split)))
        for head_name in ("local_mean", "local_attention"):
            (hx, hm), (fx, fm) = self.both(split, indices, "row_b", head_name)
            self.assertTrue(torch.equal(hx, fx))
            self.assertTrue(torch.equal(hm, fm))

    def test_the_local_mask_is_not_the_whole_chain_mask(self):
        """Guards the test above: if both masks were all ones it would pass vacuously."""
        indices = list(range(len(self.rows)))
        _, (_, whole) = self.both(self.rows, indices, "row_a", "whole_chain_mean")
        _, (_, local) = self.both(self.rows, indices, "row_a", "local_mean")
        self.assertFalse(torch.equal(whole, local))
        self.assertLess(float(local.sum()), float(whole.sum()))

    def test_a_head_outside_the_cache_is_refused_rather_than_silently_wrong(self):
        cache = t3.DeviceCache(self.states, self.rows, MAX_LENGTH, ("local_mean",),
                               torch, "cpu")
        with self.assertRaises(KeyError):
            cache.gather(self.rows, [0], "row_a", "whole_chain_mean", self.mean, self.scale)

    def test_chunked_upload_reproduces_the_tensor(self):
        """The staging copy is chunked to bound host memory; it must still be exact."""
        import numpy
        narrow = t3.DeviceCache
        original = narrow.CHUNK_ELEMENTS
        try:
            narrow.CHUNK_ELEMENTS = MAX_LENGTH * WIDTH  # one arrangement per chunk
            cache = narrow(self.states, self.rows, MAX_LENGTH, ("local_mean",), torch, "cpu")
        finally:
            narrow.CHUNK_ELEMENTS = original
        expected = torch.from_numpy(numpy.asarray(self.states, dtype=numpy.float32))
        self.assertTrue(torch.equal(cache.states, expected))


class Seeding(unittest.TestCase):
    """`fit` must seed before building, so init does not depend on loop position."""

    def build(self, head_name, seed, warm):
        if warm:  # stand in for RNG consumed by earlier fits in the same process
            torch.manual_seed(999)
            torch.randn(warm)
        torch.manual_seed(seed)
        head = th.build(head_name, WIDTH, 64)
        return [p.detach().clone() for p in head.parameters()]

    def assert_same(self, left, right, message):
        self.assertEqual(len(left), len(right), message)
        for a, b in zip(left, right):
            self.assertTrue(torch.equal(a, b), message)

    def test_initial_weights_do_not_depend_on_preceding_rng_use(self):
        for head_name in th.HEADS:
            self.assert_same(self.build(head_name, 7, warm=0),
                             self.build(head_name, 7, warm=5000),
                             "%s init depends on loop position" % head_name)

    def test_pooled_heads_share_initial_weights_at_the_same_seed(self):
        """The locality contrast is mask-only only if these two agree."""
        self.assert_same(self.build("whole_chain_mean", 7, warm=0),
                         self.build("local_mean", 7, warm=1234),
                         "the two pooled heads do not share an initialisation")

    def test_a_different_seed_gives_different_initial_weights(self):
        """Guards the tests above against a degenerate constant initialisation."""
        a = self.build("local_mean", 7, warm=0)
        b = self.build("local_mean", 17, warm=0)
        self.assertFalse(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_fit_seeds_before_it_builds(self):
        """Read the source order directly: the fix is an ordering, not a value."""
        import inspect
        source = inspect.getsource(t3.fit)
        self.assertLess(source.index("torch.manual_seed(seed)"), source.index("th.build("),
                        "fit builds the head before seeding")


if __name__ == "__main__":
    unittest.main()


class RealDtypeAndDevice(unittest.TestCase):
    """Close the gap between what `Equivalence` proves and what the campaigns run.

    `Equivalence` builds its cohort from float32 on the CPU. The extractor writes the real
    feature tensors as **float16** (which is why the files are 4.0/4.6 GB rather than 9.8),
    and every campaign runs on CUDA. The arithmetic should still be exact -- float16 widens
    to float32 losslessly, both paths widen on the host before touching the numbers, and both
    then do a float32 subtract followed by a float32 divide in the same order -- but that is
    reasoning, not evidence. These tests supply the evidence, so a future torch build, a
    fast-math flag, or a dtype change in the extractor cannot quietly falsify the docstring's
    bitwise claim.
    """

    def cohort_f16(self):
        states, lengths, rows = cohort()
        return states.astype("float16"), lengths, rows

    def check(self, device):
        states, lengths, rows = self.cohort_f16()
        mean, scale = standardizer()
        cache = t3.DeviceCache(states, rows, MAX_LENGTH, th.HEADS, torch, device)
        indices = [0, 4, 4, 11, 2]
        for head_name in th.HEADS:
            for side in ("row_a", "row_b"):
                host = t3.gather(states, lengths, rows, indices, side, mean, scale,
                                 MAX_LENGTH, head_name, torch, device)
                fast = t3.gather(states, lengths, rows, indices, side, mean, scale,
                                 MAX_LENGTH, head_name, torch, device, cache)
                self.assertEqual(host[0].dtype, torch.float32)
                self.assertTrue(torch.equal(host[0], fast[0]),
                                "%s states differ on %s/%s" % (device, head_name, side))
                self.assertTrue(torch.equal(host[1], fast[1]),
                                "%s mask differs on %s/%s" % (device, head_name, side))

    def test_float16_input_is_widened_identically_by_both_paths(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_float16_input_agrees_on_cuda(self):
        """The configuration the campaigns actually run."""
        self.check("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_float32_input_agrees_on_cuda(self):
        states, lengths, rows = cohort()
        mean, scale = standardizer()
        cache = t3.DeviceCache(states, rows, MAX_LENGTH, ("local_mean",), torch, "cuda")
        indices = list(range(len(rows)))
        host = t3.gather(states, lengths, rows, indices, "row_a", mean, scale, MAX_LENGTH,
                         "local_mean", torch, "cuda")
        fast = t3.gather(states, lengths, rows, indices, "row_a", mean, scale, MAX_LENGTH,
                         "local_mean", torch, "cuda", cache)
        self.assertTrue(torch.equal(host[0], fast[0]))
        self.assertTrue(torch.equal(host[1], fast[1]))
