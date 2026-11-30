"""The C152 column slice, and the layout invariant that keeps it honest.

`continuous_channels` locates the identity one-hot *by position*: the 128 decoder-state
channels, then 21 one-hot channels that must not be rescaled, then everything continuous. A
column slice that disturbed that layout would still train and still publish plausible
numbers while standardising a one-hot block and leaving log-probabilities raw. So
`parse_channels` refuses any selection that does not keep the first 149 channels intact and
in order, and `Invariant` checks that the C152 set survives the rule it depends on.

`SliceView` checks the three indexing forms the driver actually uses against plain numpy,
because `ChannelSlice` stands in for the array everywhere downstream -- including
`states.shape[2]`, which decides the head's input width.
"""
import unittest

import numpy
import torch

import three_heads as th
import train_three_heads as t3


WIDTH = 173
C152 = t3.CHANNEL_SETS["c152"]


def tensor(arrangements=12, length=7, width=WIDTH):
    generator = torch.Generator().manual_seed(5)
    return torch.randn(arrangements, length, width, generator=generator).numpy()


class ParseChannels(unittest.TestCase):
    def test_c152_is_149_plus_the_three_summaries(self):
        channels = t3.parse_channels("c152", WIDTH)
        self.assertEqual(len(channels), 152)
        self.assertEqual(channels[:149], list(range(149)))
        self.assertEqual(channels[149:], [170, 171, 172])

    def test_c152_drops_exactly_the_log_probability_vector(self):
        """The 21 dropped channels are 149..169, the per-amino-acid vector."""
        dropped = sorted(set(range(WIDTH)) - set(C152))
        self.assertEqual(dropped, list(range(149, 170)))

    def test_an_explicit_range_list_parses(self):
        self.assertEqual(t3.parse_channels("0-148,170-172", WIDTH), C152)

    def test_a_bare_index_parses_alongside_ranges(self):
        self.assertEqual(t3.parse_channels("0-148,170,171,172", WIDTH), C152)

    def test_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            t3.parse_channels("0-148,170-200", WIDTH)

    def test_an_empty_selection_is_refused(self):
        with self.assertRaises(ValueError):
            t3.parse_channels(" , ", WIDTH)

    def test_duplicates_and_reordering_are_refused(self):
        for spec in ("0-148,170,170,171,172", "0-148,172,170,171"):
            with self.assertRaises(ValueError):
                t3.parse_channels(spec, WIDTH)

    def test_disturbing_the_state_or_identity_block_is_refused(self):
        """The case that would silently standardise the wrong columns."""
        for spec in ("0-127,170-172",        # identity one-hot dropped
                     "1-148,170-172",        # state block truncated at the front
                     "0-100,110-148,170-172"):  # a hole inside the protected prefix
            with self.assertRaises(ValueError) as caught:
                t3.parse_channels(spec, WIDTH)
            self.assertIn("continuous_channels", str(caught.exception))


class Invariant(unittest.TestCase):
    def test_the_sliced_width_standardises_the_right_columns(self):
        """After slicing to 152, the continuous channels must be 0..127 and 149..151.

        That is the whole reason C152 drops a *contiguous* block after the one-hot rather
        than, say, the entropy channel: the invariant has to survive the slice.
        """
        continuous = t3.continuous_channels(len(C152))
        self.assertEqual(continuous, list(range(128)) + [149, 150, 151])
        one_hot = [c for c in range(len(C152)) if c not in set(continuous)]
        self.assertEqual(one_hot, list(range(128, 149)))

    def test_the_sliced_summaries_are_the_unsliced_summaries(self):
        """Position 149..151 of the slice must hold the original 170..172."""
        for offset in range(3):
            self.assertEqual(C152[149 + offset], t3.NESTING_CHANNEL + offset)


class SliceView(unittest.TestCase):
    def setUp(self):
        self.raw = tensor()
        self.view = t3.ChannelSlice(self.raw, C152)

    def test_shape_reports_the_sliced_width(self):
        self.assertEqual(self.view.shape, (self.raw.shape[0], self.raw.shape[1], 152))
        self.assertEqual(len(self.view), self.raw.shape[0])

    def test_a_scalar_arrangement_matches_numpy(self):
        for index in (0, 3, len(self.raw) - 1):
            self.assertTrue(numpy.array_equal(self.view[index], self.raw[index][:, C152]))

    def test_a_row_length_block_matches_numpy(self):
        """The form `fit_channel_standardizer` uses."""
        block = self.view[2, :4, :]
        self.assertEqual(block.shape, (4, 152))
        self.assertTrue(numpy.array_equal(block, self.raw[2, :4, :][:, C152]))

    def test_a_contiguous_chunk_matches_numpy(self):
        """The form `DeviceCache` uses to stage its upload."""
        chunk = self.view[1:5]
        self.assertEqual(chunk.shape, (4, self.raw.shape[1], 152))
        self.assertTrue(numpy.array_equal(chunk, self.raw[1:5][:, :, C152]))

    def test_the_slice_actually_drops_data(self):
        """Guards the tests above against a selection that is secretly the identity."""
        self.assertLess(self.view.shape[2], self.raw.shape[2])
        self.assertFalse(numpy.array_equal(self.view[0], self.raw[0][:, :152]))


class SlicedTraining(unittest.TestCase):
    """The sliced view must drive the real code paths, not just index correctly."""

    def setUp(self):
        self.raw = tensor(arrangements=24, length=9)
        self.view = t3.ChannelSlice(self.raw, C152)
        self.rows = []
        for index in range(8):
            self.rows.append({
                "contrast_id": "c%d" % index, "domain": "d%d" % (index % 2),
                "family": "f%d" % (index % 2), "index": index,
                "row_a": index, "row_b": index + 8, "d": 1.0 + index,
                "length": 9, "region": [0, 1, 2], "restores_wild_type": False,
            })
        self.lengths = [9] * 24

    def test_the_standardizer_fits_at_the_sliced_width(self):
        mean, scale = t3.fit_channel_standardizer(self.view, self.lengths, self.rows, 9)
        self.assertEqual(mean.shape, (152,))
        # The protected one-hot block is left at mean 0 / scale 1 by construction.
        self.assertTrue(numpy.array_equal(mean[128:149], numpy.zeros(21, numpy.float32)))
        self.assertTrue(numpy.array_equal(scale[128:149], numpy.ones(21, numpy.float32)))

    def test_host_and_resident_paths_agree_on_a_sliced_tensor(self):
        mean, scale = t3.fit_channel_standardizer(self.view, self.lengths, self.rows, 9)
        cache = t3.DeviceCache(self.view, self.rows, 9, ("local_mean",), torch, "cpu")
        indices = [0, 3, 3, 7]
        host = t3.gather(self.view, self.lengths, self.rows, indices, "row_a", mean, scale,
                         9, "local_mean", torch, "cpu")
        fast = t3.gather(self.view, self.lengths, self.rows, indices, "row_a", mean, scale,
                         9, "local_mean", torch, "cpu", cache)
        self.assertEqual(host[0].shape[-1], 152)
        self.assertTrue(torch.equal(host[0], fast[0]))
        self.assertTrue(torch.equal(host[1], fast[1]))

    def test_a_head_built_on_the_slice_consumes_it(self):
        """`fit` sizes the head from states.shape[2]; the view must report 152."""
        mean, scale = t3.fit_channel_standardizer(self.view, self.lengths, self.rows, 9)
        torch.manual_seed(7)
        head = th.build("local_mean", self.view.shape[2], 64)
        x, mask = t3.gather(self.view, self.lengths, self.rows, [0, 1], "row_a", mean,
                            scale, 9, "local_mean", torch, "cpu")
        out = head(x, mask)
        self.assertEqual(tuple(out.shape), (2,))
        self.assertTrue(bool(torch.isfinite(out).all()))


if __name__ == "__main__":
    unittest.main()
