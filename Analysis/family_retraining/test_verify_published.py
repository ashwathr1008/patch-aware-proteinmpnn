"""Focused checks for the portable publication verifier."""
import unittest

from verify_published import parse_truth, verify_histories


class PublicationTests(unittest.TestCase):
    def test_duplicate_pairs_and_wrong_composition_rejected(self):
        row = dict(pair_id="pair", parent_id="parent", component="family", target="1.25",
                   reference_sequence="AC", variant_sequence="CA")
        self.assertEqual(parse_truth([row])["pair"]["target"], 1.25)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_truth([row, row])
        with self.assertRaisesRegex(ValueError, "composition"):
            parse_truth([dict(row, variant_sequence="AA")])

    def test_best_checkpoint_follows_validation_not_last_epoch(self):
        rows = [dict(model="swap", seed="137", epoch=str(epoch), train_mse="1.0",
                     validation_mae=str(value), stale_epochs="0", seconds="1.0",
                     selected_checkpoint=str(epoch == 2))
                for epoch, value in ((1, .8), (2, .6), (3, .7))]
        checkpoints = [dict(model="swap", seed=137, epochs_run=3, best_epoch=2, best_validation_mae=.6)]
        self.assertEqual(verify_histories(rows, checkpoints, ["swap"], [137]), 1)
        rows[1]["selected_checkpoint"] = "False"
        rows[2]["selected_checkpoint"] = "True"
        with self.assertRaisesRegex(ValueError, "best validation"):
            verify_histories(rows, checkpoints, ["swap"], [137])

    def test_missing_epoch_rejected(self):
        row = dict(model="swap", seed="137", epoch="1", train_mse="1", validation_mae=".5",
                   stale_epochs="0", seconds="1", selected_checkpoint="True")
        checkpoint = dict(model="swap", seed=137, epochs_run=2, best_epoch=1, best_validation_mae=.5)
        with self.assertRaisesRegex(ValueError, "Missing"):
            verify_histories([row], [checkpoint], ["swap"], [137])


if __name__ == "__main__":
    unittest.main()
