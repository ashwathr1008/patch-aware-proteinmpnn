"""Analytic validation-only report fixtures: recovery, no recovery and corruption."""
import copy
import unittest
from verify_published import derive_run


def fixture(recover=True):
    history = [dict(epoch=e, train_mse=1 / e, validation_mae=1. if e == 1 else 1.2,
                    stale_epochs=e - 1, seconds=.5) for e in range(1, 31)]
    if recover:
        history[19]["validation_mae"] = .8
    prefix = copy.deepcopy(history[:9])
    def predictions(value):
        return dict(all={"mae": value}, predictions=[dict(pair_id=str(i), parent_id="p", target=0.,
                    is_swap=True, prediction=value) for i in range(1500)])
    original = predictions(1.)
    selected = predictions(.8) if recover else copy.deepcopy(original)
    complete = dict(model="swap", seed=137, epochs_run=30, tests_scored=False, original_prefix_unchanged=True,
                    original_updates=5697, total_updates=18990, best_epoch=20 if recover else 1,
                    best_validation_mae=.8 if recover else 1.)
    return history, prefix, selected, original, complete


class PublicationTests(unittest.TestCase):
    def test_late_recovery_and_nonrecovery_are_reported_exactly(self):
        result = derive_run("swap", 137, *fixture())
        self.assertEqual(result["continued_best_epoch"], 20)
        self.assertTrue(result["selected_checkpoint_changed"])
        self.assertAlmostEqual(result["best_mae_change"], -.2)
        self.assertEqual(result["added_epochs_beating_original"], 1)
        self.assertEqual(result["additional_updates"], 13293)
        result = derive_run("swap", 137, *fixture(False))
        self.assertEqual(result["continued_best_epoch"], 1)
        self.assertFalse(result["selected_checkpoint_changed"])
        self.assertEqual(result["best_mae_change"], 0.)
        self.assertEqual(result["added_best_epoch"], 10)
        self.assertEqual(result["added_epochs_beating_original"], 0)

    def test_changed_prefix_selection_and_validation_truth_fail(self):
        values = fixture()
        values[0][0]["validation_mae"] += .1
        with self.assertRaisesRegex(ValueError, "prefix"):
            derive_run("swap", 137, *values)
        values = fixture()
        values[-1]["best_epoch"] = 30
        with self.assertRaisesRegex(ValueError, "Selected epoch"):
            derive_run("swap", 137, *values)
        values = fixture()
        values[2]["predictions"][0]["target"] = 1
        with self.assertRaisesRegex(ValueError, "identity/target"):
            derive_run("swap", 137, *values)

    def test_missing_epoch_or_changed_validation_prediction_fails(self):
        values = fixture()
        values[0].pop()
        with self.assertRaisesRegex(ValueError, "thirty epochs"):
            derive_run("swap", 137, *values)
        values = fixture()
        values[2]["predictions"][0]["prediction"] = 10
        with self.assertRaisesRegex(ValueError, "Numerical summary"):
            derive_run("swap", 137, *values)
        values = fixture()
        values[-1]["tests_scored"] = True
        with self.assertRaisesRegex(ValueError, "test-isolation"):
            derive_run("swap", 137, *values)


if __name__ == "__main__":
    unittest.main()
