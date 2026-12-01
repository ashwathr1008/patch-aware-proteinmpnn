import copy
import json
from pathlib import Path
import tempfile
import unittest

from analyze import (HEADS, SEEDS, completion_gate, digest, expected_runs, prediction_values,
                     score, verify_frozen_parity, verify_history, write_json)


def fixture_run(directory):
    signature = dict(plan=dict(seeds=list(SEEDS)), q_orientation="variant_minus_reference_stability")
    metrics = dict(family_macro_accuracy=.75, ranking_loss=.3, mae=.2)
    selection = dict(signature=signature, runs={}, selected={o: HEADS[0] for o in ("regression", "ranking")},
                     mean_validation={o: {h: metrics["mae" if o == "regression" else "family_macro_accuracy"]
                                          for h in HEADS} for o in ("regression", "ranking")}, test_opened=False,
                     primary_head="local_mean", primary_objective="ranking")
    for run_id in expected_runs():
        _, objective, head, seed = run_id.split("/")
        seed = int(seed.removeprefix("seed-"))
        folder = directory / run_id
        folder.mkdir(parents=True)
        (folder / "head.pt").write_bytes(b"synthetic checkpoint")
        write_json(folder / "validation_metrics.json", dict(metrics=metrics))
        complete = dict(signature=signature, condition="swap", objective=objective, head=head, seed=seed,
                        control=False, head_sha256=digest(folder / "head.pt"),
                        validation_sha256=digest(folder / "validation_metrics.json"), epochs_run=1,
                        best_epoch=1, validation=metrics)
        write_json(folder / "complete.json", complete)
        write_json(folder / "config.json", dict(test_used_for_selection=False,
            backbone_digest_before="frozen", backbone_digest_after="frozen", head_nonzero_gradient_verified=True,
            input_width=173, feature_standardization="none", parameters=15360,
            units="dimensionless" if objective == "ranking" else "kcal/mol"))
        write_json(folder / "history.json", [dict(epoch=1, seconds=1., train_loss=.3,
            validation=metrics, sampling_sha256="matched")])
        write_json(folder / "signature.json", signature)
        for name in ("config.json", "history.json", "signature.json"):
            complete[name.replace(".json", "_sha256")] = digest(folder / name)
        write_json(folder / "complete.json", complete)
        selection["runs"][run_id] = complete
    write_json(directory / "selection.json", selection)
    write_json(directory / "test_results.json", dict(signature=signature,
        selection_sha256=digest(directory / "selection.json"), selected=selection["selected"],
        primary_head="local_mean",
        results={key: metrics for key in expected_runs() + ["frozen"]}))
    return selection


def fixture_predictions(regression=True):
    truth = {str(i): dict(pair_id=str(i), parent_id="p" + str(i // 20), hssp_family="f" + str(i // 20),
        component="c" + str(i // 20), target=(i % 20 + 1) / 10,
        restores_wild_type=False, swapped_indices="0 1", region_indices="0 1 2") for i in range(40)}
    values = {key: row["target"] - .1 for key, row in truth.items()}
    metrics = score(truth, values, regression)[0]
    native_metrics = dict(family_macro_accuracy=metrics["parent_then_family_accuracy"],
        ranking_loss=metrics["ranking_loss"], median_within_parent_spearman=metrics["median_within_parent_spearman"])
    if regression:
        native_metrics.update(mae=metrics["mae"], rmse=metrics["rmse"])
    predictions = [dict(pair_id=key, parent_id=row["parent_id"], family=row["hssp_family"],
        component=row["component"], target=row["target"], d=-row["target"], q=-values[key],
        prediction=values[key], restores_wild_type=False, swapped_indices=[0, 1], region_indices=[0, 1, 2])
        for key, row in truth.items()]
    return truth, values, dict(metrics=native_metrics, predictions=predictions)


class AnalysisTests(unittest.TestCase):
    def test_gate_accepts_exact_fit_matrix_and_checks_checkpoint_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            fixture_run(path)
            _, _, _, registry, _, _ = completion_gate(path)
            self.assertEqual(len(registry), 12)
            (path / expected_runs()[0] / "head.pt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Selected artifact changed"):
                completion_gate(path)

    def test_incomplete_gate_rejects_before_opening_invalid_test_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            selection = fixture_run(path)
            selection["runs"].pop(expected_runs()[-1])
            write_json(path / "selection.json", selection)
            (path / "test_results.json").write_text("THIS IS NOT JSON", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "All twelve"):
                completion_gate(path)

    def test_sampling_mismatch_and_false_pretest_selection_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            selection = fixture_run(path)
            history = path / "swap/ranking/local_mean/seed-137/history.json"
            rows = json.loads(history.read_text())
            rows[0]["sampling_sha256"] = "different"
            write_json(history, rows)
            with self.assertRaisesRegex(ValueError, "Sealed training evidence changed"):
                completion_gate(path)
            run_id = "swap/ranking/local_mean/seed-137"
            selection["runs"][run_id]["history_sha256"] = digest(history)
            write_json(history.parent / "complete.json", selection["runs"][run_id])
            write_json(path / "selection.json", selection)
            with self.assertRaisesRegex(ValueError, "different pair/order schedules"):
                completion_gate(path)
            selection["test_opened"] = True
            write_json(path / "selection.json", selection)
            with self.assertRaisesRegex(ValueError, "before test"):
                completion_gate(path)

    def test_canonical_score_orientation_and_missing_pair_detection(self):
        truth, expected, record = fixture_predictions()
        values, metrics, _, _ = prediction_values(record, truth, "regression")
        self.assertEqual(values, expected)
        self.assertAlmostEqual(metrics["mae"], .1)
        bad = copy.deepcopy(record)
        bad["predictions"][0]["d"] = 1
        with self.assertRaisesRegex(ValueError, "native target sign"):
            prediction_values(bad, truth, "regression")
        bad = copy.deepcopy(record)
        bad["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            prediction_values(bad, truth, "regression")

    def test_mask_mismatch_is_not_hidden_by_identical_predictions(self):
        truth, _, record = fixture_predictions()
        record["predictions"][0]["region_indices"] = [0, 1, 3]
        with self.assertRaisesRegex(ValueError, "mask/site"):
            prediction_values(record, truth, "regression")

    def test_frozen_parity_rejects_decision_drift_even_below_numeric_tolerance(self):
        truth, values, _ = fixture_predictions()
        self.assertTrue(verify_frozen_parity(values, values, truth)["identical_ranking_decisions"])
        altered = dict(values)
        altered["0"] = 2e-8  # historical value is a tie, new value is a positive preference
        with self.assertRaisesRegex(ValueError, "decisions changed"):
            verify_frozen_parity(altered, values, truth)
        altered["0"] = .1
        with self.assertRaisesRegex(ValueError, "scores differ"):
            verify_frozen_parity(altered, values, truth)

    def test_ranking_tie_break_checkpoint_uses_validation_hinge(self):
        rows = [dict(epoch=i, seconds=1., train_loss=.5,
                     validation=dict(family_macro_accuracy=a, ranking_loss=h))
                for i, a, h in ((1, .7, .3), (2, .7, .2), (3, .69, .1))]
        complete = dict(epochs_run=3, best_epoch=2, validation=rows[1]["validation"])
        verify_history(rows, complete, "ranking")
        complete.update(best_epoch=3, validation=rows[2]["validation"])
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            verify_history(rows, complete, "ranking")


if __name__ == "__main__":
    unittest.main()
