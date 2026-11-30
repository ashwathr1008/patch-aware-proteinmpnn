"""Analytic validation-only report fixtures: recovery, no recovery and corruption."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from verify_published import REGISTRY, derive_run, derive_report, digest, summary_csv, verify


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
    def test_crlf_source_normalizes_to_lf_with_separate_hashes_and_no_source_change(self):
        from publish_duration_results import copy_text_lf
        with tempfile.TemporaryDirectory() as temp:
            source, public = Path(temp) / "source.json", Path(temp) / "public.json"
            source_bytes = b'{\r\n  "mae": 0.5323811284616823,\r\n  "note": "escaped\\r\\nvalue"\r\n}\r\n'
            source.write_bytes(source_bytes)
            raw_hash = digest(source)
            copy_text_lf(source, public)
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(digest(source), raw_hash)
            self.assertNotEqual(digest(public), raw_hash)
            self.assertNotIn(b"\r\n", public.read_bytes())
            self.assertEqual(json.loads(source.read_bytes()), json.loads(public.read_bytes()))

    def test_portable_bundle_verifies_without_source_tree_or_checkpoints(self):
        def write(path, data):
            path.write_bytes((json.dumps(data, indent=2) + "\n").encode())
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            write(bundle / "protocol.json", {"validation_only": True})
            write(bundle / "signature.json", {"protocol_sha256": digest(bundle / "protocol.json")})
            registry = {}
            for model, seed in REGISTRY:
                path = bundle / "runs" / model / f"seed-{seed}"
                path.mkdir(parents=True)
                history, prefix, selected, original, complete = fixture(seed == 137)
                complete.update(model=model, seed=seed)
                for name, value in (("history.json", history), ("original_history.json", prefix),
                    ("validation_metrics.json", selected), ("original_validation_metrics.json", original), ("complete.json", complete)):
                    write(path / name, value)
                config = {k: complete[k] for k in ("model", "seed", "best_epoch", "best_validation_mae", "epochs_run")}
                config.update(early_stopping_enabled=False, test_used_for_selection=False, maximum_epochs=30)
                write(path / "config.json", config)
                registry[f"{model}/seed-{seed}"] = dict(completion=complete, original_state_validated=True,
                    continuation_optimizer_and_selected_state_validated=True,
                    selected_tensor_state_changed=complete["best_epoch"] > 9,
                    source_artifact_sha256={f: digest(path / ("original_" + f)) for f in ("history.json", "validation_metrics.json")},
                    continuation_artifact_sha256={f: digest(path / f) for f in ("history.json", "validation_metrics.json")},
                    public_evidence_sha256={f: digest(path / f) for f in ("history.json", "validation_metrics.json",
                        "original_history.json", "original_validation_metrics.json")})
            report = derive_report(bundle)
            write(bundle / "report.json", report)
            (bundle / "summary.csv").write_text(summary_csv(report), encoding="utf-8", newline="")
            write(bundle / "manifest.json", dict(validation_only=True, tests_scored=False, source_runs=registry,
                files={p.relative_to(bundle).as_posix(): digest(p) for p in bundle.rglob("*") if p.is_file()}))
            fresh = Path(temp) / "fresh-clone"
            shutil.copytree(bundle, fresh)
            self.assertTrue(bundle.resolve().is_relative_to(Path(temp).resolve()))
            shutil.rmtree(bundle)
            actual = verify(fresh)
            self.assertEqual(actual["means_by_condition"]["swap"]["improved_seeds"], 1)
            self.assertFalse(list(fresh.rglob("*.pt")))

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
