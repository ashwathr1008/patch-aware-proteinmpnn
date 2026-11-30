"""Portable verification and corruption tests; no model dependencies or inference."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("feature_verifier", HERE / "verify_published.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class PublishedAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audit = self.root / verifier.PREFIX / "feature_audit"
        shutil.copytree(HERE, self.audit, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / verifier.PREFIX / "sources", self.root / verifier.PREFIX / "sources")

    def change(self, name, callback):
        path = self.audit / name
        document = json.loads(path.read_text(encoding="utf-8"))
        callback(document)
        path.write_bytes((json.dumps(document, indent=2) + "\n").encode())
        # Refresh only this fixture's captured-byte digest, so semantic checks—not
        # merely an outer manifest hash—must detect the deliberate inconsistency.
        capture_path = self.audit / "verification_manifest.json"
        capture = json.loads(capture_path.read_text())
        capture["files"][name] = {key: value for key, value in verifier.hashes(path.read_bytes()).items()
                                   if key in ("sha256", "bytes")}
        capture_path.write_text(json.dumps(capture), encoding="utf-8")

    def test_fresh_snapshot_without_git_site_packages_or_writes(self):
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = subprocess.run([sys.executable, "-S", "-B", str(self.audit / "verify_published.py"),
                                 "--root", str(self.root)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["dimensions"], dict(a149=149, b173=173, c152=152, s3=3, s24=24))
        self.assertFalse(report["inventory_refreshed"])
        self.assertFalse(report["actual_run_artifacts_verified"])
        self.assertFalse(report["model_execution"])
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse((self.root / ".git").exists())

    def test_snapshot_source_corruption_rejected(self):
        path = self.root / verifier.PREFIX / "sources/kirti/train_three_heads.py"
        path.write_bytes(path.read_bytes() + b"\n# altered\n")
        with self.assertRaisesRegex(ValueError, "Pinned source hash differs"):
            verifier.verify(self.root)

    def test_obsolete_c152_coordinates_rejected(self):
        self.change("feature_audit.json", lambda data: data["dimensions"]["c152"].update(
            original_channel_indices=list(range(152))))
        with self.assertRaisesRegex(ValueError, "Channel selection differs: c152"):
            verifier.verify(self.root)

    def test_ast_rejects_wrong_three_summary_coordinates(self):
        source = "\n".join([
            "STATE_CHANNELS=128", "IDENTITY_CHANNELS=21", "NESTING_CHANNEL=170",
            "CHANNEL_SETS={'c152':list(range(152)), 's3':[170,171,172], 's24':list(range(149,173))}"])
        with self.assertRaisesRegex(ValueError, "C152 selects wrong summaries"):
            verifier.channel_selections(source)

    def test_ast_does_not_execute_arbitrary_calls(self):
        source = "STATE_CHANNELS=__import__('os').system('should never execute')"
        with self.assertRaisesRegex(ValueError, "Unsupported AST channel expression"):
            verifier.channel_selections(source)

    def test_changed_reported_metric_rejected(self):
        self.change("reported_endpoints.json", lambda data: data["arms"]["b173"]["heads"]
                    ["whole_chain_mean"]["learned"].update(family_macro_accuracy=0.999))
        with self.assertRaisesRegex(ValueError, "Selected aggregate endpoint values differ"):
            verifier.verify(self.root)

    def test_missing_pair_predictions_cannot_be_marked_obtained(self):
        self.change("feature_audit.json", lambda data: data["dimensions"]["a149"].update(
            pair_level_predictions_obtained=True))
        with self.assertRaisesRegex(ValueError, "Unavailable actual-run evidence marked obtained"):
            verifier.verify(self.root)

    def test_s3_cannot_be_marked_reported(self):
        self.change("feature_audit.json", lambda data: data["dimensions"]["s3"].update(
            reported_aggregate_present=True))
        with self.assertRaisesRegex(ValueError, "Aggregate availability differs: s3"):
            verifier.verify(self.root)

    def test_missing_artifact_request_cannot_be_dropped(self):
        self.change("artifact_inventory.json", lambda data: data["unavailable"].pop())
        with self.assertRaisesRegex(ValueError, "Missing-artifact request list differs"):
            verifier.verify(self.root)

    def test_dated_inventory_bytes_are_preserved(self):
        path = self.audit / "artifact_inventory.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Captured audit bytes differ"):
            verifier.verify(self.root)

    def test_source_defaults_cannot_be_claimed_saved_configuration(self):
        self.change("source_defined_settings.json", lambda data: data.update(status="ACTUAL_SAVED_CONFIG"))
        with self.assertRaisesRegex(ValueError, "Source settings mislabeled"):
            verifier.verify(self.root)

    def test_continuous_channel_classification_is_checked(self):
        self.change("feature_audit.json", lambda data: data["dimensions"]["s3"].update(
            continuous_positions_after_slice=[]))
        with self.assertRaisesRegex(ValueError, "Preprocessing positions differ: s3"):
            verifier.verify(self.root)


if __name__ == "__main__":
    unittest.main()
