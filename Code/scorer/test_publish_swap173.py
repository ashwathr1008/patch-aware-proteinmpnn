import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("publish_swap173", Path(__file__).with_name("publish_swap173.py"))
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class PublicationTests(unittest.TestCase):
    def test_only_complete_verified_prespecified_fit_can_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "Results/swap173-20261201"
            fit = run / "swap/regression/local_mean/seed-137"
            fit.mkdir(parents=True)
            for name in m.FIT_FILES:
                (fit / name).write_text("test")
            complete = {"head_sha256": m.digest(fit / "head.pt"),
                        "validation_sha256": m.digest(fit / "validation_metrics.json")}
            (fit / "complete.json").write_text(json.dumps(complete))
            with patch.object(m, "RUN", run):
                paths = m.fit_paths(fit)
                self.assertEqual(set(p.name for p in paths), set(m.FIT_FILES) | {"publication.json"})
                self.assertEqual(json.loads((fit / "publication.json").read_text())["files"]["last.pt"]["sha256"], m.digest(fit / "last.pt"))
                (fit / "head.pt").write_text("changed")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    m.fit_paths(fit)
                with self.assertRaises(ValueError):
                    m.fit_paths(Path(tmp) / "elsewhere")

    def test_unrelated_staged_changes_are_not_committed(self):
        from types import SimpleNamespace
        with patch.object(m, "git", side_effect=[SimpleNamespace(stdout=m.BRANCH), SimpleNamespace(stdout="unrelated.txt\n")]) as mock:
            with self.assertRaisesRegex(ValueError, "Unexpected staged"):
                m.publish([], "test")
            self.assertEqual(mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
