"""Exercise the real command and dataset validator with workspace-local PDB fixtures."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = "ACDEFGHIKLMN"
AA3 = dict(zip("ACDEFGHIKLMN", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN".split()))
FIELDS = ("condition", "split", "pair_id", "parent_id", "swapped_indices", "region_indices")


def swapped(i, j):
    sequence = list(NATIVE)
    sequence[i], sequence[j] = sequence[j], sequence[i]
    return "".join(sequence)


class MaskCommandTests(unittest.TestCase):
    def setUp(self):
        # Both fixtures and the validator's temporary staged PDB stay in the workspace.
        self.directory = tempfile.TemporaryDirectory(prefix="mask-cli-fixture-", dir=HERE)
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        (self.path / "tmp").mkdir()
        lines = []
        serial = 0
        for index, residue in enumerate(NATIVE, start=1):
            for atom in ("N", "CA", "C", "O"):
                serial += 1
                lines.append("ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s"
                             % (serial, atom, AA3[residue], index, float(index - 1), 0., 0., 1., 0., atom[0]))
        self.pdb = self.path / "parent.pdb"
        self.pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
        parent = {"parent_id": "P", "reference_sequence": NATIVE, "homology_group": "P",
                  "split": "train", "chain": "A", "pdb_path": "parent.pdb",
                  "pdb_sha256": hashlib.sha256(self.pdb.read_bytes()).hexdigest()}
        variants = [("train_swap", swapped(1, 3)),
                    ("single", NATIVE[:9] + "A" + NATIVE[10:]),
                    ("held_swap", swapped(8, 11))]
        pairs = [{"pair_id": name, "parent_id": "P", "reference_sequence": NATIVE,
                  "variant_sequence": variant, "ddg": 1.0, "label_kind": "experimental_ddg",
                  "measurement_id": {"reference": [1], "variant": [i + 2]}, "pair_kind": "measured_swap"}
                 for i, (name, variant) in enumerate(variants)]
        self.manifest = {"schema_version": 1, "homology": {"method": "synthetic", "parameters": {"fixture": True},
                                                         "audit_source": "CLI regression fixture"},
                         "quality_policy": "synthetic complete backbones", "label_source": "synthetic fixture",
                         "sign_convention": "positive_destabilizing", "units": "kcal/mol",
                         "parents": [parent], "pairs": pairs}
        self.pool = {"pairs": copy.deepcopy(pairs[:2])}
        self.members = [
            {"condition": "swap", "split": "train", "pair_id": "train_swap", "parent_id": "P",
             "swapped_indices": "[1, 3]", "region_indices": json.dumps(list(range(10)))},
            {"condition": "swap", "split": "validation", "pair_id": "held_swap", "parent_id": "P",
             "swapped_indices": "[8, 11]", "region_indices": json.dumps(list(range(2, 12)))},
            {"condition": "mixed", "split": "validation", "pair_id": "held_swap", "parent_id": "P",
             "swapped_indices": "[8, 11]", "region_indices": json.dumps(list(range(2, 12)))},
            {"condition": "mixed", "split": "train", "pair_id": "single", "parent_id": "P",
             "swapped_indices": "", "region_indices": ""}]
        self.output = self.path / "masks.json"

    def run_cli(self, expected=3):
        manifest_path, pool_path, members_path = (self.path / name for name in ("manifest.json", "pool.json", "members.csv"))
        manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        pool_path.write_text(json.dumps(self.pool), encoding="utf-8")
        with members_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.members)
        command = [sys.executable, "-S", "-B", str(HERE / "build_masks.py"), "--manifest", str(manifest_path),
                   "--pool", str(pool_path), "--members", str(members_path), "--output", str(self.output)]
        if expected is not None:
            command += ["--expected-recorded-masks", str(expected)]
        env = dict(os.environ, TEMP=str(self.path / "tmp"), TMP=str(self.path / "tmp"), TMPDIR=str(self.path / "tmp"))
        return subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)

    def assert_refused(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(message, result.stdout + result.stderr)
        self.assertFalse(self.output.exists(), "Failed acceptance must not publish a partial mask file")

    def test_default_code_path_loads_real_dataset_and_checks_heldout_pairs(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        got = json.loads(self.output.read_text())
        self.assertEqual(set(got["masks"]), {"train_swap", "single"})
        self.assertEqual(got["masks"]["train_swap"], {"changed_sites": [1, 3], "region_indices": list(range(10))})
        self.assertEqual(got["masks"]["single"], {"changed_sites": [9], "region_indices": list(range(2, 12))})
        self.assertIn("3 expected rows, 3 checked, 0 mismatched", result.stdout)

    def test_production_default_does_not_accept_a_truncated_cohort(self):
        self.assert_refused(self.run_cli(expected=None), "expected 30082 rows")

    def test_missing_heldout_manifest_pair_is_a_failed_gate(self):
        self.manifest["pairs"].pop()
        self.assert_refused(self.run_cli(), "missing 2")

    def test_missing_recorded_parent_is_a_failed_gate(self):
        self.members[1]["parent_id"] = "absent"
        self.assert_refused(self.run_cli(), "missing 1")

    def test_blank_expected_mask_cannot_be_silently_skipped(self):
        self.members[0]["region_indices"] = ""
        self.assert_refused(self.run_cli(), "missing 1")

    def test_header_only_membership_cannot_pass_vacuously(self):
        self.members = []
        self.assert_refused(self.run_cli(), "found 0")

    def test_missing_entire_membership_row_is_detected(self):
        self.members.pop(1)
        self.assert_refused(self.run_cli(), "found 2")

    def test_duplicate_membership_cannot_replace_a_missing_row(self):
        self.members[1] = copy.deepcopy(self.members[0])
        self.assert_refused(self.run_cli(), "duplicate membership row")

    def test_mismatched_mask_preserves_an_existing_output(self):
        self.members[0]["region_indices"] = "[0, 1, 2]"
        self.output.write_text("previous valid output", encoding="utf-8")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mismatched 1", result.stderr)
        self.assertEqual(self.output.read_text(), "previous valid output")

    def test_invalid_pool_mask_refuses_partial_output(self):
        invalid = copy.deepcopy(self.manifest["pairs"][0])
        invalid.update(pair_id="unchanged", variant_sequence=NATIVE)
        self.manifest["pairs"].append(invalid)
        self.pool["pairs"].append(copy.deepcopy(invalid))
        self.assert_refused(self.run_cli(), "incomplete pool masks: 2 of 3")

    def test_duplicate_pool_ids_are_rejected(self):
        self.pool["pairs"].append(copy.deepcopy(self.pool["pairs"][0]))
        self.assert_refused(self.run_cli(), "duplicate pool pair")

    def test_pool_endpoint_must_match_its_manifest_identity(self):
        self.pool["pairs"][0]["variant_sequence"] = swapped(0, 2)
        self.assert_refused(self.run_cli(), "differs from the manifest")

    def test_real_loader_rejects_a_backbone_checksum_mismatch(self):
        self.manifest["parents"][0]["pdb_sha256"] = "0" * 64
        self.assert_refused(self.run_cli(), "Backbone checksum mismatch")

    def test_recorded_parent_must_match_pair_even_with_identical_geometry(self):
        other = dict(self.manifest["parents"][0], parent_id="Q", homology_group="Q")
        self.manifest["parents"].append(other)
        self.members[1]["parent_id"] = "Q"
        self.assert_refused(self.run_cli(), "recorded parent differs")

    def test_malformed_recorded_mask_is_rejected(self):
        self.members[0]["region_indices"] = "not JSON"
        self.assert_refused(self.run_cli(), "mismatched 1")

    def test_empty_pool_is_rejected(self):
        self.pool["pairs"] = []
        self.assert_refused(self.run_cli(), "pool is empty")

    def test_zero_expected_count_cannot_disable_the_gate(self):
        self.assert_refused(self.run_cli(expected=0), "must be positive")


if __name__ == "__main__":
    unittest.main()
