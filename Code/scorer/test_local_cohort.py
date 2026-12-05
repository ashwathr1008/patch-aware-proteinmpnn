"""Scientific boundary and provenance checks for the resolved local cohort."""
import copy
import csv
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scorer.prepare_local_cohort import (
    FIELDS, MEMBER, aggregate_distinct, coverage_sample, local_region,
    read_raw_rows, reconcile_endpoint, register_endpoints, resolve_pair)


def raw_record(sequence, value, name="mutation", width=0.2):
    return {"name": name, "WT_name": "parent.pdb", "aa_seq": sequence,
            "dG_ML": str(value), "ddG_ML": "0.5", "deltaG": str(value),
            "deltaG_95CI": str(width), "deltaG_95CI_low": str(value - width / 2),
            "deltaG_95CI_high": str(value + width / 2)}


def fixture():
    a, b = "ACDEFGHIKLMN", "CADEFGHIKLMN"
    pair = {"pair_id": "pair", "parent_id": "parent.pdb", "reference_sequence": a,
            "variant_sequence": b, "reference_dG_ML": 2.0, "variant_dG_ML": 1.0,
            "measurement_id": {"reference": [2], "variant": [3]}, "ddg": 1.0,
            "pair_kind": "measured_swap"}
    parent = {"reference_sequence": a, "coordinates": [
        [[float(i), 0.0, 0.0] for _ in range(4)] for i in range(len(a))]}
    raw = {2: raw_record(a, 2.0, "reference"), 3: raw_record(b, 1.0, "variant")}
    definitions = register_endpoints([pair])
    endpoints = {key: reconcile_endpoint(key, value, raw) for key, value in definitions.items()}
    return pair, parent, raw, definitions, endpoints


class LocalCohortTests(unittest.TestCase):
    def test_exact_repeats_do_not_artificially_shrink_uncertainty(self):
        result = aggregate_distinct([(1.0, 0.2)] * 8)
        self.assertEqual(result["distinct_observations"], 1)
        self.assertEqual(result["collapsed_duplicates"], 7)
        self.assertAlmostEqual(result["full_interval_width"], 0.2)

    def test_consistent_replicates_and_conflicting_replicates(self):
        result = aggregate_distinct([(1.0, 0.2), (1.1, 0.2)])
        self.assertEqual(result["status"], "accepted")
        self.assertAlmostEqual(result["mean"], 1.05)
        self.assertAlmostEqual(result["full_interval_width"], math.sqrt(0.08) / 2)
        self.assertEqual(aggregate_distinct([(1.0, 0.1), (2.0, 0.1)])["status"], "conflicting_replicates")
        self.assertEqual(aggregate_distinct([(1.0, -0.1)])["status"], "invalid_interval_or_value")

    def test_raw_deltaG_dG_ML_disagreement_is_excluded_not_relabelled(self):
        pair, _, raw, definitions, _ = fixture()
        key = (pair["parent_id"], pair["reference_sequence"])
        raw[2]["deltaG"] = "2.05"
        result = reconcile_endpoint(key, definitions[key], raw)
        self.assertIn("raw_deltaG_dG_ML_discordance", result["reasons"])
        self.assertEqual(pair["reference_dG_ML"], 2.0)

    def test_duplicate_mean_change_is_excluded(self):
        key = ("parent.pdb", "ACDE")
        raw = {i + 2: raw_record("ACDE", value, width=1.0) for i, value in enumerate((1.0, 1.0, 1.2))}
        result = reconcile_endpoint(key, {"row_ids": (2, 3, 4), "source_mean": (1 + 1 + 1.2) / 3}, raw)
        self.assertEqual(result["reasons"], ["deduplicated_mean_disagrees_with_target"])

    def test_source_row_identity_and_mean_mismatch_fail_closed(self):
        pair, _, raw, definitions, _ = fixture()
        key = (pair["parent_id"], pair["reference_sequence"])
        raw[2]["WT_name"] = "different.pdb"
        with self.assertRaisesRegex(ValueError, "parent/sequence"):
            reconcile_endpoint(key, definitions[key], raw)
        raw[2]["WT_name"] = "parent.pdb"
        with self.assertRaisesRegex(ValueError, "endpoint mean"):
            reconcile_endpoint(key, dict(definitions[key], source_mean=99.0), raw)

    def test_sqlite_provenance_is_checked_against_raw(self):
        pair, _, raw, definitions, _ = fixture()
        key = (pair["parent_id"], pair["reference_sequence"])
        provenance = [{"name": "reference", "csv_row": 2, "dG_ML": 2.0, "ddG_ML": 0.5,
                       "interval_low": 1.9, "interval_high": 2.1}]
        database = {"dg": 2.0, "n": 1, "minimum": 2.0, "maximum": 2.0, "provenance": provenance}
        self.assertTrue(reconcile_endpoint(key, definitions[key], raw, database)["sqlite_verified"])
        database["provenance"][0]["interval_high"] = 5.0
        with self.assertRaisesRegex(ValueError, "SQLite source values"):
            reconcile_endpoint(key, definitions[key], raw, database)

    def test_interval_width_and_censoring_checks(self):
        pair, _, raw, definitions, _ = fixture()
        key = (pair["parent_id"], pair["reference_sequence"])
        raw[2]["deltaG_95CI"] = "0.8"
        self.assertIn("invalid_or_discordant_interval", reconcile_endpoint(key, definitions[key], raw)["reasons"])
        raw[2]["deltaG_95CI_low"] = "nan"
        self.assertIn("nonfinite_source_value_or_interval", reconcile_endpoint(key, definitions[key], raw)["reasons"])

    def test_resolved_threshold_is_strict_and_sign_reversal_preserves_region(self):
        pair, parent, _, _, endpoints = fixture()
        original = copy.deepcopy(pair)
        result, reasons = resolve_pair(pair, endpoints, parent, True)
        self.assertFalse(reasons)
        self.assertEqual(result["ddg"], 1.0)
        self.assertEqual(result["swapped_indices"], [0, 1])
        self.assertEqual(result["region_indices"], list(range(10)))
        self.assertEqual(pair, original)
        reverse = dict(pair, reference_sequence=pair["variant_sequence"], variant_sequence=pair["reference_sequence"],
                       reference_dG_ML=1.0, variant_dG_ML=2.0, ddg=-1.0,
                       measurement_id={"reference": [3], "variant": [2]})
        reversed_result, _ = resolve_pair(reverse, endpoints, parent, True)
        self.assertEqual(reversed_result["region_indices"], result["region_indices"])
        self.assertEqual(reversed_result["uncertainty"], result["uncertainty"])
        # Both endpoint widths 1/sqrt(2) put a unit effect exactly on the boundary.
        boundary = copy.deepcopy(endpoints)
        for record in boundary.values():
            record["full_interval_width"] = math.sqrt(0.5)
        self.assertEqual(resolve_pair(pair, boundary, parent, True)[1], ["unresolved"])

    def test_geometric_ties_and_invalid_background(self):
        pair, parent, _, _, _ = fixture()
        for atoms in parent["coordinates"]:
            atoms[1] = [0.0, 0.0, 0.0]
        self.assertEqual(local_region(parent, pair)["region_indices"], list(range(10)))
        bad = dict(pair, reference_sequence="ACDEYGHIKLMN", variant_sequence="CADEYGHIKLMN")
        with self.assertRaisesRegex(ValueError, "outside"):
            local_region(parent, bad)

    def test_parent_coverage_sampling_is_deterministic_and_preserves_rows(self):
        pairs = [{"pair_id": f"{pid}-{i}", "parent_id": pid, "ddg": i}
                 for pid in ("a", "b", "c") for i in range(10)]
        selected = coverage_sample(pairs, 12, {"a", "b", "c"}, 137)
        self.assertEqual(selected, coverage_sample(list(reversed(pairs)), 12, {"a", "b", "c"}, 137))
        self.assertEqual({p["parent_id"] for p in selected}, {"a", "b", "c"})
        self.assertEqual(len({p["pair_id"] for p in selected}), 12)
        self.assertTrue(all(p in pairs for p in selected))
        with self.assertRaisesRegex(ValueError, "cover"):
            coverage_sample(pairs, 12, {"a", "b", "c", "missing"}, 137)

    def test_csv_row_numbering_reads_exact_provenance_rows(self):
        pair, _, raw, definitions, _ = fixture()
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(raw.values())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(MEMBER, stream.getvalue())
            observed, record = read_raw_rows(path, definitions)
        self.assertEqual(observed, raw)
        self.assertEqual(record["referenced_rows"], 2)


if __name__ == "__main__":
    unittest.main()
