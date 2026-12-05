"""Regression tests for indirect leakage, fixed cohorts and label-blind splitting."""
from collections import Counter
import copy
from itertools import combinations, permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scorer.prepare_family_split import (
    assign_components, build_components, pair_fingerprint, prepare, prove_isolation)


def fixture():
    """Distinct residue multisets prevent accidental overlap in unrelated families."""
    parents, pairs, membership = [], [], {}
    for i, letters in enumerate(list(combinations("ACDEFGHIKLMNPQRSTVWY", 4))[:16]):
        pid, reference = f"p{i:02}.pdb", "".join(letters)
        parents.append({"parent_id": pid, "reference_sequence": reference,
                        "homology_group": f"old{i:02}", "split": "train",
                        "pdb_path": f"structures/{i}.pdb", "pdb_sha256": f"digest{i}", "chain": "A"})
        membership[f"p{i:02}"] = f"hssp{i:02}"
        for j, variant in enumerate(list(permutations(reference))[1:11]):
            pairs.append({"pair_id": f"{i:02}-swap-{j:02}", "parent_id": pid,
                          "reference_sequence": reference, "variant_sequence": "".join(variant),
                          "ddg": (i - j) / 10, "label_kind": "experimental_ddg",
                          "measurement_id": f"measurement-{i}-{j}", "pair_kind": "reference_variant"})
        ordinary = "Y" + reference[1:]
        pairs.append({"pair_id": f"{i:02}-ordinary", "parent_id": pid,
                      "reference_sequence": reference, "variant_sequence": ordinary,
                      "ddg": 1.5, "label_kind": "experimental_ddg",
                      "measurement_id": f"ordinary-{i}", "pair_kind": "reference_variant"})
    manifest = {"schema_version": 1, "parents": parents, "pairs": pairs,
                "homology": {"parameters": {"minimum_similarity": 0.4}},
                "label_source": "synthetic fixture", "quality_policy": "test only",
                "units": "kcal/mol", "sign_convention": "positive_destabilizing"}
    return manifest, {"membership": membership, "settings": {"candidate_quantile": 0.8}}


class FamilySplitTests(unittest.TestCase):
    def test_excluded_parent_remains_a_transitive_bridge(self):
        source, hssp = fixture()
        # p00 -- inherited group -- excluded p01 -- shared endpoint -- p02
        # p02 -- HSSP family -- p03. All four must remain one component.
        source["parents"][1]["homology_group"] = source["parents"][0]["homology_group"]
        del hssp["membership"]["p01"]
        source["pairs"].append({"pair_id": "bridge", "parent_id": "p01.pdb",
                                "reference_sequence": source["parents"][1]["reference_sequence"],
                                "variant_sequence": source["parents"][2]["reference_sequence"], "ddg": 0.1})
        hssp["membership"]["p03"] = hssp["membership"]["p02"]
        graph = build_components(source, hssp)
        self.assertNotIn("p01.pdb", graph["eligible"])
        self.assertEqual(len({graph["component_of"][f"p{i:02}.pdb"] for i in range(4)}), 1)
        self.assertEqual(next(r["reasons"] for r in graph["excluded"] if r["parent_id"] == "p01.pdb"),
                         ["not_covered_by_hssp"])
        outputs, audit, _ = prepare(source, hssp, Path("."), train_pairs=20,
                                    validation_pairs=5, test_pairs=5)
        self.assertNotIn("p01.pdb", {p["parent_id"] for p in outputs["mixed"]["parents"]})
        mapping = {p["parent_id"]: p for p in audit["parent_mapping"]}
        self.assertEqual(len({mapping[p]["new_split"] for p in ("p00.pdb", "p02.pdb", "p03.pdb")}), 1)

    def test_inherited_group_can_merge_distinct_hssp_families(self):
        source, hssp = fixture()
        source["parents"][0]["homology_group"] = source["parents"][1]["homology_group"]
        graph = build_components(source, hssp)
        self.assertNotEqual(hssp["membership"]["p00"], hssp["membership"]["p01"])
        self.assertEqual(graph["component_of"]["p00.pdb"], graph["component_of"]["p01.pdb"])

    def test_exact_variant_overlap_is_a_link(self):
        source, hssp = fixture()
        source["pairs"].append({"pair_id": "cross_parent_endpoint", "parent_id": "p00.pdb",
                                "reference_sequence": source["parents"][0]["reference_sequence"],
                                "variant_sequence": source["parents"][1]["reference_sequence"], "ddg": 9})
        graph = build_components(source, hssp)
        self.assertEqual(graph["component_of"]["p00.pdb"], graph["component_of"]["p01.pdb"])
        self.assertTrue(any(edge["reason"] == "exact_sequence" for edge in graph["edges"]))

    def test_pair_reversal_preserves_connectivity_and_digest_covers_targets(self):
        source, hssp = fixture()
        reversed_source = copy.deepcopy(source)
        for pair in reversed_source["pairs"]:
            pair["reference_sequence"], pair["variant_sequence"] = pair["variant_sequence"], pair["reference_sequence"]
            pair["ddg"] = -pair["ddg"]
        self.assertEqual(build_components(source, hssp)["component_of"],
                         build_components(reversed_source, hssp)["component_of"])
        original_digest = pair_fingerprint(source["pairs"])
        self.assertEqual(original_digest, pair_fingerprint(reversed(source["pairs"])))
        self.assertNotEqual(original_digest, pair_fingerprint(reversed_source["pairs"]))
        changed_target = copy.deepcopy(source["pairs"])
        changed_target[0]["ddg"] += 0.01
        self.assertNotEqual(original_digest, pair_fingerprint(changed_target))

    def test_labels_predictions_and_old_split_do_not_drive_new_split_or_sampling(self):
        source, hssp = fixture()
        changed = copy.deepcopy(source)
        for pair in changed["pairs"]:
            pair["ddg"] = 1234 - pair["ddg"] * 17
            pair["old_prediction"] = -999
        for parent in changed["parents"]:
            parent["split"] = "test"
        a, _, _ = prepare(source, hssp, Path("."), train_pairs=20, validation_pairs=5, test_pairs=5)
        b, _, _ = prepare(changed, hssp, Path("."), train_pairs=20, validation_pairs=5, test_pairs=5)
        for name in a:
            self.assertEqual([(p["parent_id"], p["split"], p["homology_group"]) for p in a[name]["parents"]],
                             [(p["parent_id"], p["split"], p["homology_group"]) for p in b[name]["parents"]])
            self.assertEqual([p["pair_id"] for p in a[name]["pairs"]], [p["pair_id"] for p in b[name]["pairs"]])

    def test_input_order_does_not_change_assignments_or_samples(self):
        source, hssp = fixture()
        reordered = dict(source, parents=list(reversed(source["parents"])), pairs=list(reversed(source["pairs"])))
        a, _, _ = prepare(source, hssp, Path("."), train_pairs=20, validation_pairs=5, test_pairs=5)
        b, _, _ = prepare(reordered, hssp, Path("."), train_pairs=20, validation_pairs=5, test_pairs=5)
        self.assertEqual(a, b)

    def test_matched_cohort_equal_training_counts_and_identical_holdout_records(self):
        source, hssp = fixture()
        original = copy.deepcopy(source)
        outputs, _, summary = prepare(source, hssp, Path("."), train_pairs=0,
                                      validation_pairs=5, test_pairs=5)
        a, b = outputs["swap_only"], outputs["mixed"]
        self.assertEqual(a["parents"], b["parents"])
        split_of = {p["parent_id"]: p["split"] for p in a["parents"]}
        for split in ("validation", "test"):
            self.assertEqual([p for p in a["pairs"] if split_of[p["parent_id"]] == split],
                             [p for p in b["pairs"] if split_of[p["parent_id"]] == split])
        self.assertEqual(Counter(split_of[p["parent_id"]] for p in a["pairs"]),
                         Counter(split_of[p["parent_id"]] for p in b["pairs"]))
        self.assertEqual(summary["training_swap_counts"]["swap_only"], summary["pool_counts"]["swap"]["train"])
        self.assertLess(summary["training_swap_counts"]["mixed"], summary["training_swap_counts"]["swap_only"])
        originals = {p["pair_id"]: p for p in source["pairs"]}
        for output in outputs.values():
            self.assertTrue(all(p == originals[p["pair_id"]] for p in output["pairs"]))
        self.assertEqual(source, original)

    def test_unknown_homology_is_excluded_even_with_inherited_link(self):
        source, hssp = fixture()
        del hssp["membership"]["p00"]
        source["parents"][0]["homology_group"] = source["parents"][1]["homology_group"]
        graph = build_components(source, hssp)
        self.assertNotIn("p00.pdb", graph["eligible"])
        self.assertEqual(graph["component_of"]["p00.pdb"], graph["component_of"]["p01.pdb"])

    def test_isolation_audit_detects_bad_family_and_sequence_assignments(self):
        source, hssp = fixture()
        mapping = {p["parent_id"]: p["parent_id"] for p in source["parents"]}
        assignment = {pid: ("train" if pid == "p00.pdb" else "test") for pid in mapping}
        hssp["membership"]["p01"] = hssp["membership"]["p00"]
        with self.assertRaisesRegex(ValueError, "hssp_family crosses"):
            prove_isolation(source, set(mapping), mapping, assignment, hssp["membership"])
        hssp["membership"]["p01"] = "other_family"
        source["pairs"].append({"parent_id": "p00.pdb", "reference_sequence": "ACDE",
                                "variant_sequence": source["parents"][1]["reference_sequence"]})
        with self.assertRaisesRegex(ValueError, "sequence crosses"):
            prove_isolation(source, set(mapping), mapping, assignment, hssp["membership"])

    def test_insufficient_pool_fails_instead_of_changing_seed(self):
        source, hssp = fixture()
        with self.assertRaisesRegex(ValueError, "Insufficient common_validation"):
            prepare(source, hssp, Path("."), validation_pairs=9999, test_pairs=5)
        with self.assertRaisesRegex(ValueError, "At least three"):
            assign_components({"one": ["a", "b"]}, {"a", "b"})

    def test_corrupt_metadata_and_duplicate_pairs_are_rejected(self):
        source, hssp = fixture()
        bad = dict(hssp, clusters={"wrong": list(hssp["membership"])})
        with self.assertRaisesRegex(ValueError, "membership and clusters disagree"):
            build_components(source, bad)
        source["pairs"].append(copy.deepcopy(source["pairs"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate source pair"):
            build_components(source, hssp)


if __name__ == "__main__":
    unittest.main()
