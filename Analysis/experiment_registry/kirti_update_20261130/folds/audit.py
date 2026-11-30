"""Audit published Kirti campaign records and S3 saved prediction assignments."""
import argparse
import ast
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PRIOR = ROOT / "Analysis/experiment_registry/fold_audit/audit.py"
spec = importlib.util.spec_from_file_location("prior_fold_audit", PRIOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
COMMIT = "3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa"
ARMS = ("a149", "b173", "c152", "d25", "d25-stepcoupled", "d50",
        "d50-stepcoupled", "e128", "s24", "s3")


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_driver_rules(path, records):
    """Check compact Git-extracted rules against their hashes and pinned source.

    Full source-file hashes and Git blob IDs allow independent Git verification.
    This portable check itself does not fetch source or attest execution.
    """
    evidence = json.loads(Path(path).read_text())
    tree = ast.parse((ROOT / "Analysis/experiment_registry/sources/kirti/train_patch_head.py").read_text())
    expected = {node.name: sha_text(ast.dump(node, include_attributes=False)) for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in ("partition", "subsample_within_family")}
    for driver in evidence["drivers"]:
        if {f["name"] for f in driver["functions"]} != set(expected):
            raise ValueError("Incomplete driver rule evidence")
        for function in driver["functions"]:
            node = ast.parse(function["source"]).body[0]
            actual = sha_text(ast.dump(node, include_attributes=False))
            if actual != function["ast_sha256"] or actual != expected[function["name"]]:
                raise ValueError("Driver rule differs from hash or pinned rule")
    commits = [driver["driver_commit"] for driver in evidence["drivers"]]
    if any(sum(commit.startswith(r["driver_commit"]) for commit in commits) != 1 for r in records.values()):
        raise ValueError("Missing or ambiguous declared driver commit")
    return {"declared_driver_commits": commits, "partition_and_fraction_rules_match_pinned_source": True,
            "execution_attested": False, "source_evidence": prior.evidence(path)}


def assignment_from_record(record, membership):
    config = record["config"]
    folds, seed = int(config["folds"]), int(config["fold_seed"])
    assigned = {}
    declared = record["fold_assignment"]
    if set(declared) != {str(i) for i in range(folds)}:
        raise ValueError("Missing or extra declared fold")
    for fold in range(folds):
        for family in declared[str(fold)]["test"]:
            if family in assigned:
                raise ValueError("Family appears in multiple declared test folds")
            assigned[family] = fold
    if set(assigned) != set(membership.values()):
        raise ValueError("Declared family set differs from pinned HSSP set")
    if assigned != prior.buckets(assigned, folds, seed):
        raise ValueError("Declared folds differ from seeded partition rule")
    for fold in range(folds):
        expected = {family for family, bucket in assigned.items() if bucket == (fold + 1) % folds}
        observed = declared[str(fold)]["validation"]
        if len(observed) != len(set(observed)) or set(observed) != expected:
            raise ValueError("Declared validation fold differs from next-bucket rule")
    return assigned


def prediction_audit(path, record, membership):
    assignment = assignment_from_record(record, membership)
    config = record["config"]
    heads = config["heads"].split(",")
    seeds = [int(value) for value in config["seeds"].split(",")]
    expected_sets = {(head, seed) for head in heads for seed in seeds}
    problems, examples = Counter(), []

    def fail(reason, cid):
        problems[reason] += 1
        if len(examples) < 20:
            examples.append({"reason": reason, "contrast_id": cid})

    seen, metadata = set(), {}
    per_group = defaultdict(set)
    per_fit = Counter()
    rows = 0
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows += 1
            cid, head = row["contrast_id"], row["head"]
            seed, fold = int(row["seed"]), int(row["fold"])
            d, frozen, learned = float(row["d"]), float(row["q_frozen"]), float(row["q_learned"])
            if not all(math.isfinite(v) for v in (d, frozen, learned)) or d == 0:
                fail("nonfinite_prediction_or_zero_target", cid)
            key = (cid, head, seed)
            if key in seen:
                fail("duplicate_contrast_head_seed", cid)
            seen.add(key)
            if (head, seed) not in expected_sets:
                fail("unexpected_head_seed", cid)
            if membership.get(row["domain"]) != row["family"]:
                fail("domain_family_mapping_mismatch", cid)
            if cid.rsplit(":", 3)[0] != row["domain"]:
                fail("contrast_id_domain_mismatch", cid)
            if assignment.get(row["family"]) != fold:
                fail("test_fold_mismatch", cid)
            if row["restores_wild_type"] not in ("True", "False"):
                fail("invalid_restoration_flag", cid)
            current = (row["domain"], row["family"], fold, d, frozen, row["restores_wild_type"])
            if cid in metadata and metadata[cid] != current:
                fail("contrast_metadata_changes_across_fits", cid)
            metadata[cid] = current
            per_group[(head, seed)].add(cid)
            per_fit[(head, seed, fold)] += 1
    all_ids = set(metadata)
    if set(per_group) != expected_sets:
        fail("missing_head_seed", "")
    for group, ids in per_group.items():
        if ids != all_ids:
            fail("incomplete_head_seed_pair_coverage", str(group))
    if len(all_ids) != record["cohort_contrasts"]:
        fail("cohort_count_differs_from_record", "")
    if rows != len(all_ids) * len(expected_sets):
        fail("total_row_count_mismatch", "")
    family_counts = Counter(value[1] for value in metadata.values())
    domain_counts = Counter(value[0] for value in metadata.values())
    fold_counts = Counter(value[2] for value in metadata.values())
    if set(domain_counts) != set(membership):
        fail("observed_domain_set_differs_from_pinned_mapping", "")
    if set(family_counts) != set(assignment):
        fail("observed_family_set_differs_from_record", "")
    expected_fits = {(head, seed, fold) for head, seed in expected_sets for fold in range(config["folds"])}
    if set(per_fit) != expected_fits:
        fail("missing_or_extra_fit", "")
    for (head, seed, fold), count in per_fit.items():
        if count != fold_counts[fold]:
            fail("per_fit_test_count_mismatch", f"{head}:{seed}:{fold}")
    metadata_digest = sha_text("\n".join(json.dumps([cid, *metadata[cid]], separators=(",", ":"))
                                         for cid in sorted(metadata)))
    return {"saved_prediction_assignment_verified": not problems,
            "rows": rows, "unique_contrasts": len(all_ids), "heads": heads, "seeds": seeds,
            "head_seed_sets": len(per_group), "fits": len(per_fit),
            "domains": len(domain_counts), "families": len(family_counts),
            "contrast_id_sha256": sha_text("\n".join(sorted(all_ids))),
            "contrast_metadata_sha256": metadata_digest,
            "fold_unique_contrasts": dict(sorted(fold_counts.items())),
            "problem_counts": dict(problems), "problem_examples": examples,
            "prepared_input_bytes_independently_verified": False,
            "checkpoint_execution_verified": False}, metadata, family_counts


def validate_record(record, summary, assignment, family_counts, expected_domains=None):
    problems = []
    config = record["config"]
    if config != summary["config"]:
        problems.append("record_summary_config_mismatch")
    if record["runs"] != summary["runs"]:
        problems.append("record_summary_fit_records_mismatch")
    if record["cohort_contrasts"] != summary["contrasts"] or summary["contrasts"] != sum(family_counts.values()):
        problems.append("cohort_count_mismatch")
    if summary["families"] != len(assignment):
        problems.append("family_count_mismatch")
    if expected_domains is not None and summary["domains"] != expected_domains:
        problems.append("domain_count_mismatch")
    if record["folds_observed"] != list(range(config["folds"])):
        problems.append("recorded_observed_folds_incomplete")
    expected = {(head, seed, fold) for head in config["heads"].split(",")
                for seed in map(int, config["seeds"].split(",")) for fold in range(config["folds"])}
    observed = Counter((r["head"], int(r["seed"]), int(r["fold"])) for r in record["runs"])
    if observed != Counter({key: 1 for key in expected}):
        problems.append("missing_duplicate_or_unexpected_fit_record")
    for fit in record["runs"]:
        fold = fit["fold"]
        fraction = float(config["train_fraction"])
        expected_test = sum(n for family, n in family_counts.items() if assignment[family] == fold)
        expected_train = sum(max(1, round(n * fraction)) for family, n in family_counts.items()
                             if assignment[family] not in (fold, (fold + 1) % config["folds"]))
        expected_families = sum(bucket == fold for bucket in assignment.values())
        if (fit["test"], fit["train"], fit["test_families"]) != (
                expected_test, expected_train, expected_families):
            problems.append("fit_counts_do_not_match_s3_cohort_and_fraction_rule")
        if fit["train_fraction"] != fraction:
            problems.append("fit_train_fraction_mismatch")
    return {"record_and_summary_internally_consistent": not problems,
            "fit_records": len(record["runs"]), "expected_fit_records": len(expected),
            "problems": sorted(set(problems)),
            "driver_commit_declared": record["driver_commit"],
            "fold_assignment_verified_flag_as_published": record["fold_assignment_verified"],
            "declared_input_sha256": record["input_sha256"],
            "prepared_input_bytes_independently_verified": False,
            "checkpoint_execution_verified": False}


def known_blocks(constraints, membership):
    families = set(membership.values())
    uf = prior.UnionFind(families)
    for group in constraints["merged_hssp_family_components"]:
        for family in group["families"][1:]:
            uf.union(group["families"][0], family)
    by_root = defaultdict(list)
    for family in sorted(families):
        by_root[uf.find(family)].append(family)
    groups, mapping = [], {}
    for members in sorted(by_root.values()):
        key = "known_block_" + sha_text("|".join(members))[:16]
        groups.append({"block": key, "families": members,
                       "basis": "recorded_transitive_source_links" if len(members) > 1 else "fallback_hssp_family"})
        mapping.update({family: key for family in members})
    return {"schema_version": 1, "families": len(families), "blocks": len(groups),
            "family_to_block": dict(sorted(mapping.items())), "groups": groups,
            "inherited_domain_coverage": {"covered": constraints["replayed_domains_with_inherited_group_metadata"],
                                          "total": len(membership),
                                          "uncovered": constraints["domains_without_inherited_group_metadata"]},
            "interpretation": "Sensitivity resampling blocks under known constraints, not certified biological independence; unmerged HSSP families remain fallback blocks, including uncovered domains",
            "evidence": [prior.evidence(ROOT / "Analysis/family_retraining/split_audit.json"),
                         prior.evidence(ROOT / "Analysis/homology_domains/hssp/domain_clusters.json")]}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=OUT.parent / "sources")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    source_manifest = json.loads((args.sources / "manifest.json").read_text())
    if source_manifest["source_commit"] != COMMIT:
        raise ValueError("Unexpected source commit")
    for file in source_manifest["files"]:
        if prior.digest(args.sources / file["path"]) != file["sha256"]:
            raise ValueError("Source hash mismatch: " + file["path"])
    base = args.sources / "Analysis/three_heads_rerun/runs"
    records = {arm: json.loads((base / arm / "run_record.json").read_text()) for arm in ARMS}
    summaries = {arm: json.loads((base / arm / "summary.json").read_text()) for arm in ARMS}
    driver_rules = validate_driver_rules(OUT / "driver_rule_evidence.json", records)
    hssp_path = ROOT / "Analysis/homology_domains/hssp/domain_clusters.json"
    corrected_path = ROOT / "Analysis/family_retraining/split_audit.json"
    membership = json.loads(hssp_path.read_text())["membership"]
    corrected = json.loads(corrected_path.read_text())
    assignments = {arm: assignment_from_record(record, membership) for arm, record in records.items()}
    if any(value != assignments["s3"] for value in assignments.values()):
        raise ValueError("Published arms disagree on fold assignment")
    prior.verify_partition_source(ROOT / "Analysis/experiment_registry/sources/kirti/train_patch_head.py",
                                  assignments["s3"], 8, 7)
    predictions_path = base / "s3/predictions.csv.gz"
    predictions, metadata, family_counts = prediction_audit(predictions_path, records["s3"], membership)
    record_checks = {arm: validate_record(records[arm], summaries[arm], assignments[arm], family_counts, len(membership))
                     for arm in ARMS}
    for arm, check in record_checks.items():
        check["saved_predictions_available"] = arm == "s3"
        check["saved_prediction_assignment_independently_verified"] = arm == "s3" and predictions["saved_prediction_assignment_verified"]
    input_agreement = {key: sorted({record["input_sha256"][key] for record in records.values()})
                       for key in ("states", "lengths", "contrasts", "frozen")}
    constraints = prior.constraint_audit(membership, corrected, assignments["s3"])
    by_domain = defaultdict(list)
    for cid, values in metadata.items():
        by_domain[values[0]].append(cid)
    covered = {prior.domain(r["parent_id"]): r for r in corrected["parent_mapping"]}
    domains = [{"domain": name, "hssp_family": membership[name], "test_fold": assignments["s3"][membership[name]],
                "contrasts": len(ids), "contrast_id_sha256": sha_text("\n".join(sorted(ids))),
                "recorded_corrected_component": covered.get(name, {}).get("component"),
                "inherited_group": covered.get(name, {}).get("source_group")}
               for name, ids in sorted(by_domain.items())]
    report = {"schema_version": 1, "audit_date": "2026-11-30", "source_commit": COMMIT,
              "status": "s3_saved_predictions_and_ten_record_assignments_audited",
              "driver_rule_parity": driver_rules,
              "arms": record_checks, "s3_predictions": predictions,
              "all_ten_record_assignments_identical": True,
              "declared_input_hashes_across_arms": input_agreement,
              "known_constraints": constraints,
              "full_kirti_endpoint_sequence_check": {"status": "not_available", "reason": "Prediction IDs encode mutations but not complete endpoint sequences; prepared structures/sequence manifest is not published"},
              "limitations": [
                  "S3 saved test assignment is independently verified from per-pair rows; the other nine arms provide source-derived run records but no raw predictions.",
                  "Run-record input SHA256 values agree, but the underlying prepared contrasts, frozen reference, lengths and feature tensors are not published for byte verification.",
                  "Record-derived train/validation assignments match source rules; there is no independent executed-training or checkpoint-manifest verification.",
                  "Zero known constraint crossings applies to the published/observed assignment, not a complete proof of biological independence.",
                  "Inherited-group coverage remains 144/208 domains; 64 domains remain outside the V2 source audit.",
                  "Complete endpoint-sequence overlap across the fitted Kirti cohort remains untested; recorded V2 sequence links are narrower evidence.",
              ],
              "evidence": [prior.evidence(p) for p in (args.sources / "manifest.json", predictions_path,
                            hssp_path, corrected_path, PRIOR, Path(__file__))]}
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "s3_domains.json", domains)
    save(args.output / "known_family_components.json", known_blocks(constraints, membership))
    report["outputs"] = [{"path": name, "sha256": prior.digest(args.output / name)}
                         for name in ("s3_domains.json", "known_family_components.json")]
    save(args.output / "summary.json", report)
    print(json.dumps({"s3_prediction_assignment_verified": predictions["saved_prediction_assignment_verified"],
                      "prediction_rows": predictions["rows"], "unique_contrasts": predictions["unique_contrasts"],
                      "record_fits": sum(r["fit_records"] for r in record_checks.values()),
                      "all_records_consistent": all(r["record_and_summary_internally_consistent"] for r in record_checks.values()),
                      "known_constraint_crossings": len(constraints["combined_constraint_cross_bucket_components"])}))


if __name__ == "__main__":
    main()
