"""Audit declared eight-fold buckets; optionally verify supplied campaign artifacts.

Default mode reconstructs from the published HSSP family set, not saved run rows.
It checks every recorded corrected-source link before restricting to that set.
It cannot certify unprovided checkpoint assignments or endpoint sequences.
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "Analysis/experiment_registry/sources/kirti"
OUT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evidence(path):
    path = Path(path).resolve()
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = "external_input/" + path.name
    return {"path": name, "sha256": digest(path), "bytes": path.stat().st_size}


def domain(name):
    return name.removesuffix(".pdb")


def buckets(families, folds=8, seed=7):
    families = list(families)
    if not families or any(not isinstance(f, str) or not f for f in families):
        raise ValueError("Nonempty named families are required")
    families = sorted(set(families))
    if folds < 3 or len(families) < folds:
        raise ValueError("At least three nonempty folds are required")
    random.Random(seed).shuffle(families)
    return {family: index % folds for index, family in enumerate(families)}


def verify_partition_source(path, assignment, folds, seed):
    """Execute only the pinned pure partition function, avoiding torch imports."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "partition")
    namespace = {"random": random}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    rows = [{"family": family} for family in assignment]
    for fold in range(folds):
        train, val, test = namespace["partition"](rows, folds, fold, seed)
        expected = {family for family, bucket in assignment.items() if bucket == fold}
        if {r["family"] for r in test} != expected:
            raise ValueError("Replay differs from pinned source test partition")
        if {r["family"] for r in val} != {
                f for f, b in assignment.items() if b == (fold + 1) % folds}:
            raise ValueError("Replay differs from pinned source validation partition")
        if set(r["family"] for r in train) & (expected | {r["family"] for r in val}):
            raise ValueError("Pinned partition is not disjoint")
    return True


class UnionFind:
    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        if self.parent[name] != name:
            self.parent[name] = self.find(self.parent[name])
        return self.parent[name]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def constraint_audit(membership, source_audit, assignment):
    """Union all source links first, including bridges outside the fitted cohort."""
    source_parents = {domain(r["parent_id"]): r for r in source_audit["parent_mapping"]}
    names = set(source_parents) | set(membership)
    uf = UnionFind(names)
    by_family = defaultdict(list)
    for name, family in membership.items():
        by_family[family].append(name)
    for members in by_family.values():
        for other in members[1:]:
            uf.union(members[0], other)
    for link in source_audit["links"]:
        a, b = map(domain, link["parents"])
        if a not in source_parents or b not in source_parents:
            raise ValueError("Recorded link has an unknown source parent")
        uf.union(a, b)

    groups = defaultdict(list)
    for name in names:
        groups[uf.find(name)].append(name)
    merged, violations = [], []
    for members in sorted(groups.values(), key=lambda value: sorted(value)):
        active = sorted(name for name in members if membership.get(name) in assignment)
        families = sorted({membership[name] for name in active})
        if not active:
            continue
        record = {"families": families, "buckets": sorted({assignment[f] for f in families}),
                  "cohort_domains": active, "all_linked_domains": sorted(members)}
        if len(families) > 1:
            merged.append(record)
        if len(record["buckets"]) > 1:
            violations.append(record)

    link_counts = {}
    for reason in sorted({link["reason"] for link in source_audit["links"]}):
        links = [link for link in source_audit["links"] if link["reason"] == reason]
        direct = [link for link in links if all(
            membership.get(domain(p)) in assignment for p in link["parents"])]
        crossing = [link for link in direct if len({
            assignment[membership[domain(p)]] for p in link["parents"]}) > 1]
        link_counts[reason] = {"all_source_edges": len(links),
                              "both_domains_in_replay": len(direct),
                              "direct_cross_bucket_edges": len(crossing)}

    component_crossings = []
    for component, members in sorted(source_audit["components"].items()):
        active = [domain(p) for p in members if membership.get(domain(p)) in assignment]
        bs = sorted({assignment[membership[p]] for p in active})
        if len(bs) > 1:
            component_crossings.append({"component": component, "domains": active,
                                        "buckets": bs})
    replay_domains = {name for name, family in membership.items() if family in assignment}
    covered = [source_parents[name] for name in replay_domains & set(source_parents)]
    return {"replayed_domains": len(replay_domains),
            "source_parents_including_excluded_bridges": len(source_parents),
            "replayed_domains_with_inherited_group_metadata": len(replay_domains & set(source_parents)),
            "recorded_corrected_components_with_replayed_domains": len({r.get("component") for r in covered if r.get("component")}),
            "recorded_corrected_eligible_domains": sum(bool(r.get("eligible")) for r in covered),
            "recorded_corrected_eligible_components": len({r["component"] for r in covered if r.get("eligible")}),
            "domains_without_inherited_group_metadata": sorted(replay_domains - set(source_parents)),
            "recorded_edge_checks": link_counts,
            "recorded_corrected_component_crossings": component_crossings,
            "merged_hssp_family_components": merged,
            "combined_constraint_cross_bucket_components": violations}


def read_cohort(path, frozen=None):
    keep = None
    if frozen is not None:
        with Path(frozen).open(newline="", encoding="utf-8-sig") as stream:
            keep = {r["contrast_id"] for r in csv.DictReader(stream)}
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["resolved"] != "True" or float(row["d"]) == 0:
                continue
            if keep is not None and row["contrast_id"] not in keep:
                continue
            rows.append(row)
    if not rows or len({r["contrast_id"] for r in rows}) != len(rows):
        raise ValueError("Empty cohort or duplicate contrast identifiers")
    return rows


def endpoint_audit(rows, assignment, sequences=None):
    """Exact full sequence comparison; mutation tokens are not sequence identity."""
    owners, missing = defaultdict(set), []
    for row in rows:
        pair = sequences.get(row["contrast_id"]) if sequences else None
        if pair is None and row.get("sequence_a") and row.get("sequence_b"):
            pair = [row["sequence_a"], row["sequence_b"]]
        if not pair:
            missing.append(row["contrast_id"])
            continue
        if len(pair) != 2 or any(not isinstance(s, str) or not s for s in pair):
            raise ValueError("Every contrast must have two nonempty full sequences")
        for sequence in pair:
            owners[sequence].add((row["domain"], row["family"]))
    crossings = []
    repeated = 0
    for sequence, members in owners.items():
        repeated += len({name for name, _ in members}) > 1
        if len({assignment[family] for _, family in members}) > 1:
            crossings.append({"sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                              "domains": sorted({name for name, _ in members}),
                              "families": sorted({family for _, family in members}),
                              "buckets": sorted({assignment[f] for _, f in members})})
    return {"status": "complete_for_supplied_cohort" if not missing else "incomplete",
            "cohort_contrasts": len(rows), "contrasts_missing_full_sequences": len(missing),
            "unique_endpoint_sequences_checked": len(owners),
            "sequences_shared_across_domains": repeated,
            "cross_bucket_sequences": sorted(crossings, key=lambda r: r["sequence_sha256"])}


def verify_predictions(rows, assignment, predictions, record, cohort_path, frozen_path):
    """Require hashed input identity and complete test rows for each configured fit.

    This verifies saved prediction assignment; it does not inspect checkpoints or
    independently establish that training executed its recorded configuration.
    """
    problems = []
    config = record.get("config", {})
    expected_hashes = record.get("input_sha256", {})
    if bool(config.get("frozen")) != bool(frozen_path):
        problems.append("frozen_reference_configuration_mismatch")
    for key, path in (("contrasts", cohort_path), ("frozen", frozen_path)):
        if key == "frozen" and not config.get("frozen"):
            continue
        if path is None or expected_hashes.get(key) != digest(path):
            problems.append("missing_or_mismatched_input_sha256:" + key)
    configured = buckets(assignment, int(config.get("folds", 8)), int(config.get("fold_seed", 7)))
    if configured != assignment:
        problems.append("configuration_fold_assignment_mismatch")
    heads = config.get("heads", "").split(",")
    seeds = [int(s) for s in str(config.get("seeds", "")).split(",") if s]
    if not all(heads) or not seeds:
        problems.append("missing_configured_heads_or_seeds")
    expected = {row["contrast_id"]: row for row in rows}
    observed = defaultdict(Counter)
    with Path(predictions).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            cid = row["contrast_id"]
            original = expected.get(cid)
            if original is None:
                problems.append("prediction_outside_cohort:" + cid)
                continue
            if row["domain"] != original["domain"] or row["family"] != original["family"]:
                problems.append("prediction_identity_mismatch:" + cid)
            if int(row["fold"]) != assignment[original["family"]]:
                problems.append("prediction_fold_mismatch:" + cid)
            observed[(row["head"], int(row["seed"]))][cid] += 1
    wanted = {(head, seed) for head in heads for seed in seeds}
    if set(observed) != wanted:
        problems.append("missing_or_unexpected_head_seed")
    if any(counter != Counter({cid: 1 for cid in expected}) for counter in observed.values()):
        problems.append("incomplete_or_duplicate_predictions")
    return {"actual_saved_prediction_assignment_verified": not problems,
            "actual_checkpoint_fold_verified": False,
            "problems": sorted(set(problems)),
            "head_seed_sets_checked": len(observed),
            "checkpoint_limitation": "No checkpoint or executed-training-state inspection"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--endpoint-sequences", type=Path,
                        help="JSON mapping prepared contrast_id to two exact full sequences")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--run-record", type=Path)
    args = parser.parse_args()
    if bool(args.predictions) != bool(args.run_record):
        parser.error("Predictions and run record must be supplied together")
    if any((args.frozen, args.endpoint_sequences, args.predictions)) and not args.cohort:
        parser.error("Campaign inputs require its prepared cohort")
    hssp_path = ROOT / "Analysis/homology_domains/hssp/domain_clusters.json"
    corrected_path = ROOT / "Analysis/family_retraining/split_audit.json"
    hssp = json.loads(hssp_path.read_text())
    membership = hssp["membership"]
    clustered = {name: family for family, members in hssp["clusters"].items() for name in members}
    if membership != clustered or sum(map(len, hssp["clusters"].values())) != len(membership):
        raise ValueError("HSSP membership and clusters disagree")
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    for row in source_manifest["files"]:
        if digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Source snapshot hash mismatch: " + row["path"])
    corrected = json.loads(corrected_path.read_text())
    rows = read_cohort(args.cohort, args.frozen) if args.cohort else None
    if rows:
        for row in rows:
            if membership.get(row["domain"]) != row["family"]:
                raise ValueError("Prepared cohort family differs from pinned HSSP mapping")
    families = {row["family"] for row in rows} if rows else set(membership.values())
    record = json.loads(args.run_record.read_text()) if args.run_record else None
    folds = int(record["config"]["folds"]) if record else 8
    seed = int(record["config"]["fold_seed"]) if record else 7
    assignment = buckets(families, folds, seed)
    source_check = verify_partition_source(SOURCE / "train_patch_head.py", assignment, folds, seed)
    constraints = constraint_audit(membership, corrected, assignment)
    inputs = [hssp_path, corrected_path, SOURCE / "manifest.json", SOURCE / "train_patch_head.py",
              SOURCE / "train_three_heads.py", SOURCE / "endpoints.json", Path(__file__)]
    inputs += [p for p in (args.cohort, args.frozen, args.endpoint_sequences,
                          args.predictions, args.run_record) if p]
    actual = verify_predictions(rows, assignment, args.predictions, record, args.cohort, args.frozen) \
        if record else {"actual_saved_prediction_assignment_verified": False,
                       "actual_checkpoint_fold_verified": False,
                       "reason": "Prepared cohort, frozen-reference filter, run record and per-fit predictions unavailable"}
    endpoints = endpoint_audit(rows, assignment,
                              json.loads(args.endpoint_sequences.read_text()) if args.endpoint_sequences else None) \
        if rows else {"status": "not_available_for_kirti_cohort",
                      "reason": "Recorded V2 exact-sequence links are audited separately; they are not the Kirti endpoint manifest"}
    report = {
        "schema_version": 1, "audit_date": "2026-11-30",
        "status": "conditional_reconstruction_known_constraints_only" if not rows else "supplied_cohort_audit",
        "source_commit": "93da2aa8f61e6e13d365896d643e68295024d356",
        "assignment_basis": "supplied prepared cohort after exact driver filters" if rows else
            "all 84 families in pinned 208-domain HSSP mapping; published endpoints report 84 families, not their identities",
        "folds": folds, "fold_seed": seed, "family_count": len(assignment),
        "bucket_family_counts": dict(sorted(Counter(assignment.values()).items())),
        "partition_matches_pinned_source": source_check,
        "constraint_audit": constraints, "kirti_endpoint_audit": endpoints,
        "campaign_verification": actual,
        "limitations": [
            "Absence of known cross-bucket constraints is not certification of actual checkpoint independence.",
            "The family list is shuffled after unresolved, zero-effect and frozen-reference-ID filtering; losing a family can change every bucket.",
            "The 64 HSSP domains absent from V2 lack inherited-group and V2 endpoint coverage in this audit.",
            "HSSP mapping uses a heuristic candidate screen and does not certify absence of remote homology.",
            "The locally hydrated final-release Dataset2/3 is not the older dG_for_double_mutants_Fig4.csv source; its labels were not substituted.",
            "Corrected components combine declared rules and can connect families through excluded source parents.",
        ],
        "needed_for_complete_verification": [
            "Exact prepared contrasts.csv, frozen_contrasts.csv and their SHA256 values from each campaign's run_record.json",
            "Campaign summary.json/config and predictions.csv with contrast_id, domain, family, head, seed and fold",
            "Exact endpoint sequences or hash-matched parent structures and prepared position mappings, plus lengths.npy",
            "Checkpoint manifests or hashes linked to each run/fit if checkpoint-level provenance is required",
        ],
        "older_source_identity_evidence": {
            "source_commit": "93da2aa8f61e6e13d365896d643e68295024d356",
            "path": "Planning/Dataset_Expansion.md", "lines": [11, 13],
            "git_blob_sha1": "e823dc9a6b9a792ea96822be64fa83f1a88ad00e",
            "observation": "Names dG_for_double_mutants_Fig4.csv from the December 2022 preprint release as the source of 208 domains; distinguishes the final v2_230420 release"},
        "local_artifact_search": {
            "roots": ["active_worktree", "original_Project", "Project-family-retrain-20261128"],
            "included_ignored_files": True,
            "patterns": ["contrasts.csv", "swap_contrasts.csv", "run_record.json", "*fold*.json", "predictions.csv"],
            "kirti_campaign_artifacts_found": False,
            "scope_note": "Local worktrees only; the documented mail10/Linux run locations were not accessed"},
        "evidence": [evidence(path) for path in inputs],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    assignment_rows = []
    by_parent = {domain(row["parent_id"]): row for row in corrected["parent_mapping"]}
    for name, family in sorted(membership.items()):
        if family not in assignment:
            continue
        prior = by_parent.get(name, {})
        assignment_rows.append({"domain": name, "hssp_family": family, "test_bucket": assignment[family],
                                "validation_fold": (assignment[family] - 1) % folds,
                                "recorded_corrected_component": prior.get("component"),
                                "inherited_group": prior.get("source_group"),
                                "corrected_eligible": prior.get("eligible"),
                                "corrected_split": prior.get("new_split")})
    assignment_path = args.output / "reconstructed_assignments.json"
    assignment_path.write_text(json.dumps(assignment_rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    report["outputs"] = [{"path": "reconstructed_assignments.json", "sha256": digest(assignment_path),
                          "bytes": assignment_path.stat().st_size}]
    for filename, value in (("summary.json", report),):
        (args.output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": report["status"], "families": len(assignment),
                      "known_constraint_crossings": len(constraints["combined_constraint_cross_bucket_components"]),
                      "actual_checkpoint_fold_verified": actual["actual_checkpoint_fold_verified"]}))


if __name__ == "__main__":
    main()
