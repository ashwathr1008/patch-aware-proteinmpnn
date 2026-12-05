"""Verify the published 113,737-row mixed cohort against corrected split evidence.

Standard library only; requires the two locally materialized, hash-checked LFS
objects. No network, model inference, training, or raw-label re-reconciliation.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LATEST = HERE.parent
COMMIT = "a846b4c5b0c6c111878afd35f88524e9a0a34a4a"
BASE = Path("Analysis/three_heads_rerun/cohort")
LFS = {
    "contrasts.csv.gz": ("127da3f20229e61aad03303abfcd1ffd9b11f3ede0e0c438aeff16a229dd570a", 6379667),
    "mixed_pool_111900.json.gz": ("bd0edb36c9f83d3c07cd088f5eb9e8b182f63f47f8cb925cf2f25f3cdfb86875", 8553808),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence(path):
    data = path.read_bytes()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(data), "bytes": len(data)}


def indices(value):
    return json.loads(value) if value.startswith("[") else list(map(int, value.split()))


def unique(rows, key, label):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError("Duplicate %s: %s" % (label, row[key]))
        result[row[key]] = row
    return result


def audit(artifact_root):
    source_path = LATEST / "sources/manifest.json"
    source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
    if source_manifest["source_commit"] != COMMIT:
        raise ValueError("Unexpected source commit")
    source_index = {row["source_path"]: row for row in source_manifest["files"]}
    payloads, payload_evidence = {}, []
    for name, (oid, size) in LFS.items():
        rel = (BASE / name).as_posix()
        source = source_index[rel]
        if (source.get("lfs_oid"), source.get("lfs_size")) != (oid, size):
            raise ValueError("Pinned LFS metadata differs: " + name)
        pointer = (ROOT / source["snapshot_path"]).read_bytes()
        expected_pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n".encode()
        if pointer != expected_pointer or sha(pointer) != source["sha256"]:
            raise ValueError("LFS pointer identity differs: " + name)
        data = (artifact_root / BASE / name).read_bytes()
        if len(data) != size or sha(data) != oid:
            raise ValueError("Materialized LFS payload differs: " + name)
        raw = gzip.decompress(data)
        payloads[name] = raw
        payload_evidence.append({"source_path": rel, "lfs_sha256": oid, "compressed_bytes": size,
                                 "decompressed_sha256": sha(raw), "decompressed_bytes": len(raw),
                                 "pointer_git_blob_sha1": source["git_blob_sha1"]})
    rows = list(csv.DictReader(io.StringIO(payloads["contrasts.csv.gz"].decode("utf-8"))))
    pool = json.loads(payloads["mixed_pool_111900.json.gz"])["pairs"]
    pool_by = unique(pool, "pair_id", "pool pair")
    unique(rows, "contrast_id", "cohort pair")
    held_path = ROOT / "Analysis/local_heads/heldout_pairs.csv"
    members_path = ROOT / "Analysis/local_heads/cohort_members.csv"
    constraints_path = ROOT / "Analysis/family_retraining/split_audit.json"
    hssp_path = ROOT / "Analysis/homology_domains/hssp/domain_clusters.json"
    with held_path.open(newline="", encoding="utf-8") as stream:
        held = unique(csv.DictReader(stream), "pair_id", "held-out pair")
    with members_path.open(newline="", encoding="utf-8") as stream:
        small = {r["pair_id"] for r in csv.DictReader(stream) if r["condition"] == "mixed" and r["split"] == "train"}
    corrected = json.loads(constraints_path.read_text(encoding="utf-8"))
    parents = unique(corrected["parent_mapping"], "parent_id", "corrected parent")
    hssp = json.loads(hssp_path.read_text(encoding="utf-8"))["membership"]
    ids = defaultdict(set)
    units = {key: defaultdict(set) for key in ("parent", "hssp_family", "corrected_component", "inherited_group", "endpoint_sequence")}
    domains, families, components = defaultdict(set), defaultdict(set), defaultdict(set)
    rowmap, endpointmap = {}, {}
    changed_counts = Counter()
    checked_heldout_regions = 0
    for row in rows:
        split = {"val": "validation"}.get(row["split"], row["split"])
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown cohort split")
        pid, cid = row["domain"], row["contrast_id"]
        parent = parents[pid]
        if (not parent["eligible"] or parent["new_split"] != split or parent["hssp_family"] != row["family"]
                or hssp[pid.removesuffix(".pdb")] != row["family"]):
            raise ValueError("Corrected parent split/family mismatch: " + cid)
        ids[split].add(cid)
        source = pool_by.get(cid) if split == "train" else held.get(cid)
        if source is None or source["parent_id"] != pid:
            raise ValueError("Cohort ID or parent differs from source: " + cid)
        target = float(source["ddg"] if split == "train" else source["target"])
        d = float(row["d"])
        if not math.isfinite(target) or not math.isfinite(d) or d == 0 or abs(-d - target) > 1e-12:
            raise ValueError("Label/orientation mismatch: " + cid)
        if row["resolved"] != "True":
            raise ValueError("Unexpected unresolved row")
        region = indices(row["region"])
        ref, var = source["reference_sequence"], source["variant_sequence"]
        length = int(row["length"])
        if len(ref) != length or len(var) != length:
            raise ValueError("Endpoint length mismatch: " + cid)
        changed = [i for i, (a, b) in enumerate(zip(ref, var)) if a != b]
        if len(changed) != int(row["changed_sites"]) or not changed:
            raise ValueError("Changed-site count differs from endpoint sequences")
        if (region != sorted(set(region)) or not set(changed) <= set(region)
                or any(i < 0 or i >= length for i in region)):
            raise ValueError("Invalid recorded region indices")
        changed_counts[len(changed)] += 1
        if split != "train":
            if (source["split"] != split or source["component"] != parent["component"]
                    or indices(source["region_indices"]) != region):
                raise ValueError("Held-out split/component/region differs: " + cid)
            checked_heldout_regions += 1
        for key, value in (("parent", pid), ("hssp_family", row["family"]),
                           ("corrected_component", parent["component"]), ("inherited_group", parent["source_group"])):
            units[key][value].add(split)
        # This checks the declared cache indexing, not the unavailable tensor contents.
        for column, sequence in (("row_a", var), ("row_b", ref)):
            units["endpoint_sequence"][sequence].add(split)
            index, identity = int(row[column]), (pid, sequence)
            if index in rowmap and rowmap[index] != identity:
                raise ValueError("Feature row maps to multiple endpoint identities")
            if identity in endpointmap and endpointmap[identity] != index:
                raise ValueError("One parent/endpoint maps to multiple feature rows")
            rowmap[index], endpointmap[identity] = identity, index
        domains[split].add(pid)
        families[split].add(row["family"])
        components[split].add(parent["component"])
    for split in ("train", "validation", "test"):
        expected = set(pool_by) if split == "train" else {cid for cid, row in held.items() if row["split"] == split}
        if ids[split] != expected:
            raise ValueError("Exact source pair coverage differs: " + split)
    crossings = {key: sum(len(splits) > 1 for splits in values.values()) for key, values in units.items()}
    if any(crossings.values()):
        raise ValueError("Corrected constraints or exact endpoint sequences cross splits")
    if set(rowmap) != set(range(len(rowmap))):
        raise ValueError("Feature row IDs are not contiguous from zero")
    coverage = {split: {"pairs": len(ids[split]), "parents": len(domains[split]),
                        "hssp_families": len(families[split]), "corrected_components": len(components[split]),
                        "pair_id_sha256": sha(("\n".join(sorted(ids[split])) + "\n").encode())}
                for split in ("train", "validation", "test")}
    expected_sizes = {"train": (111900, 98, 46, 45), "validation": (952, 21, 10, 10), "test": (885, 20, 8, 8)}
    for split, expected in expected_sizes.items():
        if tuple(coverage[split][key] for key in ("pairs", "parents", "hssp_families", "corrected_components")) != expected:
            raise ValueError("Unexpected published cohort size: " + split)
    if len(rows) != 113737 or len(rowmap) != 114704 or len(small) != 26408 or small - ids["train"]:
        raise ValueError("Unexpected cohort/endpoint/pilot-subset coverage")
    return {
        "schema_version": 1, "source_commit": COMMIT,
        "status": "actual_published_mixed_cohort_verified_against_corrected_constraints",
        "cohort_pairs": len(rows), "split_coverage": coverage, "cross_split_units": crossings,
        "exact_train_ids_equal_published_pool": True, "exact_validation_test_ids_equal_corrected_heldouts": True,
        "targets_equal_after_native_d_negation": True,
        "heldout_recorded_regions_matched": checked_heldout_regions,
        "changed_position_counts": dict(sorted(changed_counts.items())),
        "unique_endpoint_sequences": len(units["endpoint_sequence"]),
        "declared_parent_endpoint_feature_rows": len(rowmap),
        "declared_feature_rows_contiguous": True,
        "feature_endpoint_orientation": "row_a=variant, row_b=reference; native d=-positive_destabilizing_ddg",
        "small_cohort": {"pilot_mixed_training_ids": len(small), "missing_from_full_train": len(small - ids["train"]),
                         "exact_trained_membership_verified": False,
                         "reason": "contrasts_small.csv is not published; summaries report 26408 and train_fraction=1.0 on that separate input. Inclusion of expected pilot IDs does not prove that the executed small fits used exactly those rows."},
        "limitations": [
            "This is the fixed-split mixed113737 cohort, not the older CV68273 prepared input; that separate provenance gap remains.",
            "Recorded corrected components preserve full-source links through excluded parents; no new homology clustering was performed.",
            "Zero crossings applies to declared constraints and exact endpoint sequences, not proof of absent remote homology.",
            "The published pool is checked against the prepared cohort, not re-reconciled against raw measurement CSV/SQLite here.",
            "Declared endpoint row identity is verified, but actual tensor contents, checkpoints and executed training are not inspected.",
            "Held-out region indices reproduce corrected records; training neighborhood geometry is not recomputed from structures here.",
        ],
        "payload_evidence": payload_evidence,
        "corrected_evidence": [evidence(path) for path in (constraints_path, hssp_path, held_path, members_path)],
        "source_manifest": evidence(source_path), "audit_source": evidence(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "Runs/kirti-latest-artifacts")
    parser.add_argument("--output", type=Path, default=HERE / "summary.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit(args.artifact_root)
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        if args.output.read_bytes() != data:
            raise ValueError("Published cohort audit differs from replay")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "written", "pairs": result["cohort_pairs"],
                      "crossings": result["cross_split_units"], "small_membership_verified": False}))


if __name__ == "__main__":
    main()
