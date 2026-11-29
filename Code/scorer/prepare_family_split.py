"""Prepare matched MSE training cohorts with conservative family-disjoint splits.

Union HSSP membership, all inherited groups, and exact endpoint-sequence overlaps
BEFORE excluding parents. Only swap-capable parents covered by HSSP are eligible.
The two manifests differ only in training composition; validation/test are the
same measured swaps. This is an internal resplit, not a new external blind test.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.run_baseline import sha256
from scorer.data import load_dataset

VERSION = "family_union_v1"
SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)


def domain_name(parent_id):
    """Use the audited exact join: remove .pdb, with no fuzzy/case matching."""
    return parent_id[:-4] if parent_id.endswith(".pdb") else parent_id


def is_swap(pair):
    a, b = pair["reference_sequence"], pair["variant_sequence"]
    return a != b and Counter(a) == Counter(b)


def stable_hash(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def pair_fingerprint(pairs):
    """Content digest covering sequences, experimental targets and provenance."""
    digest = hashlib.sha256()
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        digest.update(json.dumps(pair, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            low, high = sorted((a, b))
            self.parent[high] = low


def build_components(manifest, homology):
    """Return full-source components; excluded parents may still be bridges."""
    parents = {p["parent_id"]: p for p in manifest["parents"]}
    if len(parents) != len(manifest["parents"]):
        raise ValueError("Duplicate source parent")
    if len({domain_name(p) for p in parents}) != len(parents):
        raise ValueError("Ambiguous normalized parent identifiers")
    membership = homology.get("membership")
    if not isinstance(membership, dict) or not membership or not all(membership.values()):
        raise ValueError("Nonempty HSSP membership is required")
    if "clusters" in homology:
        clustered = {}
        for family, members in homology["clusters"].items():
            for member in members:
                if member in clustered:
                    raise ValueError("HSSP domain belongs to multiple clusters")
                clustered[member] = family
        if clustered != membership:
            raise ValueError("HSSP membership and clusters disagree")
    uf = UnionFind(parents)
    inherited, families = defaultdict(list), defaultdict(list)
    for pid, parent in sorted(parents.items()):
        if not parent.get("homology_group"):
            raise ValueError("Source parent lacks an inherited group")
        inherited[parent["homology_group"]].append(pid)
        family = membership.get(domain_name(pid))
        if family is not None:
            families[family].append(pid)
    edges = []
    for reason, groups in (("inherited_group", inherited), ("hssp_family", families)):
        for group, members in sorted(groups.items()):
            for member in members[1:]:
                uf.union(members[0], member)
                edges.append({"reason": reason, "group": group,
                              "parents": [members[0], member]})

    sequence_owner, sequence_links = {}, set()

    def see_sequence(sequence, pid):
        owner = sequence_owner.setdefault(sequence, pid)
        if owner != pid:
            uf.union(owner, pid)
            sequence_links.add((*sorted((owner, pid)), stable_hash(sequence)))

    for pid, parent in sorted(parents.items()):
        see_sequence(parent["reference_sequence"], pid)
    swap_parents, seen_ids, seen_pairs = set(), set(), set()
    for pair in manifest["pairs"]:
        pid = pair["parent_id"]
        if pid not in parents:
            raise ValueError("Pair has unknown source parent")
        key = (pid, pair["reference_sequence"], pair["variant_sequence"])
        if pair["pair_id"] in seen_ids or key in seen_pairs:
            raise ValueError("Duplicate source pair")
        seen_ids.add(pair["pair_id"])
        seen_pairs.add(key)
        for field in ("reference_sequence", "variant_sequence"):
            see_sequence(pair[field], pid)
        if is_swap(pair):
            swap_parents.add(pid)
    for a, b, digest in sorted(sequence_links):
        edges.append({"reason": "exact_sequence", "parents": [a, b],
                      "sequence_sha256": digest})
    members = defaultdict(list)
    for pid in sorted(parents):
        members[uf.find(pid)].append(pid)
    component_of = {}
    components = {}
    for group in members.values():
        component = "family_" + stable_hash(VERSION, *group)[:20]
        components[component] = group
        component_of.update({pid: component for pid in group})
    eligible = {pid for pid in swap_parents if domain_name(pid) in membership}
    if not eligible:
        raise ValueError("No swap-capable HSSP-covered parents")
    excluded = []
    for pid in sorted(set(parents) - eligible):
        reasons = []
        if domain_name(pid) not in membership:
            reasons.append("not_covered_by_hssp")
        if pid not in swap_parents:
            reasons.append("no_composition_preserving_pairs")
        excluded.append({"parent_id": pid, "reasons": reasons,
                         "component": component_of[pid]})
    return {"component_of": component_of, "components": components,
            "eligible": eligible, "excluded": excluded, "edges": edges,
            "source_unique_sequences": len(sequence_owner),
            "source_swap_parents": len(swap_parents)}


def assign_components(components, eligible, seed=137):
    """Greedily balance parent counts, with seeded ties, without reading labels.

    Largest components first; choose the partition minimizing the increase in
    sum((parent_count - target)**2 / target). The fractions are targets because
    indivisible families can prevent exact proportions. Never retry a seed.
    """
    sizes = {key: len(set(members) & eligible) for key, members in components.items()}
    sizes = {key: size for key, size in sizes.items() if size}
    if len(sizes) < 3:
        raise ValueError("At least three independent components are required")
    total = sum(sizes.values())
    targets = dict(zip(SPLITS, (total * fraction for fraction in FRACTIONS)))
    counts = dict.fromkeys(SPLITS, 0)
    assignment = {}
    for component in sorted(sizes, key=lambda key: (-sizes[key], stable_hash(VERSION, seed, key))):
        size = sizes[component]
        def cost(split):
            target, before = targets[split], counts[split]
            change = ((before + size - target) ** 2 - (before - target) ** 2) / target
            return change, stable_hash(VERSION, seed, component, split)
        split = min(SPLITS, key=cost)
        assignment[component] = split
        counts[split] += size
    if any(count == 0 for count in counts.values()):
        raise ValueError("Component allocation produced an empty partition; do not redraw silently")
    return assignment


def sample_pairs(pool, count, seed, purpose):
    ordered = sorted(pool, key=lambda p: p["pair_id"])
    if count < 1 or count > len(ordered):
        raise ValueError(f"Insufficient {purpose} pairs: requested {count}, available {len(ordered)}")
    rng = random.Random(f"{VERSION}|{seed}|{purpose}")
    return sorted(rng.sample(ordered, count), key=lambda p: p["pair_id"])


def prove_isolation(manifest, eligible, component_of, assignment, membership):
    """Independently check family, inherited-group, component and sequence splits."""
    parents = {p["parent_id"]: p for p in manifest["parents"]}
    observed = {kind: {} for kind in ("hssp_family", "inherited_group", "component", "sequence")}

    def record(kind, value, split):
        previous = observed[kind].setdefault(value, split)
        if previous != split:
            raise ValueError(f"{kind} crosses partitions")

    for pid in sorted(eligible):
        split = assignment[component_of[pid]]
        record("hssp_family", membership[domain_name(pid)], split)
        record("inherited_group", parents[pid]["homology_group"], split)
        record("component", component_of[pid], split)
        record("sequence", parents[pid]["reference_sequence"], split)
    # Check all endpoints of eligible parents, including pairs not sampled for a run.
    for pair in manifest["pairs"]:
        pid = pair["parent_id"]
        if pid in eligible:
            split = assignment[component_of[pid]]
            record("sequence", pair["reference_sequence"], split)
            record("sequence", pair["variant_sequence"], split)
    # Stronger check: every retained member of any full-source component stays together,
    # including links that pass through parents excluded from these two cohorts.
    return {kind: {"unique_values_checked": len(values), "cross_partition_values": 0}
            for kind, values in observed.items()}


def prepare(manifest, homology, source_directory, seed=137, train_pairs=0,
            validation_pairs=1500, test_pairs=1500):
    """Pure preparation (no files/training); pairs/targets are never modified."""
    graph = build_components(manifest, homology)
    eligible, component_of = graph["eligible"], graph["component_of"]
    assignment = assign_components(graph["components"], eligible, seed)
    proof = prove_isolation(manifest, eligible, component_of, assignment, homology["membership"])
    source_parents = {p["parent_id"]: p for p in manifest["parents"]}
    parent_split = {pid: assignment[component_of[pid]] for pid in eligible}
    pools = {name: defaultdict(list) for name in ("swap", "mixed")}
    for pair in manifest["pairs"]:
        if pair["parent_id"] not in eligible:
            continue
        split = parent_split[pair["parent_id"]]
        pools["mixed"][split].append(pair)
        if is_swap(pair):
            pools["swap"][split].append(pair)
    count = train_pairs or len(pools["swap"]["train"])
    counts = {"train": count, "validation": validation_pairs, "test": test_pairs}
    heldout = []
    for split in ("validation", "test"):
        heldout.extend(sample_pairs(pools["swap"][split], counts[split], seed, "common_" + split))
    new_parents = []
    for pid in sorted(eligible):
        parent = dict(source_parents[pid])
        parent.update(source_split=parent["split"], source_homology_group=parent["homology_group"],
                      hssp_family=homology["membership"][domain_name(pid)],
                      homology_group=component_of[pid], split=parent_split[pid],
                      pdb_path=str((Path(source_directory) / parent["pdb_path"]).resolve()))
        new_parents.append(parent)
    selection = {"version": VERSION, "seed": seed, "requested_pair_counts": counts,
                 "split_fractions_by_parent": dict(zip(SPLITS, FRACTIONS)),
                 "allocation": "descending component size, seeded ties, minimum normalized squared parent-count deficit",
                 "eligible_cohort": "swap-capable parents with HSSP membership, identical for both heads",
                 "historical_data_previously_used": True,
                 "test_interpretation": "new internal component split; not a fresh blind external benchmark",
                 "labels_and_pair_ids": "unchanged from the source manifest",
                 "heldout": "identical composition-preserving validation/test pairs for both heads",
                 "mixed_training": "uniform sample without replacement from the eligible mixed train pool"}
    inherited = manifest.get("homology", {})
    homology_metadata = {
        "method": "connected components of HSSP families, inherited V2 groups and exact endpoint-sequence overlaps",
        "parameters": {"version": VERSION, "hssp_settings": homology.get("settings", {}),
                       "inherited_parameters": inherited.get("parameters", {}),
                       "excluded_parents_retained_as_connectivity_bridges": True},
        "audit_source": "../audit.json",
        "limitations": "HSSP metadata uses declared sequence-alignment rules with a heuristic candidate screen, not exhaustive biological family annotations. Separation under combined declared constraints does not certify the absence of unknown remote homology."}
    outputs = {}
    for name, pool_name in (("swap_only", "swap"), ("mixed", "mixed")):
        training = sample_pairs(pools[pool_name]["train"], count, seed, name + "_train")
        output = dict(manifest, parents=[dict(p) for p in new_parents], pairs=training + heldout,
                      homology=homology_metadata, selection=dict(selection, training_condition=name))
        outputs[name] = output
    mapping = []
    for pid, parent in sorted(source_parents.items()):
        component = component_of[pid]
        mapping.append({"parent_id": pid, "eligible": pid in eligible,
                        "source_split": parent["split"], "source_group": parent["homology_group"],
                        "hssp_family": homology["membership"].get(domain_name(pid)),
                        "component": component, "new_split": parent_split.get(pid)})
    summary = {
        "status": "planned_not_written_not_trained", "version": VERSION, "seed": seed,
        "source_pairs": len(manifest["pairs"]), "source_parents": len(source_parents),
        "source_swap_parents": graph["source_swap_parents"],
        "eligible_parents": len(eligible), "excluded_parents": len(graph["excluded"]),
        "excluded_swap_parents_without_hssp": [r["parent_id"] for r in graph["excluded"]
            if r["reasons"] == ["not_covered_by_hssp"]],
        "eligible_components": len(assignment),
        "parent_counts": dict(Counter(parent_split.values())),
        "component_counts": dict(Counter(assignment.values())),
        "pool_counts": {name: {split: len(pool[split]) for split in SPLITS} for name, pool in pools.items()},
        "selected_pair_counts_per_head": counts,
        "training_swap_counts": {name: sum(is_swap(p) for p in output["pairs"]
            if parent_split[p["parent_id"]] == "train") for name, output in outputs.items()},
        "selected_pair_parent_counts": {name: {split: len({p["parent_id"] for p in output["pairs"]
            if parent_split[p["parent_id"]] == split}) for split in SPLITS} for name, output in outputs.items()},
        "selected_pair_component_counts": {name: {split: len({component_of[p["parent_id"]]
            for p in output["pairs"] if parent_split[p["parent_id"]] == split})
            for split in SPLITS} for name, output in outputs.items()},
        "parent_transitions": dict(Counter(f"{p['source_split']}->{p['new_split']}"
                                           for p in mapping if p["eligible"])),
        "isolation": proof, "same_parent_cohort": True, "identical_swap_validation_test": True,
        "source_pair_records_and_targets_unchanged": True,
        "historical_data_previously_used": True,
        "homology_limitations": homology_metadata["limitations"],
        "structures": "absolute paths into the hash-verified source dataset; keep that source available"}
    audit = {"policy": selection, "summary": summary, "parent_mapping": mapping,
             "exclusions": graph["excluded"], "components": graph["components"],
             "component_assignment": assignment, "links": graph["edges"],
             "source_unique_sequences": graph["source_unique_sequences"], "isolation": proof}
    return outputs, audit, summary


def write_json(path, data):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run(args):
    source, homology_path = args.source.resolve(), args.homology.resolve()
    with source.open(encoding="utf-8-sig") as handle:
        manifest = json.load(handle)
    with homology_path.open(encoding="utf-8-sig") as handle:
        homology = json.load(handle)
    outputs, audit, summary = prepare(manifest, homology, source.parent, args.seed,
                                      args.train_pairs, args.validation_pairs, args.test_pairs)
    hashes = {"source_manifest": {"path": str(source), "sha256": sha256(source)},
              "hssp_metadata": {"path": str(homology_path), "sha256": sha256(homology_path)},
              "preparation_code": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)}}
    if args.homology_source_ref:
        hashes["hssp_metadata"]["declared_source_ref"] = args.homology_source_ref
    if args.source_ref:
        hashes["source_manifest"]["declared_source_ref"] = args.source_ref
    audit["sources"] = hashes
    summary["sources"] = hashes
    if args.dry_run:
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "audit.json", audit)
    records = {}
    source_pairs = {p["pair_id"]: p for p in manifest["pairs"]}
    for name, dataset in outputs.items():
        directory = output_dir / name
        directory.mkdir()
        dataset["selection"]["source_hashes"] = hashes
        selected_source_hash = pair_fingerprint(source_pairs[p["pair_id"]] for p in dataset["pairs"])
        dataset["selection"]["selected_source_pair_records_sha256"] = selected_source_hash
        path = directory / "stability_pairs.json"
        write_json(path, dataset)
        reloaded, parents, pairs = load_dataset(path)
        if pair_fingerprint(reloaded["pairs"]) != selected_source_hash:
            raise ValueError("Written pair sequences/targets/provenance differ from source records")
        actual = dict(Counter(p["split"] for p in pairs))
        if actual != summary["selected_pair_counts_per_head"]:
            raise ValueError("Loader pair counts differ from prepared counts")
        if set(parents) != {p["parent_id"] for p in dataset["parents"]}:
            raise ValueError("Loader parent cohort differs")
        if name == "swap_only" and not all(p["is_swap"] for p in pairs):
            raise ValueError("Swap-only loader found a composition-changing pair")
        records[name] = {"path": str(path), "sha256": sha256(path), "loader_validated": True,
                         "selected_source_pair_records_sha256": selected_source_hash,
                         "source_pair_records_verified_after_reload": True}
    summary["status"] = "prepared_and_loader_validated_not_trained"
    summary["manifests"] = records
    write_json(output_dir / "audit.json", audit)
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Data/processed/vani_training_v2/stability_pairs.json"))
    parser.add_argument("--homology", type=Path, default=Path("Analysis/homology_domains/hssp/domain_clusters.json"))
    parser.add_argument("--output", type=Path, default=Path("Data/processed/family_retrain_20261128"))
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--source-ref", help="Declared Git revision supplying the source manifest")
    parser.add_argument("--homology-source-ref", help="Declared Git revision supplying the imported HSSP metadata")
    parser.add_argument("--train-pairs", type=int, default=0, help="0 uses every eligible train swap and an equal-size mixed sample")
    parser.add_argument("--validation-pairs", type=int, default=1500)
    parser.add_argument("--test-pairs", type=int, default=1500)
    parser.add_argument("--dry-run", action="store_true", help="Report proposed counts without writing manifests")
    args = parser.parse_args()
    if args.train_pairs < 0:
        parser.error("--train-pairs must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
