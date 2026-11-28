"""Expand only training; retain the exact prior 1500 validation and test pairs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import bootstrap
sys.path.insert(0, str(bootstrap.PROJECT / "Code"))
from scorer.data import load_dataset


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair_fingerprint(pairs):
    return hashlib.sha256(json.dumps(sorted(pairs, key=lambda p: p["pair_id"]), sort_keys=True).encode()).hexdigest()


def expanded_manifest(full, prior):
    source_parents = {p["parent_id"]: p for p in full["parents"]}
    prior_parents = {p["parent_id"]: p for p in prior["parents"]}
    source_pairs = {p["pair_id"]: p for p in full["pairs"]}
    for pair in prior["pairs"]:
        if source_pairs.get(pair["pair_id"]) != pair:
            raise ValueError("Prior pair differs from its original source")
        parent = source_parents[pair["parent_id"]]
        old = prior_parents[pair["parent_id"]]
        if any(parent[key] != old[key] for key in ("split", "homology_group", "reference_sequence", "pdb_sha256")):
            raise ValueError("Prior parent/group definitions changed")
    training = [p for p in full["pairs"] if source_parents[p["parent_id"]]["split"] == "train"]
    heldout = [p for p in prior["pairs"] if prior_parents[p["parent_id"]]["split"] in ("validation", "test")]
    active = {p["parent_id"] for p in training + heldout}
    result = dict(full, pairs=training + heldout,
                  parents=[dict(p) for p in full["parents"] if p["parent_id"] in active])
    for split in ("validation", "test"):
        expected = [p for p in prior["pairs"] if prior_parents[p["parent_id"]]["split"] == split]
        actual = [p for p in result["pairs"] if source_parents[p["parent_id"]]["split"] == split]
        if pair_fingerprint(expected) != pair_fingerprint(actual):
            raise ValueError("Held-out examples were changed")
    return result


def main():
    directory = bootstrap.HERE / "training_experiments"
    output = directory / "data/expanded_swaps/stability_pairs.json"
    full_path = bootstrap.PROJECT / "Data/processed/vani_training_v3/stability_pairs.json"
    prior_path = bootstrap.PROJECT / "Data/processed/vani_training_v3_10k/stability_pairs.json"
    full, _, _ = load_dataset(full_path)
    prior, _, _ = load_dataset(prior_path)
    data = expanded_manifest(full, prior)
    fingerprints = {}
    by_parent = {p["parent_id"]: p for p in data["parents"]}
    for split in ("validation", "test"):
        fingerprints[split] = pair_fingerprint([p for p in data["pairs"] if by_parent[p["parent_id"]]["split"] == split])
    for parent in data["parents"]:
        source = (full_path.parent / parent["pdb_path"]).resolve()
        parent["pdb_path"] = os.path.relpath(source, output.parent).replace("\\", "/")
    data["selection"] = {"method": "all original train pairs plus exact prior validation/test examples",
                         "source_sha256": digest(full_path), "prior_sha256": digest(prior_path),
                         "heldout_fingerprints": fingerprints, "test_previously_inspected": True}
    text = json.dumps(data, indent=2) + "\n"
    if output.exists() and output.read_text(encoding="utf-8") != text:
        raise ValueError("Existing prepared experiment differs; use a separate campaign")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    _, parents, pairs = load_dataset(output)
    if not all(p["is_swap"] for p in pairs):
        raise ValueError("Expected swaps only")
    counts = dict(Counter(p["split"] for p in pairs))
    if counts != {"train": 29631, "validation": 1500, "test": 1500}:
        raise ValueError("Unexpected expanded partitions")
    summary = {"status": "prepared_not_trained", "counts": counts, "parents": len(parents),
               "groups": len({p["homology_group"] for p in parents.values()}),
               "full_source_sha256": digest(full_path), "prior_10k_sha256": digest(prior_path),
               "expanded_sha256": digest(output), "heldout_fingerprints": fingerprints,
               "test_previously_inspected": True, "no_training_or_tuning_started": True}
    (directory / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
