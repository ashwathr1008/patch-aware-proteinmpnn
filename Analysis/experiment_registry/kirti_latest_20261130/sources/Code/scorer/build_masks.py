"""Build patch masks for every pair in the mixed pool, swaps and single substitutions alike.

`local_region` in Code/scorer/prepare_local_cohort.py only accepts two exchanged
identities, so the 43,729 single substitutions in the resolved mixed pool have no mask. The
rule generalises without choosing anything new: take every changed position, then fill to
ten by minimum squared Ca distance to the nearest changed site, breaking ties by model
index. A swap keeps its eight neighbours; a single substitution takes nine.

The sort key is `(squared_distance, index)`, so ties break by model index exactly as the
tuple ordering in the original does. Distances stay squared -- monotone in distance, and it
avoids introducing sqrt rounding the original never had.

Acceptance test: the 30,082 swap masks already recorded in Analysis/local_heads/
cohort_members.csv must be reproduced exactly, position for position. A generalisation that
cannot reproduce the special case it generalises is wrong.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REGION = 10


def valid(atoms):
    return (len(atoms) == 4 and
            all(len(xyz) == 3 and all(math.isfinite(v) for v in xyz) for xyz in atoms))


def local_region(parent, reference, variant, region=REGION):
    native = parent["reference_sequence"]
    if len(reference) != len(variant) or len(reference) != len(native):
        raise ValueError("endpoint length does not match the parent")
    sites = [i for i, (x, y) in enumerate(zip(reference, variant)) if x != y]
    if not sites:
        raise ValueError("no changed positions")
    if len(sites) > region:
        raise ValueError("more than %d changed positions" % region)
    if any(x != native[i] for i, x in enumerate(reference) if i not in sites):
        raise ValueError("reference differs from the parent outside the changed sites")
    coordinates = parent["coordinates"]
    if len(coordinates) != len(native):
        raise ValueError("coordinate count does not match the sequence")
    if any(not valid(coordinates[i]) for i in sites):
        raise ValueError("a changed site has incomplete backbone coordinates")
    ca = [atoms[1] for atoms in coordinates]
    # Only positions with complete finite backbone atoms may serve as neighbours, per the
    # spec's "ten valid same-chain positions"; a short or partly unresolved chain simply
    # yields a smaller region rather than reaching for an invalid residue.
    nearest = sorted((min(sum((x - y) ** 2 for x, y in zip(ca[i], ca[j])) for j in sites), i)
                     for i in range(len(ca)) if i not in sites and valid(coordinates[i]))
    return sites, sorted(sites + [i for _, i in nearest[:region - len(sites)]])



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--members", required=True, type=Path,
                        help="cohort_members.csv; its recorded swap masks are the gate")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code", default="Code", help="repo Code/ dir, for scorer.data")
    args = parser.parse_args()
    sys.path.insert(0, str(args.code))
    from scorer.data import load_dataset

    by_id = {p["parent_id"]: p for p in parents} if isinstance(parents, list) else parents
    pool = json.loads(args.pool.read_text())["pairs"]
    print("pool pairs: %d  parents: %d" % (len(pool), len(by_id)), flush=True)

    cache, masks, failures = {}, {}, defaultdict(int)
    for pair in pool:
        parent = by_id[pair["parent_id"]]
        key = (pair["parent_id"], pair["reference_sequence"], pair["variant_sequence"])
        if key not in cache:
            try:
                cache[key] = local_region(parent, pair["reference_sequence"],
                                          pair["variant_sequence"])
            except ValueError as problem:
                cache[key] = str(problem)
        got = cache[key]
        if isinstance(got, str):
            failures[got] += 1
            continue
        masks[pair["pair_id"]] = {"changed_sites": got[0], "region_indices": got[1]}

    print("masks built: %d   failures: %s" % (len(masks), dict(failures) or "none"), flush=True)
    sizes = defaultdict(int)
    for m in masks.values():
        sizes[(len(m["changed_sites"]), len(m["region_indices"]))] += 1
    print("(changed, region) sizes:", dict(sorted(sizes.items())), flush=True)

    # Acceptance test: reproduce every recorded swap mask, including the validation and test
    # swaps that are not in the training pool. Indexed by pair_id off the whole manifest.
    manifest_by_id = {p["pair_id"]: p for p in all_pairs}
    checked = mismatched = missing = 0
    for row in csv.DictReader(args.members.open()):
        if not (row["region_indices"] or "").strip():
            continue
        pair = manifest_by_id.get(row["pair_id"])
        parent = by_id.get(row["parent_id"])
        if pair is None or parent is None:
            missing += 1
            continue
        want_sites = json.loads(row["swapped_indices"])
        want_region = json.loads(row["region_indices"])
        try:
            sites, region = local_region(parent, pair["reference_sequence"],
                                         pair["variant_sequence"])
        except ValueError as problem:
            mismatched += 1
            if mismatched <= 3:
                print("  RAISED %s: %s" % (row["pair_id"][:12], problem))
            continue
        checked += 1
        if sites != want_sites or region != want_region:
            mismatched += 1
            if mismatched <= 3:
                print("  MISMATCH %s\n    sites %s vs %s\n    region %s vs %s"
                      % (row["pair_id"][:12], sites, want_sites, region, want_region))
    print("rows not found in manifest/parents: %d" % missing)

    print()
    print("recorded swap masks reproduced: %d checked, %d mismatched" % (checked, mismatched))
    if mismatched:
        raise SystemExit("Refusing to write: generalisation does not reproduce recorded masks.")
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump({"region": REGION, "masks": masks}, handle)
    print("wrote %s" % args.output)


if __name__ == "__main__":
    main()
