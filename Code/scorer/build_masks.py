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

The command refuses incomplete pool coverage or an incomplete acceptance table. For another
audited cohort, set --expected-recorded-masks to its expected number of recorded mask rows;
the default is the published cohort's 30,082 rows, including repeated held-out rows by condition.

Dataset validation uses scorer.data, imported unchanged from repository commit
9862eb2a5a6b4fb5356be7176010a7145b7cd69d (Code/scorer/data.py).
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REGION = 10
EXPECTED_RECORDED_MASKS = 30082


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



def index_unique(rows, key, label):
    indexed = {}
    for row in rows:
        identifier = row[key]
        if identifier in indexed:
            raise ValueError("duplicate %s: %s" % (label, identifier))
        indexed[identifier] = row
    return indexed


def run(args, load_dataset):
    _, parents, all_pairs = load_dataset(str(args.manifest))
    by_id = index_unique(parents, "parent_id", "parent") if isinstance(parents, list) else parents
    if any(key != parent["parent_id"] for key, parent in by_id.items()):
        raise ValueError("parent mapping key does not match parent_id")
    manifest_by_id = index_unique(all_pairs, "pair_id", "manifest pair")
    pool = json.loads(args.pool.read_text(encoding="utf-8-sig"))["pairs"]
    index_unique(pool, "pair_id", "pool pair")
    if not pool:
        raise ValueError("the pool is empty")
    print("pool pairs: %d  parents: %d" % (len(pool), len(by_id)), flush=True)

    cache, masks, failures = {}, {}, defaultdict(int)
    for pair in pool:
        parent = by_id.get(pair["parent_id"])
        original = manifest_by_id.get(pair["pair_id"])
        if parent is None:
            raise ValueError("unknown pool parent: %s" % pair["parent_id"])
        if original is None or any(original[key] != pair[key] for key in
                                   ("parent_id", "reference_sequence", "variant_sequence")):
            raise ValueError("pool pair is absent from or differs from the manifest: %s" % pair["pair_id"])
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
    if failures or len(masks) != len(pool):
        raise ValueError("incomplete pool masks: %d of %d built; failures: %s"
                         % (len(masks), len(pool), dict(failures)))

    # Acceptance test: reproduce every recorded swap mask, including the validation and test
    # swaps that are not in the training pool. Indexed by pair_id off the whole manifest.
    checked = mismatched = missing = expected = 0
    seen_members = set()
    with args.members.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"condition", "split", "pair_id", "parent_id", "swapped_indices", "region_indices"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("membership table is missing required columns")
        for row in reader:
            key = (row["condition"], row["pair_id"])
            if key in seen_members:
                raise ValueError("duplicate membership row: %s/%s" % key)
            seen_members.add(key)
            if row["condition"] not in ("swap", "mixed") or row["split"] not in ("train", "validation", "test"):
                raise ValueError("invalid membership condition or split: %s" % row["pair_id"])
            recorded = ((row["region_indices"] or "").strip(), (row["swapped_indices"] or "").strip())
            # Mixed training rows need not have recorded masks. Swap and held-out rows do;
            # an accidentally blank mask must not silently remove a row from the gate.
            if row["condition"] != "swap" and row["split"] == "train" and not any(recorded):
                continue
            expected += 1
            pair = manifest_by_id.get(row["pair_id"])
            parent = by_id.get(row["parent_id"])
            if pair is None or parent is None or not all(recorded):
                missing += 1
                continue
            try:
                if pair["parent_id"] != row["parent_id"]:
                    raise ValueError("recorded parent differs from the manifest pair")
                want_region, want_sites = map(json.loads, recorded)
                if any(not isinstance(value, list) or not value or any(type(i) is not int for i in value)
                       for value in (want_sites, want_region)):
                    raise ValueError("recorded indices must be nonempty integer lists")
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
    print("missing required pairs, parents, or recorded masks: %d" % missing)

    print()
    print("recorded swap masks: %d expected rows, %d checked, %d mismatched"
          % (expected, checked, mismatched))
    if missing or mismatched or checked != expected or expected != args.expected_recorded_masks:
        raise ValueError("incomplete or mismatched recorded masks: expected %d rows, found %d, "
                         "checked %d, missing %d, mismatched %d"
                         % (args.expected_recorded_masks, expected, checked, missing, mismatched))
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump({"region": REGION, "masks": masks}, handle)
    print("wrote %s" % args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--members", required=True, type=Path,
                        help="cohort_members.csv; its recorded swap masks are the gate")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code", default="Code", help="repo Code/ dir, for scorer.data")
    parser.add_argument("--expected-recorded-masks", type=int, default=EXPECTED_RECORDED_MASKS,
                        help="required recorded mask rows (default: %(default)s); set explicitly for another audited cohort")
    args = parser.parse_args()
    if args.expected_recorded_masks < 1:
        parser.error("--expected-recorded-masks must be positive")
    sys.path.insert(0, str(args.code))
    from scorer.data import load_dataset

    try:
        run(args, load_dataset)
    except ValueError as problem:
        raise SystemExit("Refusing to write: %s" % problem) from problem


if __name__ == "__main__":
    main()
