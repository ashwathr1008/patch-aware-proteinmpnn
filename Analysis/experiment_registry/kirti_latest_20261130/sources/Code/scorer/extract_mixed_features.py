"""Extract 173-channel frozen decoder states for the mixed cohort: swaps and point mutants.

`extract_fullchain_features.py` synthesises both endpoints of a contrast by exchanging two
residues, so it cannot express a single substitution -- the 43,729 point mutants in the
resolved mixed pool have no pair of arrangements to build. This driver takes the endpoint
sequences as given and reuses the feature path unchanged: the same `tied_featurize`, the
same `make_orders`, and the same `arrangement_features`, so a row produced here is the same
function of (structure, sequence) as a row in the swap cache.

Two consequences of reusing that path, both deliberate and both worth stating in the report
rather than discovering later:

  * The eight decoding orders are averaged INTO the channels (the engineered block is the
    per-order mean; the decoder state is the first order). The experiment spec also asks to
    "average endpoint predictions across all eight orders before scoring", which is a
    prediction-level average and would need eight rows per endpoint. Feature-level averaging
    is what the clean re-run used and what this keeps.
  * `make_orders` here hashes "swap_orders_v1|label|seed", while `scorer.data.fixed_orders`
    hashes "stability_orders_v1|seed|parent". Both give eight fixed orders at seed 137 but
    they are different permutations, so the frozen reference computed on this cache will not
    reproduce the published pilot figure to the digit. Every arm in this study shares this
    cache, so the comparisons among them are unaffected.

Endpoints are deduplicated per parent. A parent's wild-type reference is shared by thousands
of pairs, so the 113,737 cohort pairs need only ~111k distinct arrangements rather than
227k -- `row_a`/`row_b` index into the shared table.
"""
import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baseline"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scoring"))
sys.path.insert(0, str(HERE.parent))
import run_baseline as baseline  # noqa: E402
from score_swaps_full import make_orders  # noqa: E402
from extract_fullchain_features import arrangement_features, load_model  # noqa: E402
from build_masks import local_region  # noqa: E402


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_cohort(pool, members, manifest_pairs, parents, held_out=True):
    """Every pair to featurize: the resolved training pool plus the frozen val/test swaps.

    The held-out swaps are deliberately taken from `cohort_members.csv` rather than
    re-derived, because the spec requires the exact pilot validation and test pair IDs.
    """
    by_id = {p["pair_id"]: p for p in manifest_pairs}
    cohort, seen = [], set()
    for pair in pool:
        cohort.append((pair, "train"))
        seen.add(pair["pair_id"])
    held = 0
    if not held_out:
        # Cross-validation mode: the whole pool is the cohort and `partition` carves the
        # folds, so appending the pilot's fixed validation and test swaps would put their
        # families back in play and defeat the point of holding them out.
        print("cohort: %d pairs (cross-validation, no fixed held-out split)" % len(cohort),
              flush=True)
        return cohort
    for row in members:
        if row["split"] == "train" or row["pair_id"] in seen:
            continue
        pair = by_id.get(row["pair_id"])
        if pair is None:
            raise ValueError("held-out pair %s is absent from the manifest" % row["pair_id"])
        # The driver's committed-split path matches "val", not "validation".
        cohort.append((pair, "val" if row["split"] == "validation" else row["split"]))
        seen.add(row["pair_id"])
        held += 1
    print("cohort: %d pairs (%d training, %d held out)" % (len(cohort), len(pool), held),
          flush=True)
    return cohort


def run(args):
    import numpy
    import torch

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sys.path.insert(0, str(args.code))
    from scorer.data import load_dataset

    _, parents, manifest_pairs = load_dataset(str(args.manifest))
    by_parent = {p["parent_id"]: p for p in parents} if isinstance(parents, list) else parents
    pool = json.loads(args.pool.read_text())["pairs"]
    with args.members.open(newline="", encoding="utf-8-sig") as handle:
        members = [r for r in csv.DictReader(handle) if r["condition"] == "swap"]
    family_of = {r["parent_id"]: r["hssp_family"] for r in members}
    component_of = {r["parent_id"]: r["component"] for r in members}
    split_of = {r["parent_id"]: r["split"] for r in members}
    cohort = build_cohort(pool, members, manifest_pairs, by_parent,
                          held_out=not args.cross_validation)

    # Which distinct arrangements each parent needs, in a deterministic order.
    needed = defaultdict(list)
    for pair, _ in cohort:
        for sequence in (pair["reference_sequence"], pair["variant_sequence"]):
            if sequence not in needed[pair["parent_id"]]:
                needed[pair["parent_id"]].append(sequence)
    total = sum(len(v) for v in needed.values())
    print("distinct arrangements: %d across %d parents" % (total, len(needed)), flush=True)

    model, utils, device, checkpoint_sha = load_model(
        args.mpnn_dir, args.model_type, args.device, args.require_cuda, torch)

    states, lengths, width, filled = None, numpy.zeros(total, dtype=numpy.int16), None, 0
    row_of, passes = {}, 0
    for position, parent_id in enumerate(sorted(needed), start=1):
        parent = by_parent[parent_id]
        sequence, coordinates = parent["reference_sequence"], parent["coordinates"]
        chain = {"name": parent_id, "seq_chain_A": sequence, "seq": sequence,
                 "num_of_chains": 1, "coords_chain_A": {
                     "N_chain_A": [c[0] for c in coordinates],
                     "CA_chain_A": [c[1] for c in coordinates],
                     "C_chain_A": [c[2] for c in coordinates],
                     "O_chain_A": [c[3] for c in coordinates]}}
        packed = utils.tied_featurize([copy.deepcopy(chain)], device, {parent_id: (["A"], [])})
        features = {"X": packed[0], "mask": packed[2], "chain_M": packed[4] * packed[10],
                    "chain_encoding_all": packed[5], "residue_idx": packed[12]}
        orders = [o["order"] for o in make_orders(len(sequence), args.orders,
                                                  args.order_seed, parent_id)]
        sequences = needed[parent_id]
        blocks = arrangement_features(model, features, sequences, orders, torch,
                                      args.batch_size)
        passes += args.orders * -(-len(sequences) // args.batch_size)
        stacked = numpy.concatenate(blocks, axis=0)
        if width is None:
            width = stacked.shape[2]
            states = numpy.zeros((total, args.max_length, width), dtype=numpy.float16)
        length = stacked.shape[1]
        if length > args.max_length:
            raise ValueError("Chain of %d exceeds --max-length %d" % (length, args.max_length))
        for offset, item in enumerate(sequences):
            states[filled, :length, :] = stacked[offset]
            lengths[filled] = length
            row_of[(parent_id, item)] = filled
            filled += 1
        if position % 10 == 0 or position == len(needed):
            print("  %d/%d parents, %d arrangements" % (position, len(needed), filled),
                  flush=True)

    manifest = []
    for pair, split in cohort:
        parent = by_parent[pair["parent_id"]]
        sites, region = local_region(parent, pair["reference_sequence"],
                                     pair["variant_sequence"])
        native = parent["reference_sequence"]
        a, b = pair["variant_sequence"], pair["reference_sequence"]
        manifest.append({
            "contrast_id": pair["pair_id"], "domain": pair["parent_id"],
            # `partition` groups folds by this column. Grouping by component rather than
            # HSSP family is strictly safer: 55 components carry 56 families, so one
            # component holds two, and grouping by family would split it across folds.
            "family": (component_of.get(pair["parent_id"]) if args.group_by == "component"
                       else family_of.get(pair["parent_id"])),
            "hssp_family": family_of.get(pair["parent_id"]),
            "component": component_of.get(pair["parent_id"]),
            "split": split,
            # A = variant, B = reference, d = stability(A) - stability(B) = -ddg, per the
            # cohort audit's ranking_orientation. Getting this sign backwards would invert
            # every learned preference while leaving every count and interval unchanged.
            "row_a": row_of[(pair["parent_id"], a)],
            "row_b": row_of[(pair["parent_id"], b)],
            "d": -pair["ddg"],
            "uncertainty": pair.get("uncertainty"),
            "resolved": True,
            "changed_sites": len(sites),
            "reference_is_native": b == native,
            "restores_wild_type": any(a[i] == native[i] or b[i] == native[i] for i in sites),
            "region": " ".join(str(p) for p in region),
            "length": len(native),
        })

    if filled != total:
        raise ValueError("Expected %d arrangements, built %d" % (total, filled))
    numpy.save(output / "decoder_states.npy", states[:filled])
    numpy.save(output / "lengths.npy", lengths[:filled])
    with (output / "contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    counts = defaultdict(int)
    for row in manifest:
        counts[row["split"]] += 1
    record = {
        "schema_version": 1, "purpose": "frozen_full_chain_decoder_states_mixed_cohort",
        "model_type": args.model_type, "model_name": baseline.MODEL,
        "upstream_commit": baseline.UPSTREAM_COMMIT, "checkpoint_sha256": checkpoint_sha,
        "pool_sha256": baseline.sha256(args.pool),
        "manifest_sha256": baseline.sha256(args.manifest),
        "device": device, "batch_size": args.batch_size, "order_seed": args.order_seed,
        "orders_per_arrangement": args.orders, "order_generator": "swap_orders_v1",
        "order_averaging": "feature_level",
        "state_width": width, "max_length": args.max_length,
        "contrasts_featurized": len(manifest), "split_counts": dict(counts),
        "grouping": args.group_by, "cross_validation": bool(args.cross_validation),
        "components": len({r["component"] for r in manifest}),
        "single_substitutions": sum(1 for r in manifest if r["changed_sites"] == 1),
        "two_site_changes": sum(1 for r in manifest if r["changed_sites"] == 2),
        "arrangements_featurized": filled, "forward_passes": passes,
        "domains": len(set(r["domain"] for r in manifest)),
        "families": len(set(r["family"] for r in manifest)),
        "cache_bytes": int(states[:filled].nbytes),
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output / "run_record.json", record)
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--members", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mpnn-dir", required=True, type=Path)
    parser.add_argument("--code", default="Code")
    parser.add_argument("--model-type", default="vanilla")
    parser.add_argument("--orders", type=int, default=8)
    parser.add_argument("--order-seed", type=int, default=137)
    parser.add_argument("--max-length", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cross-validation", action="store_true",
                        help="emit the whole pool as one cohort for grouped k-fold, instead "
                             "of the pool plus the pilot's fixed validation and test swaps")
    parser.add_argument("--group-by", choices=("family", "component"), default="family",
                        help="what the `family` column carries, i.e. what folds group on")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--require-cuda", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
