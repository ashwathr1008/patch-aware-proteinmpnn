#!/usr/bin/env python
"""Verify saved side-chain statistics without coordinates or a contact cache.

Recomputes subsets, nested weighting, ties, and bootstrap intervals independently
from per_pair.csv. Cross-checks the JSON, per-seed counts, and frozen test rows.
This does not validate the upstream contact/coordinate measurements. The
historical hydrogen-bond and endpoint-RMSF limitations remain documented in README.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parents[1] / "results"
BOOL_FIELDS = {"frozen_correct", "zero_zero_all_seeds", "clash_sign_reversal_across_seeds", "consistent_nonzero_clash_sign"}
LIST_FIELDS = {"clashes_A_per_seed", "clashes_B_per_seed", "clash_contrasts_per_seed", "hbond_contrasts_per_seed"}
TEXT_FIELDS = {"pair_id", "family", "parent"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pairs(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            parsed = {}
            for key, value in row.items():
                if key in TEXT_FIELDS:
                    parsed[key] = value
                elif key in BOOL_FIELDS:
                    require(value in {"True", "False"}, "Invalid boolean: " + key)
                    parsed[key] = value == "True"
                elif key in LIST_FIELDS:
                    parsed[key] = [int(v) for v in value.split(";")]
                else:
                    parsed[key] = float(value)
                    require(math.isfinite(parsed[key]), "Nonfinite value: " + key)
            rows.append(parsed)
    return rows


def subsets(pairs):
    primary = lambda p: p["median_direct_patch_rmsd_AB"] <= 0.5
    filters = {
        "primary_similar_backbone_0.5A": primary,
        "tighter_0.25A": lambda p: p["median_direct_patch_rmsd_AB"] <= 0.25,
        "looser_1.0A": lambda p: p["median_direct_patch_rmsd_AB"] <= 1.0,
        "all_seeds_under_0.5A": lambda p: p["max_direct_patch_rmsd_AB"] <= 0.5,
        "parent_like_scaffold": lambda p: primary(p) and p["median_parent_patch_rmsd_A"] <= 0.5 and p["median_parent_patch_rmsd_B"] <= 0.5,
        "full_cohort": lambda p: True,
        "complementary_above_0.5A": lambda p: not primary(p),
        "primary_excluding_7BPM": lambda p: primary(p) and p["parent"] != "7BPM.pdb",
        "primary_only_7BPM": lambda p: primary(p) and p["parent"] == "7BPM.pdb",
        "consistent_sign_primary": lambda p: primary(p) and p["consistent_nonzero_clash_sign"],
    }
    return {name: [p for p in pairs if keep(p)] for name, keep in filters.items()}


def endpoint(pairs, prediction, target, draws=10000):
    """Independent implementation of equal-parent, then equal-family scoring."""
    require(bool(pairs), "Empty endpoint")
    grouped = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        pred, truth = p[prediction], p[target]
        require(abs(truth) > 1e-8, "Zero/near-zero target requires explicit handling")
        credit = 0.5 if abs(pred) <= 1e-8 else float((pred > 0) == (truth > 0))
        grouped[p["family"]][p["parent"]].append(credit)
    family = {}
    for name, parents in sorted(grouped.items()):
        family[name] = {
            "concordance": statistics.mean(statistics.mean(v) for _, v in sorted(parents.items())),
            "pairs": sum(len(v) for v in parents.values()),
            "parents": len(parents),
        }
    values = [f["concordance"] for f in family.values()]
    point = statistics.mean(values)
    rng = random.Random(137)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))

    def percentile(q):
        index = (len(samples) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return samples[lo] + (index - lo) * (samples[hi] - samples[lo])

    ci = [100 * percentile(0.025), 100 * percentile(0.975)]
    ties = [p for p in pairs if p[prediction] == 0]
    non_ties = [p for p in pairs if p[prediction] != 0]
    agrees = sum((p[prediction] > 0) == (p[target] > 0) for p in non_ties)
    zero_zero = sum(p["zero_zero_all_seeds"] for p in ties)
    return {
        "pairs": len(pairs),
        "parents": len({p["parent"] for p in pairs}),
        "families_contributing": len(values),
        "family_balanced_concordance": point,
        "percentage_points_from_chance": 100 * point - 50,
        "interval_95_percent": ci,
        "excludes_chance": not (ci[0] <= 50 <= ci[1]),
        "raw_counts": {
            "total": len(pairs), "predicted_ties": len(ties),
            "zero_zero_ties": zero_zero, "other_ties": len(ties) - zero_zero,
            "informative_non_tie": len(non_ties),
            "non_tie_agreements": agrees, "non_tie_disagreements": len(non_ties) - agrees,
        },
        "fraction_tied": len(ties) / len(pairs),
        "non_tie_concordance": agrees / len(non_ties) if non_ties else None,
        "non_tie_denominator": len(non_ties),
        "per_family": family,
        "leave_one_family_out": {
            f: statistics.mean(v["concordance"] for name, v in family.items() if name != f)
            for f in family if len(pairs) - family[f]["pairs"] >= 2
        },
    }


def compare(actual, expected, context):
    if isinstance(actual, dict):
        for key, value in actual.items():
            require(key in expected, "Missing key: " + context + "/" + key)
            compare(value, expected[key], context + "/" + key)
    elif isinstance(actual, list):
        require(len(actual) == len(expected), "List length mismatch: " + context)
        for i, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, context + "/" + str(i))
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require(isinstance(expected, (int, float)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), "Numeric mismatch: " + context)
    else:
        require(actual == expected, "Mismatch: " + context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write deterministic saved_verification.json after verification")
    mode.add_argument("--check", action="store_true", help="Also check saved_verification.json and its provenance")
    args = parser.parse_args()
    pairs = read_pairs(RESULTS / "per_pair.csv")
    saved = json.loads((RESULTS / "sidechain_fit.json").read_text(encoding="utf-8"))
    provenance_path = RESULTS.parent / "figures/provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    require(hashlib.sha256((RESULTS / "sidechain_fit.json").read_bytes()).hexdigest()
            == provenance["inputs"]["fit_sha256"], "Historical fit checksum mismatch")
    keyed = {p["pair_id"]: p for p in pairs}
    require(len(keyed) == len(pairs), "Duplicate pair IDs")
    saved_pairs = {p["pair_id"]: p for p in saved["pairs"]}
    require(len(saved_pairs) == len(saved["pairs"]) and set(keyed) == set(saved_pairs), "CSV/JSON pair coverage mismatch")
    for pid, pair in keyed.items():
        compare(pair, saved_pairs[pid], "pair/" + pid)
    with (REPO / "Analysis/local_heads/heldout_predictions.csv").open(encoding="utf-8", newline="") as stream:
        truth = {r["pair_id"]: r for r in csv.DictReader(stream) if r["split"] == "test" and r["run_id"] == "frozen"}
    require(set(keyed) == set(truth), "Pair IDs do not match frozen test cohort")
    for pid, p in keyed.items():
        t = truth[pid]
        compare({"parent": p["parent"], "family": p["family"], "target": p["measured_A_minus_B"], "score": p["frozen_A_minus_B"]},
                {"parent": t["parent_id"], "family": t["hssp_family"], "target": float(t["target"]), "score": float(t["canonical_score"])}, "test mapping/" + pid)
        require(p["frozen_correct"] == (p["frozen_A_minus_B"] * p["measured_A_minus_B"] > 0), "Frozen correctness mismatch")

    seeds = defaultdict(dict)
    with (RESULTS / "per_seed.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            pid, seed = row["pair_id"], int(row["seed"])
            require(seed not in seeds[pid], "Duplicate pair/seed row")
            seeds[pid][seed] = row
    require(set(seeds) == set(keyed), "Per-seed coverage mismatch")
    for pid, p in keyed.items():
        require(set(seeds[pid]) == {0, 1, 2}, "Incomplete three-seed record")
        rows = [seeds[pid][s] for s in (0, 1, 2)]
        ca, cb = ([int(s[k]) for s in rows] for k in ("clashes_A", "clashes_B"))
        cd = [b - a for a, b in zip(ca, cb)]
        hd = [int(s["hbonds_A"]) - int(s["hbonds_B"]) for s in rows]
        compare({"clashes_A_per_seed": ca, "clashes_B_per_seed": cb,
                 "clash_contrasts_per_seed": cd, "hbond_contrasts_per_seed": hd,
                 "median_clash_contrast": statistics.median(cd), "median_hbond_contrast": statistics.median(hd),
                 "zero_zero_all_seeds": all(v == 0 for v in ca + cb),
                 "clash_sign_reversal_across_seeds": len({v > 0 for v in cd if v != 0}) > 1,
                 "consistent_nonzero_clash_sign": all(v != 0 for v in cd) and len({v > 0 for v in cd}) == 1}, p, "seed counts/" + pid)
        rounded = statistics.median(float(s["direct_patch_rmsd_AB"]) for s in rows)
        require(abs(rounded - p["median_direct_patch_rmsd_AB"]) <= 0.000051, "Rounded seed geometry mismatch")

    blocks = 0
    primary = None
    for name, rows in subsets(pairs).items():
        compare({"pairs": len(rows), "parents": len({p["parent"] for p in rows}), "families": len({p["family"] for p in rows})},
                saved["result"]["subset_sizes"][name], "subset/" + name)
        configurations = {
            "vs_measured_stability": (rows, "median_clash_contrast", "measured_A_minus_B"),
            "vs_frozen_preference": (rows, "median_clash_contrast", "frozen_A_minus_B"),
            "vs_measured_strict_polar_excluded": (rows, "median_clash_contrast_strict_polar_excluded", "measured_A_minus_B"),
            "hbonds_vs_measured_exploratory": (rows, "median_hbond_contrast", "measured_A_minus_B"),
            "vs_measured_frozen_correct": ([p for p in rows if p["frozen_correct"]], "median_clash_contrast", "measured_A_minus_B"),
            "vs_measured_frozen_incorrect": ([p for p in rows if not p["frozen_correct"]], "median_clash_contrast", "measured_A_minus_B"),
        }
        for label, (selected, prediction, target) in configurations.items():
            computed = endpoint(selected, prediction, target) if selected else {"pairs": 0}
            compare(computed, saved["result"]["endpoints"][name][label], name + "/" + label)
            if name == "primary_similar_backbone_0.5A" and label == "vs_measured_stability":
                primary = computed
            blocks += 1
    source_files = [RESULTS / name for name in ("per_pair.csv", "per_seed.csv", "sidechain_fit.json")]
    source_files += [REPO / "Analysis/local_heads/heldout_predictions.csv", provenance_path]
    source_files += [Path(__file__).with_name(name) for name in ("sidechain_fit.py", "geometry_sidechain.py")]
    summary = {
        "schema_version": 1,
        "scope": "Independent downstream verification of saved tables; no new inference or contact enumeration",
        "pairs_checked": len(pairs),
        "pair_seed_rows_checked": sum(len(v) for v in seeds.values()),
        "endpoint_blocks_recomputed": blocks,
        "primary_clash_endpoint": primary,
        "checks": ["historical fit checksum", "CSV/JSON pair values", "frozen test-cohort mapping and target orientation", "three-seed clash and hydrogen-bond contrast aggregation", "rounded direct geometry", "all ten subset definitions", "nested parent/family weights", "ties and non-ties", "10000-draw family bootstrap intervals", "leave-one-family-out summaries"],
        "limitations": {
            "upstream_coordinates_and_contacts": "Not regenerated: required prediction archive and contact cache are not committed",
            "hydrogen_bond_endpoint": "Archived count is a proxy: H* deduplication can merge distinct heavy-atom donors. Numerical reproduction does not validate the intended donor-acceptor count; exclude from biological interpretation until corrected and regenerated.",
            "endpoint_rmsf": "One shared endpoint is used with two patches but the archived calculation uses the first patch for both contexts, leaving one exchanged-site RMSF absent. Auxiliary summaries need context-specific regeneration.",
            "inference": "The primary interval includes 50%; it does not establish equivalence or absence of a stability association. Secondary intervals are pointwise and unadjusted.",
        },
        "reuse_guards": {
            "hydrogen_bond_proxy": "Disabled by default in current scorer; explicit legacy flag and warning required for archived proxy counts",
            "endpoint_rmsf": "Current geometry code skips ambiguous endpoint patch contexts, records exclusions, and warns; per-pair geometry remains available",
            "archived_outputs": "Historical measurements remain unchanged; guards do not retroactively correct auxiliary values",
        },
        "sources": [{"path": p.relative_to(REPO).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in source_files],
        "generator": {"path": Path(__file__).resolve().relative_to(REPO).as_posix(), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
    summary_path = RESULTS / "saved_verification.json"
    if args.write:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    elif args.check:
        require(summary_path.is_file(), "Missing saved_verification.json; generate with --write")
        require(json.loads(summary_path.read_text(encoding="utf-8")) == summary, "Saved verification or provenance mismatch")
    print(f"PASS: {len(pairs)} pairs, {sum(len(v) for v in seeds.values())} seed rows, and {blocks} endpoint blocks reproduce")
    print(f"Primary: {primary['pairs']} pairs, {100 * primary['family_balanced_concordance']:.2f}% concordance, "
          f"95% CI [{primary['interval_95_percent'][0]:.2f}, {primary['interval_95_percent'][1]:.2f}], "
          f"{primary['raw_counts']['predicted_ties']} ties")
    print("Scope: saved-table validation only; upstream contact/coordinate measurements and documented auxiliary limitations remain")


if __name__ == "__main__":
    main()
