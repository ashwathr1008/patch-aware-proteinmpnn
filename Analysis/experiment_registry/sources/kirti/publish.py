"""Collect the endpoints of every clean-re-run arm into one artifact.

Torch-free by construction: it reads each campaign's `predictions.csv` and recomputes every
endpoint from the saved q values with the same helpers the driver used. Nothing here refits,
so this can be re-run against the artifacts at any time without a GPU.

Three kinds of result, all from one code path:

  per-arm        each head's endpoints, plus the frozen full-chain reference
  within-arm     the spec's three prespecified contrasts inside each arm
  cross-arm      the contrasts that need two campaigns -- the channel ablation, the
                 data-scaling curve, the capacity bound, and the step-budget confound

Every comparison is paired per contrast and aligned by `contrast_id` before scoring, which
is what lets `compare` run the family bootstrap: it emits `family_bootstrap` only when both
sides carry the same contrast ids in the same order, so misalignment degrades loudly to a
sign test rather than silently producing a wrong interval.

Scoring convention is `pooled` throughout -- average q across the three seeds per contrast,
then score once -- matching what the driver publishes. `subgroup_endpoints.py` carries the
per-seed convention and the WT-restoring split for the same runs.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "Code" / "scorer"))

from subgroup_endpoints import load_predictions  # noqa: E402
from train_patch_head import compare, endpoint_block  # noqa: E402

ALL_HEADS = ("whole_chain_mean", "local_mean", "local_attention")
POOLED_HEADS = ("whole_chain_mean", "local_mean")

# Fits expected per arm, as a guard against reporting a truncated campaign.
ARMS = {
    "b173": {"heads": ALL_HEADS, "fits": 72,
             "what": "primary: 173 channels, full data"},
    "a149": {"heads": ALL_HEADS, "fits": 72,
             "what": "ablation: 149 channels (no sequence-conditioned block)"},
    "c152": {"heads": ALL_HEADS, "fits": 72,
             "what": "ablation: 149 + the three scalar summaries, no log-prob vector"},
    "s3": {"heads": ALL_HEADS, "fits": 72,
           "what": "the three scalar summaries alone: no decoder state, no identity"},
    "s24": {"heads": ALL_HEADS, "fits": 72,
            "what": "the whole sequence-conditioned block alone: 21 log-probs + 3 summaries"},
    "e128": {"heads": POOLED_HEADS, "fits": 48,
             "what": "capacity: --hidden 128 at full data"},
    "d50": {"heads": POOLED_HEADS, "fits": 48,
            "what": "data curve: 50% of each family's training rows, 400 steps/epoch"},
    "d25": {"heads": POOLED_HEADS, "fits": 48,
            "what": "data curve: 25%, 400 steps/epoch"},
    "d50-stepcoupled": {"heads": POOLED_HEADS, "fits": 48,
                        "what": "50% under the old step rule (399/308/338 on three folds)"},
    "d25-stepcoupled": {"heads": POOLED_HEADS, "fits": 48,
                        "what": "25% under the old step rule (154-222 steps/epoch)"},
}

# (label, arm_a, arm_b, heads). Every one is A minus B.
CROSS_ARM = (
    ("channel effect: b173 - a149", "b173", "a149", ALL_HEADS),
    ("summaries alone: c152 - a149", "c152", "a149", ALL_HEADS),
    ("log-prob vector beyond summaries: b173 - c152", "b173", "c152", ALL_HEADS),
    # What the 128-dim decoder state buys once the summaries are present. If this is null,
    # the patch-aware readout is doing no work and three channels are the whole model.
    ("decoder state beyond summaries: c152 - s3", "c152", "s3", ALL_HEADS),
    ("decoder state beyond the block: b173 - s24", "b173", "s24", ALL_HEADS),
    ("log-prob vector without state: s24 - s3", "s24", "s3", ALL_HEADS),
    ("everything vs three channels: b173 - s3", "b173", "s3", ALL_HEADS),
    ("data 50%: d50 - b173", "d50", "b173", POOLED_HEADS),
    ("data 25%: d25 - b173", "d25", "b173", POOLED_HEADS),
    ("capacity: e128 - b173", "e128", "b173", POOLED_HEADS),
    ("step budget at 50%: d50 - d50-stepcoupled", "d50", "d50-stepcoupled", POOLED_HEADS),
    ("step budget at 25%: d25 - d25-stepcoupled", "d25", "d25-stepcoupled", POOLED_HEADS),
)

# The spec's prespecified within-arm contrasts, in its order.
WITHIN_ARM = (("local_mean", "whole_chain_mean"), ("local_attention", "local_mean"))


def pool_by_contrast(rows):
    """One entry per contrast, q averaged over seeds, in canonical contrast_id order.

    Sorted rather than left in dict order so two arms align automatically and `compare` can
    run the family bootstrap. The frozen value is carried through unchanged -- it is the same
    external reference in every arm, which `verify` checks rather than assumes.
    """
    merged = defaultdict(list)
    for row in rows:
        merged[row["contrast_id"]].append(row)
    out, learned, frozen = [], [], []
    for contrast_id in sorted(merged):
        group = merged[contrast_id]
        out.append(group[0])
        learned.append(statistics.fmean(r["q_learned"] for r in group))
        frozen.append(group[0]["q_frozen"])
    return out, learned, frozen


def load_arm(run_dir, heads):
    """Per-head pooled rows and q for one campaign, plus the seeds and fits it ran."""
    predictions = load_predictions(Path(run_dir) / "predictions.csv")
    present = {r["head"] for r in predictions}
    missing = [h for h in heads if h not in present]
    if missing:
        raise ValueError("%s has no predictions for %s" % (run_dir, ", ".join(missing)))
    seeds = sorted({r["seed"] for r in predictions})
    folds = sorted({r["fold"] for r in predictions})
    arm = {"seeds": seeds, "folds": folds, "heads": {}}
    for head in heads:
        rows = [r for r in predictions if r["head"] == head]
        pooled, learned, frozen = pool_by_contrast(rows)
        arm["heads"][head] = {"rows": pooled, "q": learned, "frozen": frozen}
    return arm


def align(arm_a, arm_b, head):
    """B's q in A's contrast order, or None if the two do not cover the same contrasts."""
    a, b = arm_a["heads"][head], arm_b["heads"][head]
    index = {r["contrast_id"]: i for i, r in enumerate(b["rows"])}
    if set(index) != {r["contrast_id"] for r in a["rows"]}:
        return None
    return [b["q"][index[r["contrast_id"]]] for r in a["rows"]]


def verify(arms, records):
    """Checks that must hold before any number here is quoted.

    Each one has been wrong at some point in this project's history, so none is assumed.
    """
    checks = {}
    expected = {name: ARMS[name]["fits"] for name in arms}
    checks["fit_counts"] = {name: {"expected": expected[name],
                                   "observed": len(records[name]),
                                   "ok": len(records[name]) == expected[name]}
                            for name in arms}
    checks["eight_folds"] = {name: arms[name]["folds"] == list(range(8)) for name in arms}
    checks["three_seeds"] = {name: arms[name]["seeds"] == [7, 17, 27] for name in arms}

    # Every arm must score the same contrasts, or no cross-arm difference is paired.
    cohorts = {name: {r["contrast_id"] for r in arm["heads"][sorted(arm["heads"])[0]]["rows"]}
               for name, arm in arms.items()}
    sizes = {name: len(ids) for name, ids in cohorts.items()}
    reference = cohorts[sorted(cohorts)[0]]
    checks["identical_cohorts"] = {"sizes": sizes,
                                   "ok": all(ids == reference for ids in cohorts.values())}

    # The frozen reference is external to every fit; if it differs between arms, something
    # loaded a different reference file and the "vs frozen" contrasts are not comparable.
    frozen = {}
    for name, arm in arms.items():
        head = sorted(arm["heads"])[0]
        frozen[name] = arm["heads"][head]["frozen"]
    base_name = sorted(frozen)[0]
    checks["frozen_reference_identical"] = {
        "ok": all(v == frozen[base_name] for v in frozen.values()),
        "note": "same external full-chain likelihood in every arm",
    }

    # The two pooled heads share a module and a seed, so after the seeding fix they must
    # share a parameter count. A mismatch would mean they are not the mask-only contrast.
    params = defaultdict(set)
    for name, rows in records.items():
        for row in rows:
            params[(name, row["head"])].add(row["parameters"])
    checks["pooled_heads_same_parameter_count"] = {
        name: (len(params[(name, "whole_chain_mean")] | params[(name, "local_mean")]) == 1)
        for name in arms if "local_mean" in ARMS[name]["heads"]
    }

    # The step-matched curve arms must record one uniform budget; the step-coupled ones are
    # kept precisely because they do not.
    budgets = {}
    for name, rows in records.items():
        values = sorted({row.get("steps_per_epoch") for row in rows})
        budgets[name] = [v for v in values if v is not None] or "not recorded (pre-fix build)"
    checks["steps_per_epoch"] = budgets
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path,
                        help="directory holding one subdirectory per arm")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--arms", default="", help="comma-separated subset, for a quick pass")
    args = parser.parse_args()

    wanted = [a.strip() for a in args.arms.split(",") if a.strip()] or sorted(ARMS)
    arms, records = {}, {}
    for name in wanted:
        run_dir = args.runs / name
        if not (run_dir / "predictions.csv").is_file():
            raise SystemExit("missing campaign: %s" % run_dir)
        arms[name] = load_arm(run_dir, ARMS[name]["heads"])
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        records[name] = summary.get("runs", [])
        print("loaded %-18s %d heads" % (name, len(arms[name]["heads"])), flush=True)

    out = {"arms": {}, "within_arm": [], "cross_arm": [],
           "verification": verify(arms, records)}

    for name, arm in arms.items():
        block = {"what": ARMS[name]["what"], "seeds": arm["seeds"], "heads": {}}
        for head, data in arm["heads"].items():
            entry = {"contrasts": len(data["rows"]),
                     "learned": endpoint_block(data["rows"], data["q"])}
            if all(v is not None for v in data["frozen"]):
                entry["frozen"] = endpoint_block(data["rows"], data["frozen"])
            block["heads"][head] = entry
        out["arms"][name] = block
        print("endpoints %-18s done" % name, flush=True)

    for name, arm in arms.items():
        for head, data in arm["heads"].items():
            if all(v is not None for v in data["frozen"]):
                out["within_arm"].append(dict(
                    compare("%s vs frozen" % head, data["rows"], data["q"],
                            data["rows"], data["frozen"], args.draws, args.seed),
                    arm=name))
        for a, b in WITHIN_ARM:
            if a not in arm["heads"] or b not in arm["heads"]:
                continue
            aligned = align(arm, arm, b)
            if aligned is None:
                continue
            out["within_arm"].append(dict(
                compare("%s vs %s" % (a, b), arm["heads"][a]["rows"], arm["heads"][a]["q"],
                        arm["heads"][a]["rows"], aligned, args.draws, args.seed),
                arm=name))
        print("within-arm %-18s done" % name, flush=True)

    for label, a_name, b_name, heads in CROSS_ARM:
        if a_name not in arms or b_name not in arms:
            continue
        for head in heads:
            if head not in arms[a_name]["heads"] or head not in arms[b_name]["heads"]:
                continue
            aligned = align(arms[a_name], arms[b_name], head)
            rows = arms[a_name]["heads"][head]["rows"]
            if aligned is None:
                out["cross_arm"].append({"contrast": "%s [%s]" % (label, head),
                                         "error": "cohorts do not match; not compared"})
                continue
            out["cross_arm"].append(compare("%s [%s]" % (label, head), rows,
                                            arms[a_name]["heads"][head]["q"], rows, aligned,
                                            args.draws, args.seed))
        print("cross-arm %-46s done" % label, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote %s" % args.output, flush=True)


if __name__ == "__main__":
    main()
