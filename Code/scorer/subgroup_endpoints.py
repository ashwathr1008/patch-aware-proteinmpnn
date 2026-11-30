"""Split a finished campaign's endpoints by swap type, from its saved predictions.

ProteinMPNN is trained to reproduce native sequences, so a swap that restores a
wild-type residue is an easy win for reasons unrelated to patch locality. The three-
heads campaigns reported only the aggregate; this recovers the split from
`predictions.csv`, which already carries `restores_wild_type` on every row. No GPU,
no refitting.

Two scoring conventions are reported for every block, because the project's two
bundles do not share one:

    pooled    average q across seeds per contrast, then score once -- what
              `train_three_heads.summarize` does, so what the published numbers are
    per_seed  score each seed separately, then average the scores -- Ashwath's
              stated convention in Analysis/local_heads

They are not interchangeable: pooling first can flip a contrast whose seeds disagree
in sign, and the difference is a property of seed disagreement rather than of the
model. Reporting both is what makes the two bundles comparable.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from train_patch_head import compare, endpoint_block


SUBGROUPS = ("all", "restores_wild_type", "genuine_double")


def load_predictions(path):
    """Read a campaign's predictions, restoring the types the CSV flattened."""
    out = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            frozen = row.get("q_frozen")
            out.append({
                "contrast_id": row["contrast_id"], "domain": row["domain"],
                "family": row["family"], "head": row["head"],
                "fold": int(row["fold"]), "seed": int(row["seed"]),
                "d": float(row["d"]), "q_learned": float(row["q_learned"]),
                "q_frozen": None if frozen in (None, "", "None") else float(frozen),
                "restores_wild_type": str(row["restores_wild_type"]).lower() == "true",
            })
    return out


def wild_flag(value):
    """Strict truth for `restores_wild_type`.

    A raw `csv.DictReader` row carries the string "False", which is truthy. Testing
    this field for truthiness would put every genuine double mutant in the
    WT-restoring subgroup and empty the other one -- silently, with plausible
    numbers. So coerce explicitly and refuse anything unrecognised.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError("restores_wild_type must be a bool or 'True'/'False', got %r" % value)


def select(predictions, head, subgroup):
    if subgroup == "all":
        keep = lambda r: True
    elif subgroup == "restores_wild_type":
        keep = lambda r: wild_flag(r["restores_wild_type"])
    elif subgroup == "genuine_double":
        keep = lambda r: not wild_flag(r["restores_wild_type"])
    else:
        raise ValueError("Unknown subgroup: " + subgroup)
    return [r for r in predictions if r["head"] == head and keep(r)]


def pool_seeds(rows):
    """One row per contrast with q averaged over seeds; the published convention."""
    merged = defaultdict(list)
    for row in rows:
        merged[row["contrast_id"]].append(row)
    out, learned, frozen = [], [], []
    for group in merged.values():
        out.append(group[0])
        learned.append(statistics.fmean(r["q_learned"] for r in group))
        frozen.append(group[0]["q_frozen"])
    return out, learned, frozen


def empty_block():
    return {"family_macro_accuracy": None, "families": 0, "flat_accuracy": None,
            "per_domain_spearman": {"domains": 0, "median": None, "p25": None,
                                    "p75": None, "excluded": 0}}


def per_seed_block(rows):
    """Score each seed separately, then average -- Ashwath's convention."""
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    accuracy, spearman = {}, {}
    for seed in sorted(by_seed):
        group = by_seed[seed]
        q = [r["q_learned"] for r in group]
        block = endpoint_block(group, q)
        accuracy[seed] = block["family_macro_accuracy"]
        spearman[seed] = block["per_domain_spearman"]["median"]
    usable = [v for v in spearman.values() if v is not None]
    return {
        "seeds": sorted(by_seed),
        "family_macro_accuracy_by_seed": accuracy,
        "family_macro_accuracy_mean": statistics.fmean(accuracy.values()) if accuracy else None,
        "family_macro_accuracy_sd": (statistics.stdev(accuracy.values())
                                     if len(accuracy) > 1 else 0.0),
        "median_spearman_by_seed": spearman,
        "median_spearman_mean": statistics.fmean(usable) if usable else None,
        "median_spearman_sd": statistics.stdev(usable) if len(usable) > 1 else 0.0,
    }


def subgroup_metrics(predictions, heads, draws, seed):
    """Endpoints and comparisons for every head, split by swap type."""
    present = {r["head"] for r in predictions}
    for head in heads:
        if head not in present:
            raise ValueError("No predictions for head: " + head)

    out = {"heads": {}, "comparisons": [], "subgroups": list(SUBGROUPS)}
    cache = {}
    for head in heads:
        out["heads"][head] = {}
        for subgroup in SUBGROUPS:
            rows = select(predictions, head, subgroup)
            if not rows:
                out["heads"][head][subgroup] = {
                    "contrasts": 0, "pooled": empty_block(),
                    "per_seed": {"seeds": [], "family_macro_accuracy_by_seed": {},
                                 "family_macro_accuracy_mean": None,
                                 "family_macro_accuracy_sd": None,
                                 "median_spearman_by_seed": {},
                                 "median_spearman_mean": None,
                                 "median_spearman_sd": None},
                    "frozen": empty_block()}
                cache[(head, subgroup)] = ([], [], [])
                continue
            pooled_rows, learned, frozen = pool_seeds(rows)
            cache[(head, subgroup)] = (pooled_rows, learned, frozen)
            block = {
                "contrasts": len(pooled_rows),
                "domains": len({r["domain"] for r in pooled_rows}),
                "families": len({r["family"] for r in pooled_rows}),
                "pooled": endpoint_block(pooled_rows, learned),
                "per_seed": per_seed_block(rows),
            }
            if all(v is not None for v in frozen):
                block["frozen"] = endpoint_block(pooled_rows, frozen)
            out["heads"][head][subgroup] = block

    for head in heads:
        for subgroup in SUBGROUPS:
            rows, learned, frozen = cache[(head, subgroup)]
            if rows and all(v is not None for v in frozen):
                out["comparisons"].append(
                    compare("%s vs frozen [%s]" % (head, subgroup),
                            rows, learned, rows, frozen, draws, seed))

    for a, b in (("local_mean", "whole_chain_mean"), ("local_attention", "local_mean")):
        if a not in heads or b not in heads:
            continue
        for subgroup in SUBGROUPS:
            rows_a, qa, _ = cache[(a, subgroup)]
            rows_b, qb, _ = cache[(b, subgroup)]
            if not rows_a or not rows_b:
                continue
            order = {r["contrast_id"]: i for i, r in enumerate(rows_b)}
            if set(order) != {r["contrast_id"] for r in rows_a}:
                continue
            aligned = [qb[order[r["contrast_id"]]] for r in rows_a]
            out["comparisons"].append(
                compare("%s vs %s [%s]" % (a, b, subgroup),
                        rows_a, qa, rows_a, aligned, draws, seed))
    return out


def wild_type_gap(metrics, head):
    """How much easier the WT-restoring subgroup is, for one head and for frozen."""
    block = metrics["heads"][head]
    out = {}
    for who in ("pooled", "frozen"):
        wild = block["restores_wild_type"].get(who, {})
        genuine = block["genuine_double"].get(who, {})
        if wild.get("flat_accuracy") is None or genuine.get("flat_accuracy") is None:
            out[who] = None
        else:
            out[who] = wild["flat_accuracy"] - genuine["flat_accuracy"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--heads",
                        default="whole_chain_mean,local_mean,local_attention")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    heads = [h for h in args.heads.split(",") if h.strip()]
    for run_dir in args.run_dirs:
        predictions = load_predictions(run_dir / "predictions.csv")
        metrics = subgroup_metrics(predictions, heads, args.draws, args.seed)
        metrics["run_dir"] = str(run_dir)
        metrics["wild_type_gap"] = {h: wild_type_gap(metrics, h) for h in heads}
        path = run_dir / "subgroups.json"
        if path.exists():
            raise FileExistsError("Refusing to overwrite %s" % path)
        path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        digest = {h: {s: metrics["heads"][h][s]["contrasts"] for s in SUBGROUPS}
                  for h in heads}
        print(json.dumps({"run_dir": str(run_dir), "contrasts": digest,
                          "wild_type_gap": metrics["wild_type_gap"]}, indent=2),
              flush=True)


if __name__ == "__main__":
    main()
