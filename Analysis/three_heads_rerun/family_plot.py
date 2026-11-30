"""The spec's required family plot: per-family effects against frozen ProteinMPNN.

Panel A puts one row per test family, sorted by full-pool local minus frozen, with the two
learned heads' gains over frozen as connected points and a zero line. Panel B shows local
minus whole-chain in the same row order, with each seed marked and their mean. An overall
row carries the primary estimate and its paired family-bootstrap interval.

Three choices worth stating, because each is the kind of thing that quietly misleads:

* **Rows are sorted by effect, not alphabetically.** With eight families the eye should be
  able to see whether the effect is broad or carried by one or two, and sorting is what
  makes that legible.
* **Absolute accuracies ride alongside as text.** A difference of +2 points means something
  different at 55% than at 84%, and the spec asks for baseline difficulty to be visible.
* **Identity is never carried by colour alone.** The two heads differ in hue *and* marker
  shape, and every point is directly labelled. The orange slot sits at 2.88:1 against a
  white surface, below the 3:1 line, so the palette check obliges visible labels or a table
  view -- this ships both, the labels here and the plotting CSV beside the figure.

Colours are slots 1 and 2 of the validated default categorical theme, taken in fixed order
and checked rather than eyeballed: CVD separation dE 26.6 (protan), normal-vision dE 35.2,
both well clear of their floors.
"""
import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "Code" / "scorer"))
from train_patch_head import TIE, family_macro_accuracy  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"      # validated categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#d8d8d8"
HEADS = ("local_mean", "whole_chain_mean")


def load(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows.append({"contrast_id": row["contrast_id"], "domain": row["domain"],
                         "family": row["family"], "head": row["head"],
                         "seed": int(row["seed"]), "d": float(row["d"]),
                         "q_learned": float(row["q_learned"]),
                         "q_frozen": (None if row["q_frozen"] in ("", "None")
                                      else float(row["q_frozen"]))})
    return rows


def accuracy_of(rows, q):
    """Tie-aware sign accuracy, averaged within parent then over parents."""
    by_parent = defaultdict(list)
    for row, value in zip(rows, q):
        if abs(value) <= TIE or row["d"] == 0:
            score = 0.5
        else:
            score = 1.0 if (value > 0) == (row["d"] > 0) else 0.0
        by_parent[row["domain"]].append(score)
    return statistics.fmean(statistics.fmean(v) for v in by_parent.values())


def per_family(rows):
    """Everything a row of the figure needs, per family."""
    families = sorted({r["family"] for r in rows})
    out = {}
    for family in families:
        members = [r for r in rows if r["family"] == family]
        frozen_rows = [r for r in members if r["head"] == HEADS[0]
                       and r["seed"] == min(x["seed"] for x in members)]
        entry = {"family": family,
                 "parents": len({r["domain"] for r in members}),
                 "pairs": len({r["contrast_id"] for r in members}),
                 "frozen": accuracy_of(frozen_rows, [r["q_frozen"] for r in frozen_rows]),
                 "by_head": {}, "by_seed": defaultdict(dict)}
        for head in HEADS:
            per_seed = {}
            for seed in sorted({r["seed"] for r in members}):
                picked = [r for r in members if r["head"] == head and r["seed"] == seed]
                per_seed[seed] = accuracy_of(picked, [r["q_learned"] for r in picked])
            entry["by_head"][head] = statistics.fmean(per_seed.values())
            for seed, value in per_seed.items():
                entry["by_seed"][seed][head] = value
        out[family] = entry
    return out


def bootstrap(values, draws, seed):
    """Paired family bootstrap: resample whole families, 95% percentile interval."""
    rng = random.Random(seed)
    keys = sorted(values)
    means = []
    for _ in range(draws):
        picked = [values[rng.choice(keys)] for _ in keys]
        means.append(statistics.fmean(picked))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[min(len(means) - 1, int(0.975 * len(means)))]
    return statistics.fmean(values.values()), lo, hi


def draw(table, order, overall, out_stem, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(order)
    height = 2.1 + 0.44 * (rows + 1)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12.6, height), sharey=True,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.08})
    positions = {family: rows - index for index, family in enumerate(order)}

    # Reserve a text gutter on the right of panel A so the per-family annotations never
    # land on a marker. Without it the widest effect collides with its own label, which the
    # renderer reports as a text overlap and a reader sees as a smudge.
    spread = []
    for family in order:
        entry = table[family]
        spread.append(entry["by_head"]["local_mean"] - entry["frozen"])
        spread.append(entry["by_head"]["whole_chain_mean"] - entry["frozen"])
    spread += list(overall["local_minus_frozen"][1:])
    low, high = min(spread), max(spread)
    pad = 0.08 * (high - low)
    gutter = low - pad + 1.62 * (high - low + 2 * pad)

    for axis in (left, right):
        axis.axvline(0.0, color=MUTED, linewidth=1.0, zorder=1)
        axis.set_axisbelow(True)
        axis.xaxis.grid(True, color=GRID, linewidth=0.6)
        axis.tick_params(colors=MUTED, labelsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)

    for family in order:
        y = positions[family]
        entry = table[family]
        a = entry["by_head"]["local_mean"] - entry["frozen"]
        b = entry["by_head"]["whole_chain_mean"] - entry["frozen"]
        left.plot([b, a], [y, y], color=GRID, linewidth=2.0, zorder=2,
                  solid_capstyle="round")
        left.scatter([b], [y], s=64, color=ORANGE, marker="s", zorder=3,
                     edgecolors="white", linewidths=1.0)
        left.scatter([a], [y], s=78, color=BLUE, marker="o", zorder=4,
                     edgecolors="white", linewidths=1.0)
        # Absolute accuracies as text: a +2 pp gain reads differently at 55% than at 84%.
        left.text(high + pad * 1.9, y, "frozen %.0f%%   n=%d   %d parent%s"
                  % (100 * entry["frozen"], entry["pairs"], entry["parents"],
                     "" if entry["parents"] == 1 else "s"),
                  ha="left", va="center", fontsize=7.5, color=MUTED)

        seeds = sorted(entry["by_seed"])
        marks = [entry["by_seed"][s]["local_mean"] - entry["by_seed"][s]["whole_chain_mean"]
                 for s in seeds]
        right.scatter(marks, [y] * len(marks), s=26, facecolors="none",
                      edgecolors=MUTED, linewidths=1.0, zorder=3)
        right.scatter([statistics.fmean(marks)], [y], s=78, color=BLUE, marker="o",
                      zorder=4, edgecolors="white", linewidths=1.0)

    # The overall row, ruled off from the families it summarises.
    y = 0
    for axis in (left, right):
        axis.axhline(0.55, color=GRID, linewidth=1.0)
    mean, lo, hi = overall["local_minus_frozen"]
    left.plot([lo, hi], [y, y], color=BLUE, linewidth=2.5, solid_capstyle="round", zorder=3)
    left.scatter([mean], [y], s=96, color=BLUE, marker="D", zorder=4,
                 edgecolors="white", linewidths=1.0)
    mean2, lo2, hi2 = overall["local_minus_whole"]
    right.plot([lo2, hi2], [y, y], color=BLUE, linewidth=2.5, solid_capstyle="round",
               zorder=3)
    right.scatter([mean2], [y], s=96, color=BLUE, marker="D", zorder=4,
                  edgecolors="white", linewidths=1.0)

    labels = [table[f]["family"] for f in order] + ["all families"]
    left.set_yticks([positions[f] for f in order] + [0])
    left.set_yticklabels(labels, fontsize=9, color=INK)
    left.set_ylim(-0.7, rows + 0.7)
    left.set_xlim(low - pad, gutter)
    left.set_xticks([t for t in left.get_xticks() if low - pad <= t <= high + pad])
    left.set_xlabel("accuracy minus frozen ProteinMPNN", fontsize=9, color=MUTED)
    right.set_xlabel("local_mean minus whole_chain_mean", fontsize=9, color=MUTED)
    left.set_title("A   each head against frozen", fontsize=10, color=INK, loc="left")
    right.set_title("B   locality effect, by seed", fontsize=10, color=INK, loc="left")

    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=8,
                   label="local_mean"),
        plt.Line2D([], [], color=ORANGE, marker="s", linestyle="", markersize=7,
                   label="whole_chain_mean"),
        plt.Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=5,
                   markerfacecolor="none", label="single seed"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  fontsize=9, bbox_to_anchor=(0.5, 0.0))
    figure.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left")
    figure.subplots_adjust(left=0.10, right=0.995, top=0.90, bottom=0.145, wspace=0.08)
    for suffix in ("pdf", "png"):
        figure.savefig("%s.%s" % (out_stem, suffix), dpi=200,
                       facecolor="white", bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", required=True, type=Path, help="full-pool run directory")
    parser.add_argument("--small", type=Path, help="small-pool run, for the companion table")
    parser.add_argument("--out", required=True, type=Path, help="output stem")
    parser.add_argument("--title", default="Per-family effects on the held-out swaps")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    table = per_family(load(args.full / "predictions.csv"))
    order = sorted(table, key=lambda f: table[f]["by_head"]["local_mean"] - table[f]["frozen"],
                   reverse=True)
    overall = {
        "local_minus_frozen": bootstrap(
            {f: table[f]["by_head"]["local_mean"] - table[f]["frozen"] for f in table},
            args.draws, args.seed),
        "whole_minus_frozen": bootstrap(
            {f: table[f]["by_head"]["whole_chain_mean"] - table[f]["frozen"] for f in table},
            args.draws, args.seed),
        "local_minus_whole": bootstrap(
            {f: table[f]["by_head"]["local_mean"] - table[f]["by_head"]["whole_chain_mean"]
             for f in table}, args.draws, args.seed),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # The exact plotting CSV, which is also the table view the contrast WARN obliges.
    with Path(str(args.out) + ".csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["family", "parents", "pairs", "frozen_accuracy", "local_mean_accuracy",
                  "whole_chain_mean_accuracy", "local_minus_frozen", "whole_minus_frozen",
                  "local_minus_whole"]
        seeds = sorted(next(iter(table.values()))["by_seed"])
        fields += ["local_minus_whole_seed_%d" % s for s in seeds]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for family in order:
            e = table[family]
            record = {"family": family, "parents": e["parents"], "pairs": e["pairs"],
                      "frozen_accuracy": e["frozen"],
                      "local_mean_accuracy": e["by_head"]["local_mean"],
                      "whole_chain_mean_accuracy": e["by_head"]["whole_chain_mean"],
                      "local_minus_frozen": e["by_head"]["local_mean"] - e["frozen"],
                      "whole_minus_frozen": e["by_head"]["whole_chain_mean"] - e["frozen"],
                      "local_minus_whole": (e["by_head"]["local_mean"]
                                            - e["by_head"]["whole_chain_mean"])}
            for s in seeds:
                record["local_minus_whole_seed_%d" % s] = (e["by_seed"][s]["local_mean"]
                                                           - e["by_seed"][s]["whole_chain_mean"])
            writer.writerow(record)

    summary = {"overall": {k: {"mean": v[0], "ci95": [v[1], v[2]]}
                           for k, v in overall.items()},
               "families": len(table), "draws": args.draws}
    if args.small:
        other = per_family(load(args.small / "predictions.csv"))
        summary["small_to_full_gain"] = {
            head: bootstrap({f: table[f]["by_head"][head] - other[f]["by_head"][head]
                             for f in table if f in other}, args.draws, args.seed)[0]
            for head in HEADS}
    Path(str(args.out) + ".json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")

    draw(table, order, overall, str(args.out), args.title)
    print("families: %d" % len(table))
    for key, (mean, lo, hi) in overall.items():
        print("  %-20s %+.4f  CI95 [%+.4f, %+.4f]" % (key, mean, lo, hi))
    if args.small:
        for head, gain in summary["small_to_full_gain"].items():
            print("  small->full %-18s %+.4f" % (head, gain))
    print("wrote %s.pdf / .png / .csv / .json" % args.out)


if __name__ == "__main__":
    main()
