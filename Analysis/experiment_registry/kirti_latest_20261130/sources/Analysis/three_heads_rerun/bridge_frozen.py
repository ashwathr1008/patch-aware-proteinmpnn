"""Score frozen ProteinMPNN on the pilot's own 885 held-out swaps.

Our 84-family cohort puts frozen ProteinMPNN at 69.73% family-macro accuracy; the pilot
reports 74.61% on its 885 test swaps. Frozen involves no learning, no heads and no seeds --
same checkpoint, nothing fitted -- so a gap between those two numbers cannot come from
anything we trained. It is either the cohort (84 families rotated through test, against 8
fixed test components) or something in our feature pipeline, most plausibly the decoding
orders, which use a different hash namespace than the pilot's.

This settles it by scoring frozen on exactly the pilot's 885 pairs. Near 74.6% means the
cohort explains the gap and the orders are incidental; near 69.7% means the pipeline does,
and that is worth chasing before any of it is written up.

The frozen score is read straight out of the feature cache rather than recomputed. Channel
`NESTING_CHANNEL` is log p(the placed residue), gathered per decoding order and only then
averaged across the eight -- which is exactly the quantity the frozen baseline is defined
as, so the mean of that channel over a chain's valid positions is that arrangement's
negative mean NLL, with no model forward pass needed.

Signs, following frozen_contrasts.py: `full_nll_mean` is a mean negative log likelihood, so
lower means the model prefers that arrangement, and

    q_frozen = nll(B) - nll(A) = mean_ch170(A) - mean_ch170(B)

is positive when the model prefers A, matching `d > 0` meaning A is the more stable
arrangement. Agreement is a positive correlation between `q_frozen` and `d`.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "Code" / "scorer"))

from train_patch_head import family_macro_accuracy, flat_accuracy, per_domain_spearman  # noqa: E402

NESTING_CHANNEL = 128 + 21 + 21     # log p(placed), averaged across decoding orders


def load(run_dir, splits):
    import numpy
    run_dir = Path(run_dir)
    states = numpy.load(run_dir / "decoder_states.npy", mmap_mode="r")
    lengths = numpy.load(run_dir / "lengths.npy")
    rows = []
    with (run_dir / "contrasts.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["split"] not in splits:
                continue
            rows.append({"contrast_id": row["contrast_id"], "domain": row["domain"],
                         "family": row["family"], "split": row["split"],
                         "row_a": int(row["row_a"]), "row_b": int(row["row_b"]),
                         "d": float(row["d"]), "length": int(row["length"]),
                         "changed_sites": int(row["changed_sites"])})
    return states, lengths, rows


def frozen_scores(states, lengths, rows):
    """Mean log p(placed) over each arrangement's valid positions, A minus B."""
    import numpy
    cache = {}

    def mean_for(index):
        if index not in cache:
            length = int(lengths[index])
            block = numpy.asarray(states[index, :length, NESTING_CHANNEL], dtype=numpy.float64)
            cache[index] = float(block.mean())
        return cache[index]

    return [mean_for(r["row_a"]) - mean_for(r["row_b"]) for r in rows]


def report(label, rows, q, reference=None):
    accuracy, families = family_macro_accuracy(rows, q)
    domains, _ = per_domain_spearman(rows, q, minimum=5)
    out = {"label": label, "contrasts": len(rows), "families": families,
           "parents": len({r["domain"] for r in rows}),
           "family_macro_accuracy": accuracy, "flat_accuracy": flat_accuracy(rows, q),
           "domains_scored": len(domains),
           "median_per_domain_spearman": (statistics.median(d["spearman"] for d in domains)
                                          if domains else None)}
    line = ("%-28s n=%-6d parents=%-4d families=%-3d  family-macro %.4f   flat %.4f"
            % (label, len(rows), out["parents"], families, accuracy, out["flat_accuracy"]))
    if reference is not None:
        line += "   vs pilot %.4f  (%+.2f pp)" % (reference, 100 * (accuracy - reference))
    print(line, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pilot-frozen", type=float, default=0.7461,
                        help="the pilot's reported frozen ranking accuracy")
    parser.add_argument("--emit-frozen", type=Path,
                        help="write contrast_id,q_frozen over every split, for --frozen")
    args = parser.parse_args()

    if args.emit_frozen:
        every = load(args.run_dir, {"train", "val", "validation", "test"})
        values = frozen_scores(every[0], every[1], every[2])
        with args.emit_frozen.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["contrast_id", "q_frozen"])
            writer.writeheader()
            for row, value in zip(every[2], values):
                writer.writerow({"contrast_id": row["contrast_id"], "q_frozen": value})
        print("wrote %s (%d contrasts)" % (args.emit_frozen, len(values)), flush=True)

    states, lengths, rows = load(args.run_dir, {"test", "val", "validation"})
    if not rows:
        # A cross-validation cohort has no fixed held-out split; folds carve it instead, so
        # there is nothing here to compare against the pilot and emitting is the whole job.
        print("no fixed held-out split in this cohort; nothing to compare", flush=True)
        return
    q = frozen_scores(states, lengths, rows)
    by_id = {r["contrast_id"]: value for r, value in zip(rows, q)}

    print("Frozen ProteinMPNN on the pilot's held-out pairs")
    print("-" * 96, flush=True)
    results = []
    test = [r for r in rows if r["split"] == "test"]
    results.append(report("test (885 swaps)", test, [by_id[r["contrast_id"]] for r in test],
                          args.pilot_frozen))
    val = [r for r in rows if r["split"] == "validation"]
    results.append(report("validation (952 swaps)", val,
                          [by_id[r["contrast_id"]] for r in val]))
    both = test + val
    results.append(report("both held-out splits", both,
                          [by_id[r["contrast_id"]] for r in both]))

    # Per-family on the test split: eight components is few enough that one family can move
    # the macro average by more than a point, so show them rather than only the mean.
    grouped = defaultdict(list)
    for row in test:
        grouped[row["family"]].append(row)
    print("\nper test family:")
    for family in sorted(grouped):
        members = grouped[family]
        accuracy, _ = family_macro_accuracy(members, [by_id[r["contrast_id"]] for r in members])
        print("  %-28s n=%-5d parents=%-3d  accuracy %.4f"
              % (family, len(members), len({r["domain"] for r in members}), accuracy))

    if args.output:
        args.output.write_text(json.dumps(
            {"pilot_frozen_reference": args.pilot_frozen, "results": results}, indent=2) + "\n",
            encoding="utf-8")
        print("\nwrote %s" % args.output)


if __name__ == "__main__":
    main()
