#!/usr/bin/env python
"""Reproduce the report's descriptive AF2 geometry/stability count.

Uses saved per-pair structural measurements, not new inference. Run from any
working directory. With no flags, print the summary; --write saves it beside
the existing AF2 results, and --check verifies the saved summary.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
ANALYSIS = Path("Analysis/af2_swap_run/results/analysis_corrected.json")
PAIRS = Path("Analysis/local_heads/heldout_pairs.csv")
OUTPUT = Path("Analysis/af2_swap_run/results/report_geometry_summary.json")
EFFECT_THRESHOLD = 1.0


def summarize(pairs):
    """Count pairs at/below pooled geometry median and at/above effect cutoff."""
    if not pairs:
        raise ValueError("Cannot summarize an empty cohort")
    for pair in pairs:
        change = pair["median_between_variant_change"]
        target = pair["measured_A_minus_B"]
        if not math.isfinite(change) or change < 0 or not math.isfinite(target):
            raise ValueError("Nonfinite target or invalid structural change")

    median = statistics.median(p["median_between_variant_change"] for p in pairs)
    lower = [p for p in pairs if p["median_between_variant_change"] <= median]
    substantial = [p for p in lower if abs(p["measured_A_minus_B"]) >= EFFECT_THRESHOLD]
    by_family = Counter(p["family"] for p in substantial)

    def counts(rows):
        return {
            "pairs": len(rows),
            "parents": len({p["parent"] for p in rows}),
            "families": len({p["family"] for p in rows}),
        }

    return {
        "cohort": counts(pairs),
        "pooled_median_change_angstrom": median,
        "pairs_exactly_at_median": sum(
            p["median_between_variant_change"] == median for p in pairs
        ),
        "lower_change_group": counts(lower),
        "substantial_effects_in_lower_group": {
            **counts(substantial),
            "fraction_of_lower_group": len(substantial) / len(lower),
            "percentage_of_lower_group": 100 * len(substantial) / len(lower),
            "pair_counts_by_family": dict(sorted(by_family.items())),
        },
    }


def build_summary():
    analysis_path = REPO / ANALYSIS
    pairs_path = REPO / PAIRS
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    measured = {}
    with pairs_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            pair_id = row["pair_id"]
            if pair_id in measured:
                raise ValueError("Duplicate measured test pair: " + pair_id)
            measured[pair_id] = row

    pairs = analysis["pairs"]
    ids = [p["pair_id"] for p in pairs]
    if len(ids) != len(set(ids)) or set(ids) != set(measured):
        raise ValueError("AF2 pairs must match the complete held-out test cohort once each")
    if analysis["n_analyzed"] != len(pairs) or analysis["n_excluded"] != 0:
        raise ValueError("AF2 coverage totals disagree with the complete test cohort")
    for pair in pairs:
        row = measured[pair["pair_id"]]
        if (
            pair["parent"] != row["parent_id"]
            or pair["family"] != row["hssp_family"]
            or pair["measured_A_minus_B"] != float(row["target"])
        ):
            raise ValueError("AF2 metadata or measured target mismatch: " + pair["pair_id"])

    def source(relative):
        return {
            "path": relative.as_posix(),
            "sha256": hashlib.sha256((REPO / relative).read_bytes()).hexdigest(),
        }

    return {
        "schema_version": 1,
        "scope": "Retrospective, pair-weighted descriptive summary of screened test swaps",
        "methodology": {
            "geometry": (
                "For each matched AF2 seed, RMS A-B changes in C-alpha distances from "
                "each swapped site to other patch residues, counting unordered pairs "
                "once; the per-pair value is the median across three seeds."
            ),
            "lower_group_rule": "Per-pair change <= pooled median; exact ties go to the lower group",
            "effect_rule": "Absolute measured G(A)-G(B) >= threshold",
            "absolute_effect_threshold_kcal_per_mol": EFFECT_THRESHOLD,
            "weighting": "Each swap pair has equal weight; no parent or family balancing",
            "interpretation": (
                "Describes measured stability differences accompanying small predicted "
                "local backbone changes. Does not establish unchanged experimental "
                "structures or isolate a physical mechanism."
            ),
            "verification_limit": (
                "Checks saved per-pair measurements and their test-cohort mapping; "
                "does not regenerate measurements from the uncommitted AF2 coordinates."
            ),
        },
        "sources": [source(ANALYSIS), source(PAIRS)],
        "generator": source(Path(__file__).resolve().relative_to(REPO)),
        "results": summarize(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Save the deterministic JSON summary")
    mode.add_argument("--check", action="store_true", help="Compare recomputed summary with saved JSON")
    args = parser.parse_args()
    summary = build_summary()
    output = REPO / OUTPUT
    if args.check:
        if not output.is_file():
            raise SystemExit("Missing saved summary: " + str(output))
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved != summary:
            raise SystemExit("Summary or provenance mismatch: " + str(output))
        print("PASS: descriptive geometry counts and source checksums match " + OUTPUT.as_posix())
    else:
        rendered = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.write:
            output.write_text(rendered, encoding="utf-8", newline="\n")
            print("Wrote " + OUTPUT.as_posix())
        else:
            print(rendered, end="")


if __name__ == "__main__":
    main()
