"""Audit pinned aggregate metric labels; no training or invented intervals."""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "sources/kirti"
COMMIT = "93da2aa8f61e6e13d365896d643e68295024d356"
PINNED = {
    "train_patch_head.py": ("Code/scorer/train_patch_head.py", "d6ef68d2762ed3e36101b09049d11bfd21f4a564b16fe3c1b6e9fd8adcc4da50"),
    "publish.py": ("Analysis/three_heads_rerun/publish.py", "1923e8314a66d02544a00d7cc458dae06f6e4e41e694d0211387e6ee68088caf"),
    "endpoints.json": ("Analysis/three_heads_rerun/endpoints.json", "68b4294d1cabc20d5843dbd98929a2d55494ebe143eb6a25cb81380d9c951554"),
    "design.md": ("Planning/Three_Heads_Clean_Rerun_Design.md", "1f49f3f0d3bdd997d190518d27dbfb6f5d2778a924ca450fa46c8c9ce34a4611"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_texts(directory=SOURCES):
    texts = {}
    for name, (_, expected) in PINNED.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Pinned source differs: " + name)
        texts[name] = data.decode("utf-8")
    return texts


def pure_legacy_metrics(text):
    """Execute only the two reviewed pure metric functions, never the trainer."""
    wanted = {"family_macro_accuracy", "bootstrap_family_difference"}
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if {n.name for n in nodes} != wanted:
        raise ValueError("Expected metric functions absent")
    scope = dict(defaultdict=defaultdict, statistics=statistics, random=random, TIE=1e-8)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned_pure_metrics", "exec"), scope)
    return scope["family_macro_accuracy"], scope["bootstrap_family_difference"]


def counterexamples(text):
    accuracy, bootstrap = pure_legacy_metrics(text)
    def strict_spearman(left, right):
        # Closed-form rank correlation for this no-ties synthetic fixture.
        rank = lambda values: {value: index+1 for index, value in enumerate(sorted(values))}
        a, b = rank(left), rank(right)
        n = len(left)
        if len(a) != n or len(b) != n:
            raise ValueError("Synthetic fixture must have no ties")
        return 1 - 6*sum((a[x]-b[y])**2 for x, y in zip(left, right))/(n*(n*n-1))
    # Both predictions have the correct sign; their within-domain rank orders oppose.
    rows = [dict(family="f", domain="d", d=float(i)) for i in range(1, 21)]
    increasing, decreasing = list(range(1, 21)), list(range(20, 0, -1))
    rank_case = dict(experimental_values=increasing, model_a=decreasing, model_b=increasing,
        model_a_accuracy=accuracy(rows, decreasing)[0], model_b_accuracy=accuracy(rows, increasing)[0],
        model_a_spearman=strict_spearman(increasing, decreasing),
        model_b_spearman=strict_spearman(increasing, increasing),
        difference_in_spearman=strict_spearman(increasing, decreasing)-strict_spearman(increasing, increasing),
        legacy_accuracy_bootstrap=bootstrap(rows, decreasing, increasing, 200, 7))
    # One family has nine examples in one domain and one example in another.
    unequal = [dict(family="f", domain="large", d=1.0) for _ in range(9)]
    unequal += [dict(family="f", domain="small", d=1.0)]
    a, b = [1.0] * 9 + [-1.0], [-1.0] * 9 + [1.0]
    weighting_case = dict(domain_sizes=[9, 1], model_a_parent_then_family_accuracy=accuracy(unequal, a)[0],
        model_b_parent_then_family_accuracy=accuracy(unequal, b)[0],
        parent_then_family_accuracy_difference=accuracy(unequal, a)[0]-accuracy(unequal, b)[0],
        legacy_accuracy_bootstrap=bootstrap(unequal, a, b, 200, 7))
    # Averaging scores and averaging per-seed decisions are different estimands.
    seed_scores = [3.0, -1.0, -1.0]
    seed_case = dict(target=1.0, seed_scores=seed_scores,
        accuracy_of_mean_score=float(statistics.mean(seed_scores) > 0),
        mean_per_seed_accuracy=statistics.mean(float(q > 0) for q in seed_scores))
    return dict(accuracy_is_not_spearman=rank_case, unequal_domain_weighting=weighting_case,
                seed_pooling_is_not_seed_metric_average=seed_case,
                purpose="Synthetic mathematical counterexamples, not experimental estimates.")


def endpoint_sides(result, source, section):
    if section == "within_arm":
        a, b = result["contrast"].split(" vs ")
        left = source["arms"][result["arm"]]["heads"][a]["learned"]
        right = source["arms"][result["arm"]]["heads"][a]["frozen"] if b == "frozen" else source["arms"][result["arm"]]["heads"][b]["learned"]
    else:
        match = re.fullmatch(r".+: ([a-z0-9-]+) - ([a-z0-9-]+) \[([a-z_]+)\]", result["contrast"])
        if match is None:
            raise ValueError("Unrecognized cross-arm comparison")
        a, b, head = match.groups()
        left = source["arms"][a]["heads"][head]["learned"]
        right = source["arms"][b]["heads"][head]["learned"]
    return left, right


def relabel(source):
    results = []
    for section in ("within_arm", "cross_arm"):
        for index, result in enumerate(source[section]):
            left, right = endpoint_sides(result, source, section)
            nested_difference = left["family_macro_accuracy"] - right["family_macro_accuracy"]
            legacy = result["family_bootstrap"]
            results.append(dict(source_pointer=f"/{section}/{index}", arm=result.get("arm"),
                contrast=result["contrast"], seed_aggregation="mean_score_across_seeds_then_score_once",
                interval_metric="equal_family_pair_accuracy_difference",
                interval_weighting="Equal families; pairs equally weighted within each family, with no equal-domain averaging.",
                original_family_bootstrap=legacy,
                displayed_parent_then_family_accuracy_difference=nested_difference,
                displayed_accuracy_point_matches_interval_statistic=math.isclose(nested_difference, legacy["observed_mean_difference"], rel_tol=0, abs_tol=1e-12),
                spearman=dict(a_median=result["a_median"], b_median=result["b_median"],
                    difference_of_reported_medians=result["a_median"]-result["b_median"],
                    paired_domain_sign_test=result["sign_test"], paired_domains=result["domains"],
                    family_cluster_interval=None),
                corrected_parent_then_family_accuracy_interval=None,
                unavailable_reason="Complete per-contrast campaign predictions were not available in the inspected Git/local artifacts; aggregate endpoints cannot reconstruct paired intervals."))
    return results


def derive(sources=SOURCES):
    texts = source_texts(sources)
    original = json.loads(texts["endpoints.json"])
    intervals = relabel(original)
    functions = {n.name: dict(first_line=n.lineno, last_line=n.end_lineno)
                 for n in ast.parse(texts["train_patch_head.py"]).body if isinstance(n, ast.FunctionDef)}
    names = ("family_macro_accuracy", "per_domain_spearman", "paired_sign_test", "bootstrap_family_difference", "compare")
    report = dict(schema_version=1, source_commit=COMMIT, audit_date="2026-11-30",
        status="metric_semantics_verified_corrected_intervals_not_recomputed",
        sources={name: dict(repository_path=path, sha256=sha,
            link=f"https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/{COMMIT}/{path}")
            for name, (path, sha) in PINNED.items()},
        code_trace={name: functions[name] for name in names},
        publisher_trace=dict(seed_pooling_lines=[85, 101], endpoint_lines=[209, 217],
                             within_arm_lines=[220, 236], cross_arm_lines=[239, 253]),
        metric_definitions=dict(
            displayed_accuracy="Mean over families of mean over domains of mean pair correctness; ties within 1e-8 receive 0.5.",
            family_bootstrap="Mean over families of mean pair correctness difference within each family; resample families, retaining their pair-derived differences.",
            reported_spearman="Median eligible within-domain Spearman; at least 20 contrasts and nonconstant labels/predictions. No Spearman bootstrap is implemented by the cited function.",
            sign_test="Exact paired domain-level sign test of Spearman differences; a different test from the family bootstrap, without family clustering in its binomial null.",
            seed_aggregation="Average the three q scores per contrast, then compute metrics once. These are ensemble metrics, not mean per-seed metrics."),
        planning_wording=dict(path="design.md", lines=[492, 495],
            excerpt="Spearman, 95% CI [−0.034, −0.013]",
            assessment="The cited current bootstrap implementation supplies accuracy intervals, not Spearman intervals. The planning number also predates these rerun endpoints; do not transfer it to current results."),
        audited_arms=list(original["arms"]), interval_rows=len(intervals),
        interval_rows_with_different_displayed_accuracy_weighting=sum(not row["displayed_accuracy_point_matches_interval_statistic"] for row in intervals),
        example=next(row for row in intervals if row["arm"] == "b173" and row["contrast"] == "whole_chain_mean vs frozen"),
        artifact_availability=read(HERE / "artifact_availability.json"),
        counterexamples=counterexamples(texts["train_patch_head.py"]),
        disposition=["Preserve the existing interval numbers with the explicit equal-family, pair-within-family accuracy label.",
            "Do not attach those intervals to median Spearman or to equal-domain accuracy point estimates.",
            "Retrieve complete predictions, labels, domain/family/fold IDs and all seeds to recompute matching paired intervals; no retraining is needed for this analysis.",
            "A future Spearman interval must specify difference of medians versus mean/median paired differences and bootstrap that exact statistic using intact audited independent groups.",
            "Raw campaigns and source-hash records are still required for independent numerical reproduction; this audit traces committed code and aggregates, not unseen run artifacts."],
        originals_modified=False, new_model_inference=False, new_training=False)
    return report, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write derived audit files; default checks them")
    args = parser.parse_args()
    report, intervals = derive()
    for name, value in (("audit_report.json", report), ("relabelled_intervals.json", intervals)):
        path = HERE / name
        if args.write:
            path.write_bytes((json.dumps(value, indent=2, allow_nan=False)+"\n").encode())
        elif read(path) != value:
            raise ValueError("Derived audit changed: " + name)
    print(json.dumps(dict(status="metric_audit_verified", source_commit=COMMIT,
        intervals_preserved=len(intervals), corrected_intervals_recomputed=0,
        weighting_mismatches=report["interval_rows_with_different_displayed_accuracy_weighting"]), indent=2))


if __name__ == "__main__":
    main()
