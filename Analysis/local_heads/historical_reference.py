"""Export the original and corrected all-measured Vani results as history only."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_reference():
    paths = {
        "original_metrics": "Analysis/comparison/results/full_cpu_member1/metrics_summary.csv",
        "original_comparison": "Analysis/comparison/results/full_cpu_member1/metrics.json",
        "original_swap_cohort": "Analysis/scorer_training_data/v3_10k_summary.json",
        "original_mixed_cohort": "Analysis/scorer_training_data/mixed_10k_summary.json",
        "corrected_metrics": "Analysis/family_retraining/summary.json",
        "corrected_cohort": "Analysis/family_retraining/split_summary.json",
    }
    with (ROOT / paths["original_metrics"]).open(newline="", encoding="utf-8-sig") as handle:
        original = {row["model"]: row for row in csv.DictReader(handle)}
    original_metadata = read_json(ROOT / paths["original_comparison"])
    original_swap = read_json(ROOT / paths["original_swap_cohort"])
    original_mixed = read_json(ROOT / paths["original_mixed_cohort"])
    corrected = read_json(ROOT / paths["corrected_metrics"])
    cohort = read_json(ROOT / paths["corrected_cohort"])
    rows = []
    for name, source_name in (("swap", "ours_swap_10k"), ("mixed", "ours_mixed_10k")):
        rows.append(dict(stage="original_vani_10k", model=name,
            mae_mean=float(original[source_name]["mae"]), mae_sd=None,
            training_pairs=original_swap["pair_counts"]["train"],
            training_swaps=original_swap["pair_counts"]["train"] if name == "swap" else original_mixed["composition_preserving_by_split"]["train"],
            seeds="137", seed_count=1, test_pairs=int(original[source_name]["count"]),
            test_parents=original_swap["parent_counts"]["test"],
            reported_test_groups=original_metadata["homology_groups"], grouping="inherited_similarity_groups",
            cohort="Original common 1500 all-measured swaps; known cross-partition HSSP relationships.",
            validation_endpoint="swap MAE" if name == "swap" else "overall mixed MAE"))
        rows.append(dict(stage="corrected_all_measured", model=name,
            mae_mean=corrected["aggregate"][name]["mae"]["mean"],
            mae_sd=corrected["aggregate"][name]["mae"]["sd"],
            training_pairs=cohort["selected_pair_counts_per_head"]["train"],
            training_swaps=cohort["training_swap_counts"]["swap_only" if name == "swap" else "mixed"],
            seeds=";".join(map(str, corrected["seeds"])), seed_count=len(corrected["seeds"]),
            test_pairs=corrected["count"], test_parents=corrected["parents"],
            reported_test_groups=corrected["corrected_components"], grouping="corrected_union_components",
            cohort="Corrected common 1500 all-measured swaps; 140-parent eligible cohort.",
            validation_endpoint="shared swap MAE"))
    by_key = {(row["stage"], row["model"]): row for row in rows}
    changes = {name: by_key["corrected_all_measured", name]["mae_mean"] - by_key["original_vani_10k", name]["mae_mean"]
               for name in ("swap", "mixed")}
    advantages = {stage: by_key[stage, "mixed"]["mae_mean"] - by_key[stage, "swap"]["mae_mean"]
                  for stage in ("original_vani_10k", "corrected_all_measured")}
    report = dict(status="descriptive_historical_reference_only", units="kcal/mol", rows=rows,
        corrected_minus_original_mae=changes, mixed_minus_swap_mae_within_stage=advantages,
        interpretation="The original and corrected stages use different training sizes, test examples, eligible parents, group definitions, seed counts and mixed validation selection. Differences cannot be attributed solely to leakage correction and are not a controlled before/after comparison.",
        resolved_experiment="Current local-head fits use a reconciled uncertainty-resolved subset and separate frozen choices. These historical all-measured results are references, not matched controls for that experiment.",
        source_sha256={relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() for relative in paths.values()})
    return report


def main():
    report = make_reference()
    (HERE / "historical_comparison.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    with (HERE / "historical_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    print(json.dumps({key: report[key] for key in ("status", "corrected_minus_original_mae", "mixed_minus_swap_mae_within_stage", "interpretation")}, indent=2))


if __name__ == "__main__":
    main()
