"""Recompute S3 ranking metrics and matched cluster intervals from saved scores."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCES = HERE.parent / "sources"
RUN = Path("Analysis/three_heads_rerun/runs/s3")
HEADS = ("whole_chain_mean", "local_mean", "local_attention")
SEEDS = (7, 17, 27)
TIE = 1e-8
PINNED = {"predictions.csv.gz": "de5542508d8d2d01391fe1cc299d3f3b01cd8e98ed9c9bc0f2663d709ce878de",
    "summary.json": "5f3392b95bdcf976f0c10a9e7b96fd8901000cf72c670c68b7d2944fbfab0d37",
    "run_record.json": "394dac03dd3c42cb52e432d007251bef913155be2f3a1f773dfeb0f8fc48b490"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite target/prediction")
    return result


def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Reported result differs: " + label)


def correctness(q, d):
    if d == 0:
        raise ValueError("Zero experimental label in resolved cohort")
    return .5 if abs(q) <= TIE else float(q*d > 0)


def load_predictions(path, enforce_counts=True):
    truth, scores = {}, {(head, seed): {} for head in HEADS for seed in SEEDS}
    domains, families, count = {}, {}, 0
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            key = raw["head"], int(raw["seed"])
            cid = raw["contrast_id"]
            if key not in scores or cid in scores[key] or not cid:
                raise ValueError("Unexpected head/seed or duplicate prediction")
            if raw["restores_wild_type"] not in ("True", "False"):
                raise ValueError("Invalid restoration flag")
            row = dict(contrast_id=cid, domain=raw["domain"], family=raw["family"], fold=int(raw["fold"]),
                d=finite(raw["d"]), frozen=finite(raw["q_frozen"]), restores_wild_type=raw["restores_wild_type"] == "True")
            if row["d"] == 0 or row["fold"] not in range(8) or not row["domain"] or not row["family"]:
                raise ValueError("Invalid label or fold metadata")
            if cid in truth and truth[cid] != row:
                raise ValueError("Prediction identity/target/frozen metadata differ across heads/seeds")
            truth.setdefault(cid, row)
            if domains.setdefault(row["domain"], (row["family"], row["fold"])) != (row["family"], row["fold"]):
                raise ValueError("Domain spans families or folds")
            if families.setdefault(row["family"], row["fold"]) != row["fold"]:
                raise ValueError("Family spans outer folds")
            scores[key][truth[cid]["contrast_id"]] = finite(raw["q_learned"])
            count += 1
    if any(set(values) != set(truth) for values in scores.values()):
        raise ValueError("Head/seed contrast coverage differs")
    if enforce_counts and (count, len(truth), len(domains), len(families), set(families.values())) != (614457, 68273, 208, 84, set(range(8))):
        raise ValueError("Expected complete S3 cohort differs")
    return truth, scores, dict(rows=count, contrasts=len(truth), domains=len(domains), families=len(families),
        folds=sorted(set(families.values())), heads=list(HEADS), seeds=list(SEEDS),
        zero_labels=0, all_metadata_identical_across_heads_and_seeds=True,
        restores_wild_type=sum(r["restores_wild_type"] for r in truth.values()))


def rank(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(values)
    i = 0
    while i < len(ordered):
        j = i+1
        while j < len(ordered) and values[ordered[j]] == values[ordered[i]]:
            j += 1
        for index in ordered[i:j]:
            result[index] = (i+j-1)/2 + 1
        i = j
    return result


def spearman(left, right):
    if len(left) < 20:
        return None, "fewer_than_20"
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None, "constant"
    a, b = rank(left), rank(right)
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    value = sum((x-ma)*(y-mb) for x, y in zip(a, b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    return value, ""


def metrics(truth, predictions):
    grouped = defaultdict(list)
    for cid, row in truth.items():
        grouped[row["domain"]].append((row, predictions[cid]))
    domains, family_groups = {}, defaultdict(list)
    for domain, values in sorted(grouped.items()):
        rho, exclusion = spearman([r["d"] for r, _ in values], [q for _, q in values])
        item = dict(domain=domain, family=values[0][0]["family"], fold=values[0][0]["fold"], count=len(values),
            accuracy=statistics.fmean(correctness(q, r["d"]) for r, q in values), spearman=rho, exclusion=exclusion)
        domains[domain] = item
        family_groups[item["family"]].append(item)
    families = {f: dict(family=f, domains=len(rows), count=sum(r["count"] for r in rows),
        accuracy=statistics.fmean(r["accuracy"] for r in rows),
        pair_weighted_accuracy=sum(r["accuracy"]*r["count"] for r in rows)/sum(r["count"] for r in rows))
        for f, rows in sorted(family_groups.items())}
    eligible = [r["spearman"] for r in domains.values() if r["spearman"] is not None]
    result = dict(family_macro_accuracy=statistics.fmean(r["accuracy"] for r in families.values()),
        flat_accuracy=sum(r["accuracy"]*r["count"] for r in domains.values())/len(truth),
        median_domain_spearman=statistics.median(eligible), eligible_domains=len(eligible),
        excluded_domains=len(domains)-len(eligible), families=len(families), contrasts=len(truth))
    return result, domains, families


def percentile(values, p, legacy=False):
    values = sorted(values)
    index = p*(len(values)-1)
    lo = math.floor(index)
    return values[lo] if legacy else values[lo]+(index-lo)*(values[math.ceil(index)]-values[lo])


def draws_for(family_group, count, seed):
    groups = defaultdict(list)
    for family, group in sorted(family_group.items()):
        groups[group].append(family)
    names = sorted(groups)
    rng = random.Random(seed)
    return [[family for name in (rng.choice(names) for _ in names) for family in groups[name]] for _ in range(count)]


def paired(left_domains, left_families, right_domains, right_families, family_group, draws=10000, seed=137):
    if set(left_domains) != set(right_domains) or set(left_families) != set(right_families) or set(family_group) != set(left_families):
        raise ValueError("Paired domain/family coverage differs")
    common = [d for d in sorted(left_domains) if left_domains[d]["spearman"] is not None and right_domains[d]["spearman"] is not None]
    by_family = defaultdict(list)
    for domain in common:
        if left_domains[domain]["family"] != right_domains[domain]["family"]:
            raise ValueError("Paired family assignment differs")
        by_family[left_domains[domain]["family"]].append(domain)
    accuracy_diffs = {f: left_families[f]["accuracy"]-right_families[f]["accuracy"] for f in family_group}
    sampled_accuracy, sampled_rho = [], []
    for selected in draws_for(family_group, draws, seed):
        sampled_accuracy.append(statistics.fmean(accuracy_diffs[f] for f in selected))
        ds = [d for f in selected for d in by_family[f]]
        if not ds:
            raise ValueError("Bootstrap draw lacks eligible Spearman domains")
        sampled_rho.append(statistics.median(left_domains[d]["spearman"] for d in ds)-statistics.median(right_domains[d]["spearman"] for d in ds))
    return dict(resampling_groups=len(set(family_group.values())), source_families=len(family_group), draws=draws, seed=seed,
        accuracy=dict(metric="domain_then_family_accuracy_difference", point=statistics.fmean(accuracy_diffs.values()),
            interval_95=[percentile(sampled_accuracy, .025), percentile(sampled_accuracy, .975)]),
        spearman=dict(metric="difference_of_median_domain_spearman", common_eligible_domains=len(common),
            excluded_domains=sorted(set(left_domains)-set(common)),
            point=statistics.median(left_domains[d]["spearman"] for d in common)-statistics.median(right_domains[d]["spearman"] for d in common),
            median_paired_domain_difference=statistics.median(left_domains[d]["spearman"]-right_domains[d]["spearman"] for d in common),
            interval_95=[percentile(sampled_rho, .025), percentile(sampled_rho, .975)]))


def legacy_interval(left, right):
    diffs = {f: left[f]["pair_weighted_accuracy"]-right[f]["pair_weighted_accuracy"] for f in left}
    samples = [statistics.fmean(diffs[f] for f in draw) for draw in draws_for({f: f for f in left}, 10000, 7)]
    return dict(point=statistics.fmean(diffs.values()), interval_95=[percentile(samples, .025, True), percentile(samples, .975, True)])


def derive(sources, component_map=None):
    run = sources / RUN
    for name, expected in PINNED.items():
        if digest(run / name) != expected:
            raise ValueError("Pinned S3 source differs: " + name)
    truth, predictions, validation = load_predictions(run / "predictions.csv.gz")
    source_summary, record = read_json(run / "summary.json"), read_json(run / "run_record.json")
    for row in truth.values():
        if row["family"] not in record["fold_assignment"][str(row["fold"])]["test"]:
            raise ValueError("Prediction fold differs from recorded outer test fold")
    ensemble = {head: {cid: statistics.fmean(predictions[head, seed][cid] for seed in SEEDS) for cid in truth} for head in HEADS}
    ensemble["frozen"] = {cid: row["frozen"] for cid, row in truth.items()}
    models, domain_tables, family_tables, domain_csv, family_csv, metric_csv = {}, {}, {}, [], [], []
    for model, values in ensemble.items():
        metric, domains, families = metrics(truth, values)
        source = source_summary["frozen"] if model == "frozen" else source_summary["heads"][model]
        for key in ("family_macro_accuracy", "flat_accuracy"):
            close(metric[key], source[key], model+":"+key)
        close(metric["median_domain_spearman"], source["per_domain_spearman"]["median"], model+":spearman")
        if metric["eligible_domains"] != source["per_domain_spearman"]["domains"] or metric["excluded_domains"] != source["per_domain_spearman"]["excluded"]:
            raise ValueError("Published Spearman eligibility differs")
        models[model] = dict(ensemble=metric)
        domain_tables[model], family_tables[model] = domains, families
        metric_csv.append(dict(model=model, aggregation="ensemble_mean_score" if model != "frozen" else "fixed_reference", seed="", **metric))
        domain_csv.extend(dict(model=model, aggregation="ensemble_mean_score" if model != "frozen" else "fixed_reference", seed="", **r) for r in domains.values())
        family_csv.extend(dict(model=model, **r) for r in families.values())
        if model != "frozen":
            per_seed = []
            for seed in SEEDS:
                value, _, _ = metrics(truth, predictions[model, seed])
                per_seed.append(dict(seed=seed, **value))
                metric_csv.append(dict(model=model, aggregation="individual_seed", seed=seed, **value))
            models[model].update(per_seed=per_seed, mean_per_seed={k: dict(mean=statistics.mean(r[k] for r in per_seed), sd=statistics.stdev(r[k] for r in per_seed)) for k in ("family_macro_accuracy", "median_domain_spearman")})
    comparisons = [(head, "frozen") for head in HEADS]+[(head, "whole_chain_mean") for head in HEADS[1:]]
    groups = {f: f for f in family_tables["frozen"]}
    contrasts = [dict(left=a, right=b, family_bootstrap=paired(domain_tables[a], family_tables[a], domain_tables[b], family_tables[b], groups)) for a, b in comparisons]
    sensitivity = None
    if component_map is not None:
        mapping_record = read_json(component_map)
        mapping = mapping_record["family_to_block"]
        if mapping_record["families"] != 84 or mapping_record["blocks"] != len(set(mapping.values())):
            raise ValueError("Known component mapping counts differ")
        for contrast in contrasts:
            a, b = contrast["left"], contrast["right"]
            contrast["known_component_sensitivity"] = paired(domain_tables[a], family_tables[a], domain_tables[b], family_tables[b], mapping)
        sensitivity = dict(sha256=digest(component_map), mapping=mapping, note="Known links only; missing evidence does not certify independence.")
    legacy = []
    for comparison in source_summary["comparisons"]:
        a, b = comparison["contrast"].split(" vs ")
        recomputed = legacy_interval(family_tables[a], family_tables[b])
        reported = comparison["family_bootstrap"]
        close(recomputed["point"], reported["observed_mean_difference"], "legacy accuracy point")
        for x, y in zip(recomputed["interval_95"], reported["ci95"]):
            close(x, y, "legacy accuracy interval")
        legacy.append(dict(contrast=comparison["contrast"], metric="equal_family_pair_accuracy_difference", recomputed=recomputed))
    report = dict(status="s3_predictions_metrics_and_intervals_verified", source_commit="3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa",
        validation=validation, protocol=read_json(HERE / "protocol.json"), models=models, contrasts=contrasts,
        legacy_accuracy_interval_parity=legacy, component_sensitivity_evidence=sensitivity,
        provenance=dict(inputs={name: dict(path=(RUN/name).as_posix(), sha256=sha) for name, sha in PINNED.items()}, script_sha256=digest(Path(__file__))),
        limitations=["Only S3 has published pair predictions; no paired S3-versus-B173/C152/S24 claim is computed.",
            "Label direction follows committed q=score(A)-score(B) aligned to d; repeated labels/frozen scores are consistent across all heads/seeds. Raw experimental endpoints are absent from this prediction file, so raw assay-label reconciliation is not independently repeated here.",
            "Intervals are pointwise and conditional on fitted models; this is retrospective analysis of already inspected out-of-fold predictions.",
            "Primary 84-family resampling does not account for known cross-family links; the separately labeled known-component sensitivity does. Uncovered domains still limit independence claims.",
            "The ensemble's metric is distinct from the average of individual seed metrics; both are explicitly reported.",
            "Difference of median Spearman coefficients is not median of their paired differences; the bootstrap follows the former endpoint."])
    return report, metric_csv, domain_csv, family_csv


def output_bytes(report, metrics_rows, domain_rows, family_rows):
    output = {"summary.json": (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()}
    contrasts = []
    for row in report["contrasts"]:
        for grouping in ("family_bootstrap", "known_component_sensitivity"):
            if grouping not in row:
                continue
            for metric in ("accuracy", "spearman"):
                value = row[grouping][metric]
                contrasts.append(dict(left=row["left"], right=row["right"], grouping=grouping, metric=value["metric"], point=value["point"], lower_95=value["interval_95"][0], upper_95=value["interval_95"][1], resampling_groups=row[grouping]["resampling_groups"]))
    for name, rows in (("metric_summary.csv", metrics_rows), ("per_domain.csv", domain_rows), ("per_family.csv", family_rows), ("contrasts.csv", contrasts)):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
        output[name] = stream.getvalue().encode()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--component-map", type=Path, default=HERE.parent / "folds/known_family_components.json")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("Choose --write or --check")
    result = derive(args.sources, args.component_map)
    for name, content in output_bytes(*result).items():
        path = HERE/name
        if args.write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError("Derived S3 metric output differs: "+name)
    report = result[0]
    print(json.dumps(dict(status=report["status"], validation=report["validation"], contrasts=report["contrasts"]), indent=2))


if __name__ == "__main__":
    main()
