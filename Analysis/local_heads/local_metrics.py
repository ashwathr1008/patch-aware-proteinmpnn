"""Independent standard-library metrics for the matched local-head experiment.

Accuracy weights pairs within parents, parents within HSSP families, then families
equally. Uncertainty resamples corrected union components, which may contain more
than one HSSP family. Each training seed remains a separate fit.
"""
from collections import Counter, defaultdict
import math
import random
import statistics

TIE_TOLERANCE = 1e-8
MIN_SPEARMAN_PAIRS = 20


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite target or prediction")
    return value


def require_close(actual, expected, label, tolerance=1e-10):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError("Metric mismatch: " + label)
    elif not math.isclose(finite(actual), finite(expected), rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError("Metric mismatch: " + label)


def preference(value, tolerance=0.):
    value = finite(value)
    if abs(value) <= tolerance:
        return "tie"
    return "reference_A" if value > 0 else "variant_B"


def correctness(prediction, target):
    prediction, target = finite(prediction), finite(target)
    if target == 0:
        return None
    if abs(prediction) <= TIE_TOLERANCE:
        return .5
    return float((prediction > 0) == (target > 0))


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result, start = [None] * len(values), 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end - 1) / 2
        start = end
    return result


def spearman(targets, predictions):
    exclusions = []
    if len(targets) < MIN_SPEARMAN_PAIRS:
        exclusions.append("fewer_than_20_contrasts")
    if len(set(targets)) < 2:
        exclusions.append("constant_experimental_targets")
    if len(set(predictions)) < 2:
        exclusions.append("constant_predictions")
    if exclusions:
        return None, exclusions
    x, y = ranks(targets), ranks(predictions)
    mx, my = statistics.mean(x), statistics.mean(y)
    denominator = math.sqrt(sum((v - mx) ** 2 for v in x) * sum((v - my) ** 2 for v in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / denominator, []


def validate_truth(rows):
    truth, parents, families = {}, {}, {}
    for raw in rows:
        row = dict(raw, target=finite(raw["target"]))
        pid = row["pair_id"]
        if not pid or pid in truth:
            raise ValueError("Empty/duplicate truth pair ID")
        parent, family, component = row["parent_id"], row["hssp_family"], row["component"]
        if not all((parent, family, component)):
            raise ValueError("Missing parent/family/component")
        if parents.setdefault(parent, (family, component)) != (family, component):
            raise ValueError("Parent has conflicting family/component assignments")
        if families.setdefault(family, component) != component:
            raise ValueError("An HSSP family spans corrected components")
        if "reference_sequence" in row:
            a, b = row["reference_sequence"], row["variant_sequence"]
            changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            if len(a) != len(b) or len(changed) != 2 or Counter(a) != Counter(b):
                raise ValueError("Truth must contain exact two-site composition-preserving swaps")
        truth[pid] = row
    if not truth:
        raise ValueError("Empty truth table")
    return truth


def validate_predictions(rows, truth):
    predictions = {}
    for row in rows:
        pid = row["pair_id"]
        if pid not in truth or pid in predictions:
            raise ValueError("Unknown/duplicate prediction pair ID")
        if row["parent_id"] != truth[pid]["parent_id"]:
            raise ValueError("Prediction parent differs from truth")
        for field in ("hssp_family", "component"):
            if field in row and row[field] != truth[pid][field]:
                raise ValueError("Prediction grouping differs from truth")
        require_close(row["target"], truth[pid]["target"], "experimental target", tolerance=1e-9)
        predictions[pid] = finite(row["prediction"])
    if predictions.keys() != truth.keys():
        raise ValueError("Incomplete or extra prediction coverage")
    return predictions


def basic(ids, truth, predictions, regression):
    eligible = [pid for pid in ids if truth[pid]["target"] != 0]
    result = dict(count=len(ids), eligible_accuracy_pairs=len(eligible),
                  zero_target_exclusions=len(ids) - len(eligible),
                  predicted_ties=sum(abs(predictions[pid]) <= TIE_TOLERANCE for pid in eligible),
                  accuracy=statistics.mean(correctness(predictions[pid], truth[pid]["target"])
                                           for pid in eligible) if eligible else None)
    if regression:
        errors = [predictions[pid] - truth[pid]["target"] for pid in ids]
        result.update(mae=statistics.mean(abs(v) for v in errors),
                      rmse=math.sqrt(statistics.mean(v * v for v in errors)))
    return result


def score(truth, predictions, regression=False):
    if truth.keys() != predictions.keys():
        raise ValueError("Prediction coverage differs")
    by_parent, by_family = defaultdict(list), defaultdict(list)
    for pid, row in truth.items():
        by_parent[row["parent_id"]].append(pid)
    parents = []
    for parent, ids in sorted(by_parent.items()):
        reference = truth[ids[0]]
        rho, exclusions = spearman([truth[pid]["target"] for pid in ids], [predictions[pid] for pid in ids])
        row = dict(parent_id=parent, hssp_family=reference["hssp_family"], component=reference["component"],
                   **basic(ids, truth, predictions, regression), spearman=rho,
                   spearman_exclusions=";".join(exclusions))
        parents.append(row)
        by_family[row["hssp_family"]].append(row)
    families = []
    for family, rows in sorted(by_family.items()):
        eligible = [row for row in rows if row["accuracy"] is not None]
        item = dict(hssp_family=family, component=rows[0]["component"], parents=len(rows),
                    eligible_accuracy_parents=len(eligible), count=sum(row["count"] for row in rows),
                    accuracy=statistics.mean(row["accuracy"] for row in eligible) if eligible else None)
        if regression:
            item["parent_macro_mae"] = statistics.mean(row["mae"] for row in rows)
        families.append(item)
    eligible_families = [row for row in families if row["accuracy"] is not None]
    rhos = [row["spearman"] for row in parents if row["spearman"] is not None]
    overall = basic(list(truth), truth, predictions, regression)
    overall["ranking_loss"] = statistics.mean(max(0., min(2., max(.1, abs(row["target"])))
        - math.copysign(1., row["target"]) * predictions[pid]) for pid, row in truth.items())
    overall["pair_weighted_accuracy_diagnostic"] = overall.pop("accuracy")
    overall.update(parents=len(parents), hssp_families=len(families),
                   corrected_components=len({row["component"] for row in families}),
                   eligible_accuracy_families=len(eligible_families),
                   parent_then_family_accuracy=statistics.mean(row["accuracy"] for row in eligible_families) if eligible_families else None,
                   median_within_parent_spearman=statistics.median(rhos) if rhos else None,
                   spearman_eligible_parents=len(rhos),
                   spearman_exclusions=[dict(parent_id=row["parent_id"], count=row["count"],
                                               reasons=row["spearman_exclusions"].split(";"))
                                         for row in parents if row["spearman"] is None])
    if regression:
        overall.update(parent_macro_mae=statistics.mean(row["mae"] for row in parents),
                       parent_then_family_macro_mae=statistics.mean(row["parent_macro_mae"] for row in families))
    return overall, parents, families


def aggregate_seed_metrics(rows):
    fields = ("parent_then_family_accuracy", "median_within_parent_spearman", "pair_weighted_accuracy_diagnostic",
              "mae", "rmse", "parent_macro_mae", "parent_then_family_macro_mae")
    result = {}
    for field in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        if values:
            result[field] = dict(mean=statistics.mean(values), sd=statistics.stdev(values) if len(values) > 1 else None,
                                 seed_count=len(values))
    return result


def percentile(sorted_values, p):
    index = (len(sorted_values) - 1) * p
    low, high = math.floor(index), math.ceil(index)
    return sorted_values[low] + (index - low) * (sorted_values[high] - sorted_values[low])


def paired_bootstrap(truth, left, right, seeds, metric="accuracy", draws=10000, seed=137):
    """Both inputs map each prespecified seed to pair-ID predictions.

    A fixed frozen baseline is represented by the same predictions for each seed.
    HSSP-family accuracy differences are averaged across fits; whole corrected
    components are sampled while retaining every nested family and seed together.
    MAE differences use the corresponding pair-weighted errors instead.
    """
    if set(left) != set(seeds) or set(right) != set(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Exactly the prespecified seed set is required")
    if draws < 100 or metric not in ("accuracy", "mae"):
        raise ValueError("Invalid bootstrap settings")
    for values in list(left.values()) + list(right.values()):
        if values.keys() != truth.keys():
            raise ValueError("Paired bootstrap prediction coverage differs")
    components, family_differences = defaultdict(list), {}
    if metric == "accuracy":
        left_families, right_families = {}, {}
        for s in seeds:
            left_families[s] = {row["hssp_family"]: row for row in score(truth, left[s])[2] if row["accuracy"] is not None}
            right_families[s] = {row["hssp_family"]: row for row in score(truth, right[s])[2] if row["accuracy"] is not None}
        families = set(left_families[seeds[0]])
        if any(set(row) != families for row in list(left_families.values()) + list(right_families.values())):
            raise ValueError("Ranking eligible families differ")
        for family in sorted(families):
            difference = statistics.mean(left_families[s][family]["accuracy"] - right_families[s][family]["accuracy"] for s in seeds)
            family_differences[family] = difference
            components[left_families[seeds[0]][family]["component"]].append(difference)
    else:
        for pid, row in truth.items():
            difference = statistics.mean(abs(left[s][pid] - row["target"]) - abs(right[s][pid] - row["target"]) for s in seeds)
            components[row["component"]].append(difference)
    if len(components) < 2:
        raise ValueError("At least two corrected components required")
    totals = [(sum(values), len(values)) for _, values in sorted(components.items())]
    point = sum(total for total, _ in totals) / sum(count for _, count in totals)
    rng = random.Random(seed)
    sampled = []
    for _ in range(draws):
        blocks = rng.choices(totals, k=len(totals))
        sampled.append(sum(total for total, _ in blocks) / sum(count for _, count in blocks))
    sampled.sort()
    interval = [percentile(sampled, .025), percentile(sampled, .975)]
    result = dict(metric="parent_then_hssp_family_accuracy" if metric == "accuracy" else "pair_weighted_mae",
        difference=point, interval_95_percentile=interval, draws=draws, bootstrap_seed=seed,
        corrected_components=len(components), nested_units=sum(n for _, n in totals),
        nested_unit="HSSP family" if metric == "accuracy" else "pair", seeds=seeds,
        interpretation="Whole corrected components resampled; all nested families, models and seeds retained together. Conditional on these trained seeds, not full uncertainty over training randomness.")
    if metric == "accuracy":
        result.update(difference_percentage_points=100 * point, interval_95_percentage_points=[100 * v for v in interval],
            family_mean_seed_differences=family_differences,
            family_wins=sum(v > 1e-12 for v in family_differences.values()),
            family_ties=sum(abs(v) <= 1e-12 for v in family_differences.values()),
            family_losses=sum(v < -1e-12 for v in family_differences.values()))
    return result
