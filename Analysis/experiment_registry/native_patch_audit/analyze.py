"""Bootstrap intact source proteins from saved native-patch scores; stdlib only."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = {
    "raw": ("Analysis/paired_expanded/pair_scores.csv", "2a6fb87849e98fccc164da4eb8c82ede6902dc5957ed099f97c2fca3e329a37f"),
    "pairs": ("Analysis/paired_expanded/pair_summary.csv", "1ce9b21281174ab4d1e20f9a654e3ab400447909b48a8468cc2b1c14e8915b9e"),
    "decomposition": ("Analysis/decomposition/first_order_scores.csv", "7f97295559d91046b64edaef773ef89ab3e6b61cef2fb04984dc249d0c16bb7a"),
    "legacy_record": ("Analysis/paired_expanded/run_record.json", "18d99fc1dc4c705483554e0ff68741f624b753c1b68497355c986069070f6751"),
}
METRICS = ("original_preference_fraction", "mean_delta_F_nats_per_chain", "mean_delta_U_nats_per_chain", "mean_R_nats_per_chain")
MODELS = ("soluble", "vanilla")
TIE = 1e-8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite score")
    return number


def close(a, b, label):
    if not math.isclose(finite(a), finite(b), rel_tol=1e-11, abs_tol=1e-10):
        raise ValueError(label)


def preference(value, tolerance=TIE):
    value = finite(value)
    return .5 if abs(value) <= tolerance else float(value > 0)


def load_inputs():
    result = {}
    for name, (relative, expected) in INPUTS.items():
        path = ROOT / relative
        if digest(path) != expected:
            raise ValueError("Historical input bytes changed: " + relative)
        result[name] = read_json(path) if path.suffix == ".json" else read_csv(path)
    return result


def validate(raw, pairs, decomposition):
    metadata = ("pair_id", "structure_id", "chain", "split", "group", "patch_id", "model_type", "model_name", "length", "patch_size", "changed_identity_count")
    indexed = {}
    for name, data in (("pairs", pairs), ("decomposition", decomposition)):
        table = {}
        for row in data:
            key = row["pair_id"], row["model_type"]
            if key in table:
                raise ValueError("Duplicate " + name + " row")
            if row["model_type"] not in MODELS or int(row["length"]) <= 0 or int(row["order_count"]) != 8:
                raise ValueError("Invalid model/length/order count")
            table[key] = row
        indexed[name] = table
    if set(indexed["pairs"]) != set(indexed["decomposition"]):
        raise ValueError("Decomposition pair coverage differs")
    if len(indexed["pairs"]) != 170 or len({k[0] for k in indexed["pairs"]}) != 85:
        raise ValueError("Expected 85 pairs and two checkpoints")
    for pair_id in {k[0] for k in indexed["pairs"]}:
        a, b = (indexed["pairs"].get((pair_id, model)) for model in MODELS)
        if a is None or b is None or any(a[k] != b[k] for k in metadata if k != "model_type"):
            raise ValueError("Cross-checkpoint pair identity differs")
    orders, decoding_orders = defaultdict(dict), {}
    for row in raw:
        key = row["pair_id"], row["model_type"]
        if key not in indexed["pairs"]:
            raise ValueError("Unknown raw pair")
        original = indexed["pairs"][key]
        if any(row[k] != original[k] for k in metadata):
            raise ValueError("Raw pair metadata differs")
        order = int(row["order_index"])
        if order in orders[key]:
            raise ValueError("Duplicate decoding-order row")
        shared_key = row["structure_id"], row["chain"], order
        if decoding_orders.setdefault(shared_key, row["order_sha256"]) != row["order_sha256"]:
            raise ValueError("Decoding orders differ across nested pairs/checkpoints")
        close(row["full_nll_gap"], finite(row["permuted_full_nll"])-finite(row["original_full_nll"]), "Raw score subtraction differs")
        orders[key][order] = finite(row["full_nll_gap"])
    if len(raw) != 1360 or set(orders) != set(indexed["pairs"]) or any(set(v) != set(range(1, 9)) for v in orders.values()):
        raise ValueError("Eight-order coverage differs")
    records, arithmetic, outside, tolerance_changes = [], [], [], 0
    for key, pair in sorted(indexed["pairs"].items()):
        dec = indexed["decomposition"][key]
        if any(pair[k] != dec[k] for k in metadata):
            raise ValueError("Decomposition metadata differs")
        gap = statistics.mean(orders[key].values())
        close(gap, pair["full_nll_gap_mean"], "Order-averaged gap differs")
        close(preference(gap, 1e-6), pair["native_preference"], "Historical preference differs")
        close(gap*int(pair["length"]), dec["delta_full_total"], "Full-chain units differ")
        full, uncond, residual = (finite(dec[k]) for k in ("delta_full_total", "delta_fo_total", "delta_joint_total"))
        close(uncond, finite(dec["permuted_fo_total"])-finite(dec["original_fo_total"]), "Unconditional subtraction differs")
        error = full-uncond-residual
        if error != 0 or finite(dec["outside_patch_fo_gap"]) != 0:
            raise ValueError("Decomposition/outside-patch zero invariant differs")
        arithmetic.append(abs(error)); outside.append(abs(finite(dec["outside_patch_fo_gap"])))
        tolerance_changes += preference(gap) != preference(gap, 1e-6)
        records.append(dict(pair_id=key[0], model=key[1], domain=pair["structure_id"]+":"+pair["chain"],
            group=pair["group"], split=pair["split"], patch_id=pair["patch_id"], length=int(pair["length"]),
            **dict(zip(METRICS, (preference(gap), full, uncond, residual)))))
    return records, dict(raw_order_rows=len(raw), pair_checkpoint_rows=len(pairs), decomposition_rows=len(decomposition),
        pairs=85, checkpoints=2, orders_per_pair=8, max_decomposition_absolute_error=max(arithmetic),
        max_outside_unconditional_absolute_gap=max(outside), preference_rows_changed_by_1e_minus8_vs_1e_minus6_tolerance=tolerance_changes)


def domain_metrics(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["model"], row["domain"]].append(row)
    output = []
    for (model, domain), values in sorted(grouped.items()):
        if any(len({row[k] for row in values}) != 1 for k in ("group", "split", "length")):
            raise ValueError("Domain metadata differs")
        output.append(dict(model=model, domain=domain, group=values[0]["group"], split=values[0]["split"],
            length=values[0]["length"], pairs=len(values), patches=len({r["patch_id"] for r in values}),
            original_preferred=sum(r[METRICS[0]] == 1 for r in values),
            tied=sum(r[METRICS[0]] == .5 for r in values),
            permuted_preferred=sum(r[METRICS[0]] == 0 for r in values),
            **{metric: statistics.mean(r[metric] for r in values) for metric in METRICS}))
    return output


def percentile(values, fraction):
    values = sorted(values)
    index = (len(values)-1)*fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (index-lo)*(values[hi]-values[lo])


def estimate(rows, metric, weighting):
    if weighting == "equal_domain":
        return statistics.mean(row[metric] for row in rows)
    return sum(row[metric]*row["pairs"] for row in rows)/sum(row["pairs"] for row in rows)


def bootstrap(domains, draws=10000, seed=137):
    models = sorted({row["model"] for row in domains})
    ids = sorted({row["domain"] for row in domains})
    tables = {model: {row["domain"]: row for row in domains if row["model"] == model} for model in models}
    if any(set(table) != set(ids) for table in tables.values()):
        raise ValueError("Checkpoints do not cover identical domains")
    rng = random.Random(seed)
    selections = [[rng.choice(ids) for _ in ids] for _ in range(draws)]
    output = {}
    for model, table in tables.items():
        output[model] = {}
        for weighting in ("pair_weighted", "equal_domain"):
            output[model][weighting] = {}
            for metric in METRICS:
                sampled = [estimate([table[d] for d in selection], metric, weighting) for selection in selections]
                output[model][weighting][metric] = dict(point=estimate(list(table.values()), metric, weighting),
                    interval_95=[percentile(sampled, .025), percentile(sampled, .975)])
    return output


def derive():
    inputs = load_inputs()
    records, checks = validate(inputs["raw"], inputs["pairs"], inputs["decomposition"])
    domains = domain_metrics(records)
    observed = {row["domain"]: row["group"] for row in domains}
    if len(observed) != 7 or len(set(observed.values())) != 7:
        raise ValueError("Expected seven observed one-source groups")
    protocol = read_json(HERE / "protocol.json")
    if protocol["draws"] != 10000 or protocol["seed"] != 137 or protocol["tie_tolerance"] != TIE:
        raise ValueError("Prespecified bootstrap settings differ")
    checks.update(source_domains=len(observed), observed_groups=len(set(observed.values())),
        patches=len({r["patch_id"] for r in records}), legacy_record_groups=inputs["legacy_record"]["counts"]["source_groups"])
    provenance = dict(inputs={name: dict(path=path, sha256=sha) for name, (path, sha) in INPUTS.items()},
        protocol_sha256=digest(HERE / "protocol.json"), script_sha256=digest(Path(__file__)),
        historical_group_discrepancy=dict(recorded=checks["legacy_record_groups"], observed=checks["observed_groups"],
            mapping=observed, disposition="Historical record preserved; source chains and current table mapping define this retrospective analysis."))
    report = dict(status="native_patch_domain_bootstrap_complete", protocol=protocol, validation=checks,
        models=bootstrap(domains, protocol["draws"], protocol["seed"]),
        source_data_unchanged=True, new_training=False, new_inference=False,
        limitations=["Seven convenience-sampled source chains; bootstrap intervals are conditional, retrospective and pointwise.",
            "The 84/85 original-preference count has a ceiling effect; an upper endpoint of 1 does not establish universal native preference.",
            "All overlapping patches and permutations stay with their source chain; eight fixed decoding orders are averaged, not independent resamples.",
            "Both frozen checkpoints use the same bootstrap draws; checkpoint/pretraining/structure/order uncertainty is not estimated.",
            "Original-input preference is a ProteinMPNN compatibility diagnostic, not an experimentally measured stability or aggregation endpoint.",
            "Delta_U is the model's unconditional first-order term; R is a defined residual, not an isolated causal coupling effect.",
            "Chain-total gap means depend on chain length; pair and equal-domain weights answer different descriptive questions.",
            "The historical development/diagnostic convenience panel is pooled only for this stated seven-domain descriptive analysis; this is not a new held-out evaluation.",
            "Historical six-group metadata disagree with seven observed table groups; no upstream artifact is silently repaired."])
    return report, provenance, domains


def outputs(report, provenance, domains):
    result = {name: (json.dumps(value, indent=2, allow_nan=False)+"\n").encode()
              for name, value in (("summary.json", report), ("provenance.json", provenance))}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(domains[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(domains)
    result["domain_metrics.csv"] = stream.getvalue().encode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify derived outputs; also the default")
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("Choose --write or --check")
    report, provenance, domains = derive()
    for name, content in outputs(report, provenance, domains).items():
        path = HERE / name
        if args.write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise ValueError("Derived output differs: " + name)
    print(json.dumps(dict(status="native_patch_bootstrap_verified", checks=report["validation"],
        preference={model: {weight: data[METRICS[0]] for weight, data in values.items()} for model, values in report["models"].items()}), indent=2))


if __name__ == "__main__":
    main()
