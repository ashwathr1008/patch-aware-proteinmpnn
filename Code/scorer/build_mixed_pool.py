"""Rebuild the 111,900-pair resolved mixed training pool from the audited sources.

The 112K pool is not a file anywhere; it has to be regenerated. Everything needed is in
this repository under Git LFS, and all three objects hash-verify against the sha256s
recorded in Analysis/local_heads/cohort_audit.json:

    Data/raw/megascale/Processed_K50_dG_datasets.zip          e1c52e14…  raw_archive
    Data/processed/vani_training_v2/stability_pairs.json      9452bbbd…  full_v2_manifest
    Data/processed/vani_training_v3/measurements.sqlite       3c78f5e5…  v3_measurements

The chain is: the V2 manifest names, per pair, the raw CSV rows behind each endpoint
(`measurement_id`), and the raw CSV carries deltaG and its full 95% width. The SQLite is a
cross-check only -- it covers 103,094 endpoints while the training pairs touch 183,840, so
it cannot be the join partner.

This is a faithful port of `aggregate_distinct`, `reconcile_endpoint` and `resolve_pair`
from Code/scorer/prepare_local_cohort.py on `ashwath/family-retrain-20261128`, which the
audit names as `preparation_code`. Two details are easy to get wrong and both change the
answer: the measured value is **deltaG** and the uncertainty is the single **deltaG_95CI**
column (a full width), not `high - low`; and two distinct replicates conflict when they
differ by more than the quadrature sum of their widths, which is far looser than requiring
identical values and far stricter than requiring overlapping intervals.

The audit's own counts are the acceptance test, and this refuses to write a pool unless
every one of them matches exactly:

    mixed_source_train_pairs          224,010
    reference:conflicting_replicates   86,624
    variant:conflicting_replicates      4,029
    unresolved                         22,980
    mixed_resolved_train_pool         111,900

A pool that is approximately right is worthless here, because the whole point of the spec
is that the cohort is reproducible from recorded provenance.
"""
import csv, json, math, statistics, sys
from collections import Counter

RAW, MANIFEST, MEMBERS = sys.argv[1], sys.argv[2], sys.argv[3]
VALUE_TOLERANCE, DUPLICATE_TOLERANCE = 1e-8, 1e-9


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def agrees(a, b, tolerance=VALUE_TOLERANCE):
    a, b = number(a), number(b)
    return a is not None and b is not None and abs(a - b) <= tolerance


def aggregate_distinct(values):
    distinct = []
    for value, width in values:
        if number(value) is None or number(width) is None or width <= 0:
            return {"status": "invalid_interval_or_value"}
        if not any(abs(value - a) <= DUPLICATE_TOLERANCE and
                   abs(width - b) <= DUPLICATE_TOLERANCE for a, b in distinct):
            distinct.append((value, width))
    if not distinct:
        return {"status": "missing_measurements"}
    for i, (a, wa) in enumerate(distinct):
        for b, wb in distinct[i + 1:]:
            if abs(a - b) > math.sqrt(wa * wa + wb * wb):
                return {"status": "conflicting_replicates"}
    n = len(distinct)
    return {"status": "accepted", "mean": statistics.fmean(v for v, _ in distinct),
            "full_interval_width": math.sqrt(sum(w * w for _, w in distinct)) / n}


split = {r["parent_id"]: r["split"] for r in csv.DictReader(open(MEMBERS))}
train = {p for p, s in split.items() if s == "train"}
pairs = [p for p in json.load(open(MANIFEST))["pairs"] if p["parent_id"] in train]
print("mixed_source_train_pairs: %d (audit 224010)" % len(pairs), flush=True)

need = {}
for p in pairs:
    for side, seq_key, mean_key in (("reference", "reference_sequence", "reference_dG_ML"),
                                    ("variant", "variant_sequence", "variant_dG_ML")):
        key = (p["parent_id"], p[seq_key])
        if key not in need:
            need[key] = {"row_ids": list(p["measurement_id"][side]), "source_mean": p[mean_key]}
wanted = {n for e in need.values() for n in e["row_ids"]}

csv.field_size_limit(10 ** 9)
raw = {}
with open(RAW, newline="") as handle:
    reader = csv.reader(handle)
    header = next(reader)
    at = {name: i for i, name in enumerate(header)}
    cols = ("dG_ML", "ddG_ML", "deltaG", "deltaG_95CI", "deltaG_95CI_low", "deltaG_95CI_high")
    for line, row in enumerate(reader, start=2):
        if line in wanted:
            raw[line] = {c: row[at[c]] for c in cols}
            raw[line]["WT_name"], raw[line]["aa_seq"] = row[at["WT_name"]], row[at["aa_seq"]]
print("raw rows recovered: %d of %d" % (len(raw), len(wanted)), flush=True)

reconciled = {}
for key, endpoint in need.items():
    parent, sequence = key
    values, failures, ml_values = [], set(), []
    for row_id in endpoint["row_ids"]:
        row = raw[row_id]
        if row["WT_name"] != parent or row["aa_seq"] != sequence:
            raise ValueError("row parent/sequence mismatch at %d" % row_id)
        numeric = {c: number(row[c]) for c in cols}
        if any(v is None for v in numeric.values()):
            failures.add("nonfinite_source_value_or_interval")
        else:
            low, high, width = (numeric["deltaG_95CI_low"], numeric["deltaG_95CI_high"],
                                numeric["deltaG_95CI"])
            if high <= low or width <= 0 or not agrees(width, high - low):
                failures.add("invalid_or_discordant_interval")
            if not low - VALUE_TOLERANCE <= numeric["deltaG"] <= high + VALUE_TOLERANCE:
                failures.add("central_estimate_outside_interval")
            if not agrees(numeric["deltaG"], numeric["dG_ML"]):
                failures.add("raw_deltaG_dG_ML_discordance")
            values.append((numeric["deltaG"], width))
        ml_values.append(numeric["dG_ML"])
    if any(v is None for v in ml_values):
        failures.add("nonfinite_source_mean")
    elif not agrees(statistics.fmean(ml_values), endpoint["source_mean"]):
        raise ValueError("manifest endpoint mean disagrees with raw rows")
    if failures:
        reconciled[key] = {"reasons": sorted(failures)}
        continue
    aggregated = aggregate_distinct(values)
    if aggregated["status"] != "accepted":
        reconciled[key] = {"reasons": [aggregated["status"]]}
        continue
    if not agrees(aggregated["mean"], endpoint["source_mean"]):
        reconciled[key] = {"reasons": ["deduplicated_mean_disagrees_with_target"]}
        continue
    reconciled[key] = dict(aggregated, reasons=[])
print("endpoints reconciled: %d" % len(reconciled), flush=True)

counts, resolved = Counter(), []
for p in pairs:
    ref = reconciled[(p["parent_id"], p["reference_sequence"])]
    var = reconciled[(p["parent_id"], p["variant_sequence"])]
    failures = [s + ":" + r for s, rec in (("reference", ref), ("variant", var))
                for r in rec["reasons"]]
    if failures:
        for reason in failures:
            counts[reason] += 1
        continue
    if not agrees(p["ddg"], ref["mean"] - var["mean"]):
        counts["pair_target_disagrees_with_reconciled_endpoint_means"] += 1
        continue
    uncertainty = math.sqrt(ref["full_interval_width"] ** 2 + var["full_interval_width"] ** 2) / 2
    if p["ddg"] == 0:
        counts["zero_effect"] += 1
    elif abs(p["ddg"]) <= 2 * uncertainty:
        counts["unresolved"] += 1
    else:
        resolved.append(p)

print()
print("%-52s %9s %9s" % ("", "computed", "audit"))
expect = {"reference:conflicting_replicates": 86624,
          "variant:conflicting_replicates": 4029, "unresolved": 22980}
for reason in sorted(set(counts) | set(expect)):
    want = expect.get(reason, 0)
    print("%-52s %9d %9d %s" % (reason, counts[reason], want,
                                "OK" if counts[reason] == want else "<-- MISMATCH"))
matched = all(counts[r] == w for r, w in expect.items()) and not (set(counts) - set(expect))
ok = len(resolved) == 111900 and matched and len(pairs) == 224010
print("%-52s %9d %9d %s" % ("mixed_resolved_train_pool", len(resolved), 111900,
                            "OK" if len(resolved) == 111900 else "<-- MISMATCH"))
if not ok:
    raise SystemExit("\nRefusing to write: the reconstruction does not match the audit.")
if ok:
    with open(sys.argv[4], "w", encoding="utf-8") as handle:
        json.dump({"mixed_resolved_train_pool": len(resolved), "pairs": resolved}, handle)
    print("\nwrote %s" % sys.argv[4])
