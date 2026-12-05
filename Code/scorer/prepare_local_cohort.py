"""Reconcile raw measurements and freeze matched resolved cohorts; never train.

This applies Kirti's declared replicate/interval rule to the exact accepted source
rows behind Vani's dG_ML labels. It keeps the corrected split and every retained
target unchanged. It does not recover censored labels from raw deltaG or claim to
reproduce the older, differently filtered 98,505-contrast cohort.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.run_baseline import sha256
from scorer.data import load_dataset

VERSION = "local_resolved_raw_reconciliation_v1"
MEMBER = "Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
ZIP_SHA256 = "e1c52e14d27b18b846cd87c719eb3f3adae6f736e700962bb7da82fd031488e9"
SQLITE_SHA256 = "3c78f5e5bd02d208e5b7c57a42638542589727ad9d199f473b0b2883894cf419"
KIRTI_REF = "fed0d573d4c7827653eeb400d369accd677b40ab"
VALUE_TOLERANCE = 1e-8
DUPLICATE_TOLERANCE = 1e-9
FIELDS = ("name", "WT_name", "aa_seq", "dG_ML", "ddG_ML", "deltaG",
          "deltaG_95CI", "deltaG_95CI_low", "deltaG_95CI_high")


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def agrees(a, b, tolerance=VALUE_TOLERANCE):
    a, b = number(a), number(b)
    return a is not None and b is not None and abs(a - b) <= tolerance


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def aggregate_distinct(values):
    """Kirti's average-if-consistent rule, operating on full 95% widths."""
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
                return {"status": "conflicting_replicates", "distinct_observations": len(distinct)}
    n = len(distinct)
    return {"status": "accepted", "mean": statistics.fmean(v for v, _ in distinct),
            "full_interval_width": math.sqrt(sum(w * w for _, w in distinct)) / n,
            "distinct_observations": n, "collapsed_duplicates": len(values) - n}


def register_endpoints(pairs):
    endpoints = {}
    for pair in pairs:
        for side in ("reference", "variant"):
            key = (pair["parent_id"], pair[side + "_sequence"])
            identifiers = pair["measurement_id"][side]
            if not identifiers or any(not isinstance(i, int) or i < 2 for i in identifiers):
                raise ValueError("Invalid source CSV row identifiers")
            rows = tuple(sorted(identifiers))
            if len(set(rows)) != len(rows):
                raise ValueError("Duplicated source CSV row identifier")
            value = number(pair[side + "_dG_ML"])
            if value is None:
                raise ValueError("Nonfinite source endpoint mean")
            if key in endpoints:
                old = endpoints[key]
                if old["row_ids"] != rows or not agrees(old["source_mean"], value):
                    raise ValueError("One endpoint has inconsistent source provenance")
            else:
                endpoints[key] = {"row_ids": rows, "source_mean": value}
    return endpoints


def read_raw_rows(path, endpoints):
    required = {}
    for key, endpoint in endpoints.items():
        for row_id in endpoint["row_ids"]:
            if row_id in required and required[row_id] != key:
                raise ValueError("One CSV row was attributed to different endpoints")
            required[row_id] = key
    result = {}
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(MEMBER)
        with archive.open(MEMBER) as stream:
            reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
            if set(FIELDS) - set(reader.fieldnames or []):
                raise ValueError("Source CSV lacks required reconciliation fields")
            for row_id, row in enumerate(reader, 2):
                if row_id in required:
                    result[row_id] = {field: row[field] for field in FIELDS}
    missing = set(required) - set(result)
    if missing:
        raise ValueError(f"Source CSV lacks {len(missing)} referenced measurement rows")
    return result, {"member": MEMBER, "uncompressed_bytes": info.file_size,
                    "crc32": f"{info.CRC:08x}", "row_numbering": "header=1; first data row=2",
                    "referenced_rows": len(result)}


def read_sqlite(path, keys):
    result = {}
    # mode=ro prevents creation or accidental mutation of a missing source database.
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for parent, sequence, dg, n, minimum, maximum, provenance in connection.execute(
                "SELECT parent,sequence,dg,n,minimum,maximum,provenance FROM measurements"):
            key = (parent, sequence)
            if key in keys:
                result[key] = {"dg": dg, "n": n, "minimum": minimum, "maximum": maximum,
                               "provenance": json.loads(provenance)}
    missing = set(keys) - set(result)
    if missing:
        raise ValueError(f"V3 SQLite lacks {len(missing)} swap endpoint records")
    return result


def reconcile_endpoint(key, endpoint, raw, sqlite_record=None):
    parent, sequence = key
    result = {"parent_id": parent, "sequence_sha256": sequence_hash(sequence),
              "source_row_ids": list(endpoint["row_ids"]), "source_mean": endpoint["source_mean"],
              "sqlite_verified": sqlite_record is not None}
    records, values, failures = [], [], set()
    for row_id in endpoint["row_ids"]:
        row = raw[row_id]
        if row["WT_name"] != parent or row["aa_seq"] != sequence:
            raise ValueError("Source row parent/sequence does not match its measurement ID")
        numeric = {field: number(row[field]) for field in FIELDS[3:]}
        if any(value is None for value in numeric.values()):
            failures.add("nonfinite_source_value_or_interval")
        else:
            low, high = numeric["deltaG_95CI_low"], numeric["deltaG_95CI_high"]
            width = numeric["deltaG_95CI"]
            if high <= low or width <= 0 or not agrees(width, high - low):
                failures.add("invalid_or_discordant_interval")
            if not low - VALUE_TOLERANCE <= numeric["deltaG"] <= high + VALUE_TOLERANCE:
                failures.add("central_estimate_outside_interval")
            if not agrees(numeric["deltaG"], numeric["dG_ML"]):
                failures.add("raw_deltaG_dG_ML_discordance")
            values.append((numeric["deltaG"], width))
        records.append({"name": row["name"], "csv_row": row_id, "dG_ML": numeric["dG_ML"],
                        "ddG_ML": numeric["ddG_ML"], "interval_low": numeric["deltaG_95CI_low"],
                        "interval_high": numeric["deltaG_95CI_high"]})
    ml_values = [r["dG_ML"] for r in records]
    if any(value is None for value in ml_values):
        failures.add("nonfinite_source_mean")
    elif not agrees(statistics.fmean(ml_values), endpoint["source_mean"]):
        raise ValueError("Manifest endpoint mean disagrees with its exact raw source rows")
    if sqlite_record is not None:
        old = {r["csv_row"]: r for r in sqlite_record["provenance"]}
        if len(old) != len(sqlite_record["provenance"]) or set(old) != set(endpoint["row_ids"]):
            raise ValueError("SQLite source row IDs disagree with the manifest")
        if sqlite_record["n"] != len(records) or not agrees(sqlite_record["dg"], endpoint["source_mean"]):
            raise ValueError("SQLite endpoint count/mean disagrees with the manifest")
        if not agrees(sqlite_record["minimum"], min(ml_values)) or not agrees(sqlite_record["maximum"], max(ml_values)):
            raise ValueError("SQLite replicate extrema disagree with raw CSV")
        for row in records:
            previous = old[row["csv_row"]]
            if previous["name"] != row["name"]:
                raise ValueError("SQLite source row name disagrees with raw CSV")
            for field in ("dG_ML", "ddG_ML", "interval_low", "interval_high"):
                a, b = row[field], number(previous[field])
                if (a is None) != (b is None) or (a is not None and not agrees(a, b)):
                    raise ValueError("SQLite source values disagree with raw CSV")
    if failures:
        result.update(status="excluded", reasons=sorted(failures))
        return result
    aggregated = aggregate_distinct(values)
    if aggregated["status"] != "accepted":
        result.update(status="excluded", reasons=[aggregated["status"]])
        return result
    if not agrees(aggregated["mean"], endpoint["source_mean"]):
        result.update(status="excluded", reasons=["deduplicated_mean_disagrees_with_target"],
                      reconciled_mean=aggregated["mean"])
        return result
    result.update(aggregated, reasons=[], raw_deltaG_matches_dG_ML=True,
                  maximum_raw_deltaG_dG_ML_difference=max(abs(raw_value - ml)
                      for (raw_value, _), ml in zip(values, ml_values)))
    return result


def local_region(parent, pair, neighbours=8):
    a, b = pair["reference_sequence"], pair["variant_sequence"]
    native = parent["reference_sequence"]
    if len(a) != len(b) or len(a) != len(native):
        raise ValueError("Swap length does not match the parent")
    sites = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(sites) != 2 or a[sites[0]] != b[sites[1]] or a[sites[1]] != b[sites[0]]:
        raise ValueError("Expected exactly two exchanged identities")
    if any(x != native[i] for i, x in enumerate(a) if i not in sites):
        raise ValueError("Swap has changes outside the two sites")
    coordinates = parent["coordinates"]
    if len(coordinates) != len(native) or any(len(atoms) != 4 or
            any(len(xyz) != 3 or any(not math.isfinite(v) for v in xyz) for xyz in atoms)
            for atoms in coordinates):
        raise ValueError("Expected four finite backbone atoms at every residue")
    ca = [atoms[1] for atoms in coordinates]
    nearest = sorted((min(sum((x - y) ** 2 for x, y in zip(ca[i], ca[j])) for j in sites), i)
                     for i in range(len(ca)) if i not in sites)
    region = sorted(sites + [i for _, i in nearest[:neighbours]])
    return {"swapped_indices": sites, "region_indices": region,
            "restores_wild_type": any(a[i] == native[i] or b[i] == native[i] for i in sites),
            "genuine_double_mutants": all(sum(x != y for x, y in zip(sequence, native)) == 2
                                           for sequence in (a, b))}


def resolve_pair(pair, endpoints, parent, require_swap):
    ref = endpoints[(pair["parent_id"], pair["reference_sequence"])]
    var = endpoints[(pair["parent_id"], pair["variant_sequence"])]
    failures = [side + ":" + reason for side, record in (("reference", ref), ("variant", var))
                for reason in record["reasons"]]
    if failures:
        return None, failures
    if not agrees(pair["ddg"], ref["mean"] - var["mean"]):
        return None, ["pair_target_disagrees_with_reconciled_endpoint_means"]
    uncertainty = math.sqrt(ref["full_interval_width"] ** 2 + var["full_interval_width"] ** 2) / 2
    if pair["ddg"] == 0:
        return None, ["zero_effect"]
    if abs(pair["ddg"]) <= 2 * uncertainty:
        return None, ["unresolved"]
    result = dict(pair, resolved=True, uncertainty=uncertainty)
    result["resolution_audit"] = {
        "rule": "abs(ddg) > sqrt(reference_full_width^2 + variant_full_width^2)",
        "reference": {k: ref[k] for k in ("mean", "full_interval_width", "source_row_ids", "distinct_observations")},
        "variant": {k: var[k] for k in ("mean", "full_interval_width", "source_row_ids", "distinct_observations")},
        "source_ddg_unchanged": True, "raw_deltaG_matches_dG_ML": True}
    if require_swap:
        result.update(local_region(parent, pair))
    return result, []


def coverage_sample(pairs, count, parent_ids, seed):
    """One uniformly sampled pair per parent, then uniform remaining rows."""
    by_parent = defaultdict(list)
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        if pair["parent_id"] in parent_ids:
            by_parent[pair["parent_id"]].append(pair)
    if set(by_parent) != set(parent_ids):
        raise ValueError("Resolved mixed pool does not cover every swap-training parent")
    if count < len(by_parent) or count > sum(len(v) for v in by_parent.values()):
        raise ValueError("Insufficient resolved mixed pairs for matched count and parent coverage")
    rng = random.Random(f"{VERSION}|mixed|{seed}")
    selected = [rng.choice(by_parent[pid]) for pid in sorted(by_parent)]
    chosen = {pair["pair_id"] for pair in selected}
    remaining = [pair for pid in sorted(by_parent) for pair in by_parent[pid] if pair["pair_id"] not in chosen]
    selected.extend(rng.sample(remaining, count - len(selected)))
    return sorted(selected, key=lambda p: p["pair_id"])


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: (json.dumps(row.get(field), sort_keys=True)
                              if isinstance(row.get(field), (dict, list, tuple)) else row.get(field))
                             for field in fields})


def repository_ref(path):
    return subprocess.check_output(["git", "-C", str(Path(path).resolve().parent), "rev-parse", "HEAD"], text=True).strip()


def run(args):
    source, mixed_source = args.source.resolve(), args.mixed_source.resolve()
    raw_zip, sqlite_path = args.raw_zip.resolve(), args.measurements.resolve()
    if sha256(raw_zip) != ZIP_SHA256 or sha256(sqlite_path) != SQLITE_SHA256:
        raise ValueError("Raw ZIP or V3 SQLite checksum differs from the pinned source")
    raw, parents, _ = load_dataset(source)
    if raw["units"] != "kcal/mol" or raw["sign_convention"] != "positive_destabilizing":
        raise ValueError("Expected source kcal/mol and positive-destabilizing targets")
    source_parents = {p["parent_id"]: p for p in raw["parents"]}
    strict = [p for p in raw["pairs"] if p["pair_kind"] == "measured_swap"]
    print(json.dumps({"stage": "source_validated", "pairs": len(raw["pairs"]), "strict_swaps": len(strict)}), flush=True)
    with mixed_source.open(encoding="utf-8-sig") as handle:
        full = json.load(handle)
    if full["units"] != raw["units"] or full["sign_convention"] != raw["sign_convention"]:
        raise ValueError("Mixed source has different target units/convention")
    full_parents = {p["parent_id"]: p for p in full["parents"]}
    for pid, p in source_parents.items():
        other = full_parents[pid]
        if any(p[field] != other[field] for field in ("reference_sequence", "pdb_sha256", "chain")):
            raise ValueError("Mixed and corrected source parent definitions disagree")
    train_parents = {pid for pid, p in source_parents.items() if p["split"] == "train"}
    mixed_pool = [p for p in full["pairs"] if p["parent_id"] in train_parents]
    endpoints = register_endpoints(strict + mixed_pool)
    swap_endpoint_keys = set(register_endpoints(strict))
    sqlite_records = read_sqlite(sqlite_path, swap_endpoint_keys)
    raw_rows, csv_record = read_raw_rows(raw_zip, endpoints)
    print(json.dumps({"stage": "raw_rows_loaded", "endpoints": len(endpoints), **csv_record}), flush=True)
    reconciled = {key: reconcile_endpoint(key, endpoint, raw_rows, sqlite_records.get(key))
                  for key, endpoint in endpoints.items()}
    print(json.dumps({"stage": "endpoints_reconciled", "accepted": sum(r["status"] == "accepted" for r in reconciled.values()),
                      "excluded_reasons": dict(Counter(reason for r in reconciled.values() for reason in r["reasons"]))}), flush=True)
    # Each retained source pair is copied unchanged before audit fields are added.
    retained, excluded, seen = [], [], set()
    for pair in raw["pairs"]:
        pid = pair["parent_id"]
        if pair["pair_kind"] != "measured_swap":
            accepted, reasons = None, ["not_strict_measured_swap"]
        else:
            key = (pid, *sorted((pair["reference_sequence"], pair["variant_sequence"])))
            if key in seen:
                accepted, reasons = None, ["duplicate_unordered_sequence_pair"]
            else:
                seen.add(key)
                accepted, reasons = resolve_pair(pair, reconciled, parents[pid], True)
        if accepted is not None:
            retained.append(accepted)
        else:
            excluded.append({"condition": "swap", "pair_id": pair["pair_id"], "parent_id": pid,
                             "split": parents[pid]["split"], "reasons": reasons})
    actual_counts = Counter(parents[p["parent_id"]]["split"] for p in retained)
    if set(actual_counts) != {"train", "validation", "test"}:
        raise ValueError("Resolution filtering emptied a corrected partition")
    active_train = {p["parent_id"] for p in retained if parents[p["parent_id"]]["split"] == "train"}
    resolved_mixed, mixed_exclusion_counts = [], Counter()
    for pair in mixed_pool:
        pid = pair["parent_id"]
        if pid not in active_train:
            mixed_exclusion_counts["no_resolved_swap_training_parent"] += 1
            continue
        accepted, reasons = resolve_pair(pair, reconciled, parents[pid], False)
        if accepted is not None:
            resolved_mixed.append(accepted)
        else:
            for reason in reasons:
                mixed_exclusion_counts[reason] += 1
    selected_mixed = coverage_sample(resolved_mixed, actual_counts["train"], active_train, args.seed)
    heldout = [p for p in retained if parents[p["parent_id"]]["split"] != "train"]
    new_parents = [dict(p, pdb_path=str((source.parent / p["pdb_path"]).resolve())) for p in raw["parents"]]
    sources = {
        "corrected_manifest": {"sha256": sha256(source), "git_commit": repository_ref(source)},
        "full_v2_manifest": {"sha256": sha256(mixed_source), "git_commit": repository_ref(mixed_source)},
        "raw_archive": {"sha256": ZIP_SHA256, "bytes": raw_zip.stat().st_size, **csv_record},
        "v3_measurements": {"sha256": SQLITE_SHA256, "bytes": sqlite_path.stat().st_size},
        "kirti_resolution_implementation": {"git_commit": KIRTI_REF, "path": "Analysis/extract_swap_contrasts.py"},
        "preparation_code": {"sha256": sha256(__file__), "path": "Code/scorer/prepare_local_cohort.py"}}
    selection = {
        "version": VERSION, "sources": sources, "seed": args.seed,
        "split_assignment": "unchanged corrected parent/component assignments; no held-out refill",
        "eligibility": "strict measured_swap; exact raw/SQLite/manifest reconciliation; nonzero resolved effect",
        "resolution": "abs(ddg)>sqrt(w_reference^2+w_variant^2); positive finite full 95% widths; collapse exact repeats; average only consistent distinct replicates",
        "tolerances": {"source_value_absolute": VALUE_TOLERANCE, "distinct_replicate_absolute": DUPLICATE_TOLERANCE},
        "interval_interpretation": "Repository operational resolution rule; not a new calibrated confidence-interval claim",
        "target": "unchanged measured reference dG_ML minus variant dG_ML, positive destabilizing, kcal/mol",
        "ranking_orientation": "A=variant, B=reference; d=stability(A)-stability(B)=-ddg; q=score(A)-score(B)",
        "historical_comparison": "Reconciled subset of accepted dG_ML rows; not the older unfiltered deltaG cohort. Historical folds/labels have already been inspected.",
        "mixed_training": "resolved original V2 train pool; same active parents; one uniformly drawn pair per parent then uniform remainder without replacement"}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifests = {
        "swap": ("stability_pairs.json", retained),
        "mixed": ("mixed_stability_pairs.json", selected_mixed + heldout)}
    manifest_records = {}
    original_lookup = {p["pair_id"]: p for p in full["pairs"]}
    for condition, (filename, pairs) in manifests.items():
        for pair in pairs:
            original = original_lookup[pair["pair_id"]]
            if any(pair[field] != value for field, value in original.items()):
                raise ValueError("A retained source pair/target was changed")
        dataset = dict(raw, parents=new_parents, pairs=pairs,
                       selection=dict(selection, condition=condition))
        dataset["homology"] = dict(raw["homology"], audit_source="cohort_audit.json")
        path = output / filename
        write_json(path, dataset)
        _, checked_parents, checked_pairs = load_dataset(path)
        if Counter(p["split"] for p in checked_pairs) != actual_counts:
            raise ValueError("Written cohort partition counts changed")
        if set(checked_parents) != set(parents):
            raise ValueError("Written cohort parent definitions changed")
        manifest_records[condition] = {"file": filename, "sha256": sha256(path), "loader_validated": True}
    exclusion_counts = Counter(reason for row in excluded for reason in row["reasons"])
    endpoint_counts = Counter(reason for row in reconciled.values() for reason in row["reasons"])
    counts_by_split = {}
    for split in ("train", "validation", "test"):
        rows = [p for p in retained if parents[p["parent_id"]]["split"] == split]
        pids = {p["parent_id"] for p in rows}
        counts_by_split[split] = {"pairs": len(rows), "parents": len(pids),
            "hssp_families": len({parents[pid]["hssp_family"] for pid in pids}),
            "corrected_components": len({parents[pid]["homology_group"] for pid in pids}),
            "positive_destabilizing": sum(p["ddg"] > 0 for p in rows)}
    summary = {"status": "prepared_reconciled_loader_validated_not_trained", "policy": selection,
        "source_corrected_pairs": len(raw["pairs"]), "strict_measured_swaps": len(strict),
        "retained_swap_pairs": len(retained), "per_split": counts_by_split,
        "swap_exclusion_reason_counts": dict(exclusion_counts), "endpoint_exclusion_reason_counts": dict(endpoint_counts),
        "mixed_source_train_pairs": len(mixed_pool), "mixed_resolved_train_pool": len(resolved_mixed),
        "mixed_selected_train_pairs": len(selected_mixed),
        "mixed_selected_training_swaps": sum(Counter(p["reference_sequence"]) == Counter(p["variant_sequence"]) for p in selected_mixed),
        "mixed_exclusion_reason_counts": dict(mixed_exclusion_counts), "manifests": manifest_records,
        "maximum_accepted_raw_deltaG_dG_ML_difference": max(r["maximum_raw_deltaG_dG_ML_difference"]
            for r in reconciled.values() if r["status"] == "accepted"),
        "same_parent_definitions": True, "same_validation_test_rows": True,
        "retained_source_pairs_targets_unchanged": True, "no_split_reassignment": True,
        "uncertainty_calibration_note": "Operational inherited rule on accepted raw source observations; source replicate errors are treated as independent when combining widths."}
    write_json(output / "cohort_audit.json", summary)
    report = args.report.resolve()
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "cohort_audit.json", summary)
    members = []
    for condition, (_, pairs) in manifests.items():
        for pair in pairs:
            parent = parents[pair["parent_id"]]
            members.append({"condition": condition, "pair_id": pair["pair_id"], "parent_id": pair["parent_id"],
                "split": parent["split"], "hssp_family": parent["hssp_family"], "component": parent["homology_group"],
                "ddg": pair["ddg"], "reference_dG_ML": pair["reference_dG_ML"], "variant_dG_ML": pair["variant_dG_ML"],
                "uncertainty": pair["uncertainty"], "measurement_id": pair["measurement_id"],
                "reference_sequence_sha256": sequence_hash(pair["reference_sequence"]),
                "variant_sequence_sha256": sequence_hash(pair["variant_sequence"]),
                "swapped_indices": pair.get("swapped_indices"), "region_indices": pair.get("region_indices"),
                "reference_full_interval_width": pair["resolution_audit"]["reference"]["full_interval_width"],
                "variant_full_interval_width": pair["resolution_audit"]["variant"]["full_interval_width"],
                "reference_distinct_observations": pair["resolution_audit"]["reference"]["distinct_observations"],
                "variant_distinct_observations": pair["resolution_audit"]["variant"]["distinct_observations"]})
    write_csv(report / "cohort_members.csv", members, list(members[0]))
    write_csv(report / "cohort_exclusions.csv", excluded, ["condition", "pair_id", "parent_id", "split", "reasons"])
    write_csv(report / "endpoint_audit.csv", reconciled.values(), ["parent_id", "sequence_sha256", "source_row_ids", "status",
        "reasons", "sqlite_verified", "source_mean", "mean", "full_interval_width", "distinct_observations", "collapsed_duplicates",
        "maximum_raw_deltaG_dG_ML_difference"])
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sibling = Path("../Project-family-retrain-20261128")
    parser.add_argument("--source", type=Path, default=sibling / "Data/processed/family_retrain_20261128/swap_only/stability_pairs.json")
    parser.add_argument("--mixed-source", type=Path, default=sibling / "Data/processed/vani_training_v2/stability_pairs.json")
    parser.add_argument("--raw-zip", type=Path, default=Path("Data/raw/megascale/Processed_K50_dG_datasets.zip"))
    parser.add_argument("--measurements", type=Path, default=Path("Data/processed/vani_training_v3/measurements.sqlite"))
    parser.add_argument("--output", type=Path, default=Path("Data/processed/local_heads_20261128"))
    parser.add_argument("--report", type=Path, default=Path("Analysis/local_heads"))
    parser.add_argument("--seed", type=int, default=137)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
