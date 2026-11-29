"""Archive full preparation audits and export compact views without changing inputs.

Scientific preparation code, datasets, and cohort_audit.json are never modified.
The full CSV byte streams remain under the ignored run directory, with hashes.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT / "Results/local-heads-20261128/preparation"
COMPACT = ("condition", "pair_id", "parent_id", "split", "hssp_family", "component",
           "ddg", "uncertainty", "measurement_id", "swapped_indices", "region_indices")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def record(path):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest(path)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_csv(path, rows, fields):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)
    temporary.replace(path)


def preserve(name, required_field):
    source, target = HERE / name, ARCHIVE / name
    if not source.resolve().is_relative_to(ROOT) or not target.resolve().is_relative_to(ROOT):
        raise ValueError("Audit paths escaped the repository")
    if target.exists():
        if source.exists():
            with source.open(newline="", encoding="utf-8") as handle:
                is_full = required_field in next(csv.reader(handle))
            if is_full and digest(source) != digest(target):
                raise ValueError("Existing full archive differs from the current full audit")
        return target
    if not source.exists():
        raise ValueError("Missing full preparation audit: " + name)
    with source.open(newline="", encoding="utf-8") as handle:
        if required_field not in next(csv.reader(handle)):
            raise ValueError("Compact view cannot replace the missing full archive")
    shutil.copyfile(source, target)
    if digest(target) != digest(source):
        raise ValueError("Archive copy failed byte verification")
    return target


def main():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    scientific = json.loads((HERE / "cohort_audit.json").read_text())
    members = preserve("cohort_members.csv", "reference_dG_ML")
    endpoints = preserve("endpoint_audit.csv", "source_row_ids")
    with members.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    compact_path = HERE / "cohort_members.csv"
    write_csv(compact_path, rows, COMPACT)
    # Shared held-out rows need only one copy; both conditions use identical rows.
    heldout = [row for row in rows if row["condition"] == "swap" and row["split"] != "train"]
    if len({row["pair_id"] for row in heldout}) != len(heldout):
        raise ValueError("Duplicate held-out pair identifier")
    expected = sum(scientific["per_split"][split]["pairs"] for split in ("validation", "test"))
    if len(heldout) != expected:
        raise ValueError("Held-out provenance count disagrees with the scientific manifest")
    holdout_path = HERE / "cohort_holdout_provenance.csv"
    write_csv(holdout_path, heldout, fields)
    statuses, reasons, verified = Counter(), Counter(), Counter()
    with endpoints.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            statuses[row["status"]] += 1
            reasons.update(json.loads(row["reasons"]))
            verified[row["sqlite_verified"]] += 1
    endpoint_summary = HERE / "endpoint_audit_summary.json"
    write_json(endpoint_summary, {"status_counts": dict(statuses), "exclusion_reason_counts": dict(reasons),
                                  "sqlite_cross_check_counts": dict(verified), "full_audit": record(endpoints)})
    source_endpoint = HERE / "endpoint_audit.csv"
    if source_endpoint.exists():
        # Preserve the exact full bytes in the verified archive before removing this duplicate.
        if digest(source_endpoint) != digest(endpoints):
            raise ValueError("Refusing to remove an endpoint audit that differs from its archive")
        source_endpoint.unlink()
    output = {"scientific_inputs_unchanged": True,
              "scientific_preparation_code_sha256": scientific["policy"]["sources"]["preparation_code"]["sha256"],
              "scientific_manifests": scientific["manifests"],
              "full_local_archives": {"members": record(members), "endpoints": record(endpoints)},
              "portable_views": {"members": record(compact_path), "heldout_provenance": record(holdout_path),
                                 "endpoint_summary": record(endpoint_summary)},
              "membership_rows": len(rows), "unique_heldout_rows": len(heldout),
              "note": "Full local archives are preserved byte-for-byte. Portable views are derived from them; source row IDs and raw-source hashes enable reconstruction."}
    write_json(HERE / "cohort_publication_manifest.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
