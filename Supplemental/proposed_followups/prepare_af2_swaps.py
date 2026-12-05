"""Prepare the frozen swap cohort and query FASTAs before parent MSA generation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "Analysis/final_report_reproducibility/inputs"
PREDICTIONS = ROOT / "Analysis/local_heads/heldout_predictions.csv"


def prepare(destination):
    dataset = json.loads((INPUTS / "heldout_dataset.json").read_text())
    parents = {p["parent_id"]: p for p in dataset["parents"]}
    with PREDICTIONS.open(newline="") as stream:
        scores = [r for r in csv.DictReader(stream)
                  if r["split"] == "test" and r["run_id"] == "frozen"]
    frozen = {r["pair_id"]: r for r in scores}
    pairs = dataset["pairs"]
    if len(scores) != 885 or len(frozen) != 885 or len(pairs) != 885 or set(frozen) != {p["pair_id"] for p in pairs}:
        raise ValueError("Expected 885 unique test pairs matched one-to-one to frozen predictions")
    references = {}
    for name, p in parents.items():
        coords = (INPUTS / p["pdb_path"]).read_bytes()
        if hashlib.sha256(coords).hexdigest() != p["pdb_sha256"]:
            raise ValueError(f"Structure checksum mismatch for {name}")
        mapping = p["residue_mapping"]
        if [r["position"] for r in mapping] != list(range(1, len(mapping) + 1)) or ''.join(r["aa"] for r in mapping) != p["reference_sequence"]:
            raise ValueError(f"Invalid coordinate mapping for {name}")
        references[name] = p["reference_sequence"]
    endpoints = {}
    rows = []
    for pair in pairs:
        name = pair["parent_id"]
        a, b = pair["reference_sequence"], pair["variant_sequence"]
        i, j = sorted(pair["swapped_indices"])
        changed = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(a) != len(b) or len(a) != len(references[name]) or changed != [i, j] or (a[i], a[j]) != (b[j], b[i]):
            raise ValueError(f"Invalid swap {pair['pair_id']}")
        pred = frozen[pair["pair_id"]]
        if pred["parent_id"] != name or float(pred["target"]) != pair["ddg"]:
            raise ValueError(f"Prediction mismatch for {pair['pair_id']}")
        row = dict(pair_id=pair["pair_id"], parent=name, family=pred["hssp_family"], component=pred["component"],
                   patch_indices_zero_based=pair["region_indices"], swap_indices_zero_based=[i, j],
                   frozen_A_minus_B=float(pred["canonical_score"]), measured_A_minus_B=pair["ddg"])
        for label, seq in (("A", a), ("B", b)):
            key = hashlib.sha256((name + "|" + seq).encode()).hexdigest()
            endpoints[key] = {"parent": name, "sequence": seq}
            row[label] = key
        rows.append(row)
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {"pairs": rows, "endpoints": endpoints, "parents": parents, "seeds": [0, 1, 2],
                "cohort_sha256": hashlib.sha256((INPUTS / "heldout_dataset.json").read_bytes()).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (destination / "parents.fasta").open("w") as out:
        for name, seq in references.items():
            out.write(f">{name}\n{seq}\n")
    with (destination / "variants.fasta").open("w") as out:
        for key, endpoint in endpoints.items():
            out.write(f">{key}\n{endpoint['sequence']}\n")
    print(f"{len(rows)} swaps, {len(parents)} parents, {len(endpoints)} unique parent/sequence endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New output directory")
    prepare(parser.parse_args().destination)
