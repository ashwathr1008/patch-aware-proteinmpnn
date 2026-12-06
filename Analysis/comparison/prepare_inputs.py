"""Export the frozen common swap test and exact structural/mutation provenance."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Analysis"))
from legacy_records import legacy_record


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_checked(path, content):
    content = content.encode("utf-8") if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("Existing artifact differs; use a new output directory: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def mutation_codes(parent, sequence):
    if len(parent) != len(sequence):
        raise ValueError("Indel/unaligned member")
    changes = [f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(parent, sequence)) if a != b]
    if len(changes) > 2:
        raise ValueError("Member exceeds double-mutant support")
    return ":".join(changes) if changes else "WT"


def main(output):
    manifest_path = ROOT / "Data/processed/vani_training_v3_10k/stability_pairs.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["units"] != "kcal/mol" or manifest["sign_convention"] != "positive_destabilizing":
        raise ValueError("Unexpected source target convention")
    all_parents = {p["parent_id"]: p for p in manifest["parents"]}
    pairs = [p for p in manifest["pairs"] if all_parents[p["parent_id"]]["split"] == "test"]
    pairs.sort(key=lambda p: p["pair_id"])
    active = {p["parent_id"] for p in pairs}
    if len(pairs) != 1500 or len(active) != 23 or len({p["pair_id"] for p in pairs}) != 1500:
        raise ValueError("Unexpected common test membership")
    files = {
        "ours_swap_10k": ROOT / "Results/stability-head-swaps-v3-10k/test_metrics.json",
        "ours_mixed_10k": ROOT / "Results/stability-head-mixed-v2-10k/shared_v3_swap_test_metrics.json"
    }
    metrics = {model: json.loads(legacy_record(ROOT, path).read_text()) for model, path in files.items()}
    predictions = {model: {p["pair_id"]: p for p in report["predictions"]} for model, report in metrics.items()}
    if any(set(rows) != {p["pair_id"] for p in pairs} for rows in predictions.values()):
        raise ValueError("Existing model results do not cover exactly the common test")
    parents = []
    for pid in sorted(active):
        parent = dict(all_parents[pid])
        source = (manifest_path.parent / parent["pdb_path"]).resolve()
        if sha(source) != parent["pdb_sha256"]:
            raise ValueError("Structure checksum mismatch")
        relative = "inputs/structures/" + source.name
        save_checked(output / relative, source.read_bytes())
        parent["pdb_path"] = relative
        parents.append(parent)
    rows = []
    for pair in pairs:
        pid = pair["parent_id"]
        parent = all_parents[pid]
        ref, var = pair["reference_sequence"], pair["variant_sequence"]
        if ref == var or Counter(ref) != Counter(var) or not math.isfinite(pair["ddg"]):
            raise ValueError("Invalid measured swap")
        for model in predictions:
            if abs(predictions[model][pair["pair_id"]]["target"] - pair["ddg"]) > 1e-10:
                raise ValueError("Ground-truth mismatch")
        rows.append({"pair_id": pair["pair_id"], "parent_id": pid, "homology_group": parent["homology_group"],
                     "split": "test", "chain": parent["chain"], "parent_sequence": parent["reference_sequence"],
                     "reference_sequence": ref, "variant_sequence": var,
                     "wt_to_reference": mutation_codes(parent["reference_sequence"], ref),
                     "wt_to_variant": mutation_codes(parent["reference_sequence"], var),
                     "experimental_ddg_kcal_mol": pair["ddg"],
                     "ours_swap_ddg_kcal_mol": predictions["ours_swap_10k"][pair["pair_id"]]["prediction"],
                     "ours_mixed_ddg_kcal_mol": predictions["ours_mixed_10k"][pair["pair_id"]]["prediction"],
                     "reference_measurement_rows": json.dumps(pair["measurement_id"]["reference"]),
                     "variant_measurement_rows": json.dumps(pair["measurement_id"]["variant"])})
    save_checked(output / "inputs/common_swap_test.csv", csv_text(rows, list(rows[0])))
    save_checked(output / "inputs/parents.json", json.dumps(parents, indent=2) + "\n")
    audit = [{"parent_id": p["parent_id"], "homology_group": p["homology_group"],
              "thermompnn_checkpoint_sha256": "", "supervised_train_overlap": "unknown",
              "supervised_validation_overlap": "unknown", "homology_overlap": "unknown", "method_threshold_coverage": "",
              "evidence_source": "", "unseen_protein_eligible": "unverified"} for p in parents]
    save_checked(output / "audit/thermompnn_overlap.csv", csv_text(audit, list(audit[0])))
    models = []
    for model, directory in (("ours_swap_10k", "stability-head-swaps-v3-10k"), ("ours_mixed_10k", "stability-head-mixed-v2-10k")):
        checkpoint = ROOT / "Results" / directory / "head.pt"
        models.append({"model_id": model, "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                       "checkpoint_sha256": sha(checkpoint), "metrics_sha256": sha(legacy_record(ROOT, files[model]))})
    models.extend({"model_id": model, "checkpoint": None, "checkpoint_sha256": None, "overlap_status": "unknown"}
                  for model in ("thermompnn_d_epistatic", "thermompnn_d_additive"))
    provenance = {"source_manifest": manifest_path.relative_to(ROOT).as_posix(), "source_manifest_sha256": sha(manifest_path),
                  "label_source": manifest["label_source"], "quality_policy": manifest["quality_policy"],
                  "pairs": len(rows), "parents": len(parents), "homology_groups": len({p["homology_group"] for p in parents}),
                  "models": models, "thermompnn_inference_started": False, "overlap_audit_complete": False}
    save_checked(output / "inputs/provenance.json", json.dumps(provenance, indent=2) + "\n")
    results = {model: {"all": report["all"], "source_result": files[model].relative_to(ROOT).as_posix()} for model, report in metrics.items()}
    targets = [r["experimental_ddg_kcal_mol"] for r in rows]
    results["zero_ddg"] = {"count": len(rows), "mae": sum(abs(t) for t in targets) / len(targets),
                           "rmse": math.sqrt(sum(t * t for t in targets) / len(targets)), "spearman": None}
    save_checked(output / "results/current_heads.json", json.dumps(results, indent=2) + "\n")
    print(json.dumps({"pairs": len(rows), "parents": len(parents), "groups": provenance["homology_groups"],
                      "output": str(output), "external_overlap_status": "unknown", "thermompnn_inference_started": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    main(arguments.output.resolve())
