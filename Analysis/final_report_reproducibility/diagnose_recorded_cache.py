"""Read-only diagnostic: repeat heads using the historical frozen feature cache.

This isolates fresh feature extraction from head execution. The optional local
SQLite cache is not needed by replay.py and is not distributed in this bundle.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from replay import digest, read_json, read_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--mpnn-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output, cache_path = args.repo_root.resolve(), args.output.resolve(), args.cache.resolve()
    bundle = repo / "Analysis/final_report_reproducibility"
    inputs = bundle / "inputs"
    manifest = read_json(inputs / "manifest.json")
    for rel, expected in manifest["input_sha256"].items():
        if digest(bundle / rel) != expected:
            raise ValueError("Input hash mismatch: " + rel)
    for rel, expected in manifest["canonical_source_sha256"].items():
        if digest(repo / rel) != expected:
            raise ValueError("Source hash mismatch: " + rel)
    checkpoint = args.mpnn_dir / manifest["backbone"]["checkpoint_path"]
    if digest(checkpoint) != manifest["backbone"]["checkpoint_sha256"]:
        raise ValueError("Backbone checkpoint mismatch")
    if output.exists():
        raise ValueError("Use a fresh diagnostic output directory")
    sys.path.insert(0, str(repo / "Code"))
    sys.path.insert(0, str(repo / "Analysis/local_heads"))
    import torch
    from scorer.data import load_dataset, fixed_orders, backbone_features
    from scorer.local_heads import build_head, local_region
    from scorer.predictor import load_backbone, weight_digest
    from scorer.train_local_heads import LocalFeatureBank, evaluate_head
    from scorer.frozen_local_baseline import FrozenLogLikelihood
    from local_metrics import score, validate_truth, preference
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True)
    started = time.perf_counter()
    thresholds = manifest["predeclared_acceptance"]
    record = dict(scope="saved_head_and_frozen_output_projection_on_readonly_recorded_features",
                  fresh_backbone_feature_extraction=False, training=False, cache_open_mode="ro",
                  cache_metadata_sha256=digest(cache_path.parent / "metadata.json"),
                  cache_database_bytes=cache_path.stat().st_size,
                  cache_database_sha256=None,
                  cache_hash_scope="Each used row's stored digest is checked; the complete selected feature tensor stream is hashed. Unused database rows are not hashed.",
                  script_sha256=digest(__file__), helper_script_sha256=digest(bundle / "replay.py"),
                  input_manifest_sha256=digest(inputs / "manifest.json"),
                  command=[sys.executable, "-B", *sys.argv], tolerances=thresholds,
                  environment=dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), device="cuda"))
    write_json(output / "started.json", record)
    _, parents, rows = load_dataset(inputs / "heldout_dataset.json")
    for row in rows:
        parent = parents[row["parent_id"]]
        changed, region = local_region(parent["coordinates"], row["reference_sequence"], row["variant_sequence"])
        row.update(swapped_indices=changed, region_indices=region, d=-row["target"], family=parent["hssp_family"],
                   component=parent["homology_group"], restores_wild_type=any(
                       row["reference_sequence"][i] == parent["reference_sequence"][i] or
                       row["variant_sequence"][i] == parent["reference_sequence"][i] for i in changed))
    truth = validate_truth([r for r in read_csv(repo / "Analysis/local_heads/heldout_pairs.csv") if r["split"] == "test"])
    if len(rows) != 885 or len(parents) != 20 or set(truth) != {r["pair_id"] for r in rows}:
        raise ValueError("Cohort coverage differs")
    extractor, _ = load_backbone(args.mpnn_dir, checkpoint, "cuda")
    before = weight_digest(extractor.model)
    metadata = read_json(cache_path.parent / "metadata.json")
    if metadata["identity"]["weights"] != before or metadata["identity"]["checkpoint"] != digest(checkpoint) or metadata["width"] != 149 or metadata["torch"] != str(torch.__version__):
        raise ValueError("Cache metadata differs from the fixed model/environment")
    db = sqlite3.connect(cache_path.as_uri() + "?mode=ro", uri=True)
    sequences, values = defaultdict(set), {}
    for row in rows:
        sequences[row["parent_id"]].update((row["reference_sequence"], row["variant_sequence"]))
    selected_hash = hashlib.sha256()
    try:
        for pid in sorted(sequences):
            features = backbone_features(parents[pid], "cpu")
            prefix_hash = hashlib.sha256()
            for name, tensor in sorted(features.items()):
                value = tensor.detach().cpu().contiguous()
                prefix_hash.update(f"{name}|{value.dtype}|{tuple(value.shape)}".encode())
                prefix_hash.update(value.numpy().tobytes())
            for index, order in enumerate(fixed_orders(len(parents[pid]["reference_sequence"]), 8, 137, pid)):
                prefix = prefix_hash.hexdigest() + "|" + json.dumps(order)
                for sequence in sorted(sequences[pid]):
                    key = hashlib.sha256((prefix + "|" + sequence).encode()).hexdigest()
                    hit = db.execute("SELECT length,width,vectors,mask,digest FROM features WHERE key=?", (key,)).fetchone()
                    if not hit:
                        raise ValueError("Missing recorded feature; diagnostic never computes or writes entries")
                    length, width, vectors, mask, checksum = hit
                    if length != len(sequence) or width != 149 or hashlib.sha256(vectors + mask).hexdigest() != checksum:
                        raise ValueError("Corrupt/incompatible recorded feature")
                    values[pid, sequence, index] = (torch.frombuffer(bytearray(vectors), dtype=torch.float32).reshape(length, width).clone(),
                                                    torch.frombuffer(bytearray(mask), dtype=torch.float32).clone())
                    selected_hash.update(json.dumps([pid, sequence, index]).encode())
                    selected_hash.update(vectors)
                    selected_hash.update(mask)
    finally:
        db.close()
    class RecordedBank(LocalFeatureBank):
        device = "cuda"

        def __init__(self):
            pass

        def get_many(self, pid, sequences, index):
            return [values[pid, sequence, index] for sequence in sequences]
    backend = RecordedBank()
    expected = defaultdict(dict)
    for row in read_csv(repo / "Analysis/local_heads/heldout_predictions.csv"):
        if row["split"] == "test":
            expected[row["run_id"]][row["pair_id"]] = float(row["canonical_score"])
    runs = [r for r in read_json(repo / "Analysis/local_heads/checkpoint_registry.json")["runs"] if not r["control"]]
    runs.append(dict(run_id="frozen", head="whole_chain_mean", objective="ranking"))
    comparisons = []
    for run in runs:
        if run["run_id"] == "frozen":
            head = FrozenLogLikelihood(extractor.model.W_out).cuda()
        else:
            saved = torch.load(inputs / "checkpoints" / run["run_id"] / "head.pt", map_location="cuda", weights_only=True)
            head = build_head(run["head"], 149, 64, 4).cuda()
            head.load_state_dict(saved["head_state_dict"], strict=True)
        result = evaluate_head(head, rows, backend, run["head"], run["objective"], 8, 64)
        actual = {r["pair_id"]: -r["q"] for r in result["predictions"]}
        reference = expected[run["run_id"]]
        if set(actual) != set(reference) or set(actual) != set(truth):
            raise ValueError("Prediction coverage differs")
        error = max(abs(actual[p] - reference[p]) for p in truth)
        changed = sum(preference(actual[p], 1e-8) != preference(reference[p], 1e-8) for p in truth)
        am = score(truth, actual, regression=run["objective"] == "regression")[0]
        em = score(truth, reference, regression=run["objective"] == "regression")[0]
        item = dict(run_id=run["run_id"], pairs=len(actual), maximum_absolute_prediction_difference=error,
                    predictions_exactly_equal=error == 0, metrics_exactly_equal=am == em, changed_preferences=changed,
                    predictions_within_tolerance=all(math.isclose(actual[p], reference[p], rel_tol=thresholds["prediction_rtol"],
                                                               abs_tol=thresholds["prediction_atol"]) for p in truth))
        comparisons.append(item)
        print(json.dumps(item), flush=True)
    if before != weight_digest(extractor.model):
        raise ValueError("Backbone weights changed")
    record.update(status="exactly_reproduced" if all(x["predictions_exactly_equal"] and x["metrics_exactly_equal"] for x in comparisons) else "numerical_differences",
                  selected_feature_tensor_sha256=selected_hash.hexdigest(), sequence_order_features=len(values),
                  test_pairs=len(rows), test_parents=len(parents), comparisons=comparisons,
                  total_seconds=time.perf_counter() - started, backbone_weights_unchanged=True)
    write_json(output / "diagnostic.json", record)
    print(json.dumps({"status": record["status"], "seconds": record["total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
