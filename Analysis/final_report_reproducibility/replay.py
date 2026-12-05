"""Repeat final-report held-out inference from frozen backbone and saved heads.

No training, checkpoint selection, network access, or feature-cache reuse.
Original inputs and published predictions are opened read-only. All new outputs
are written to a new --output directory. Requires PyTorch and NumPy.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--mpnn-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo_root.resolve(), args.output.resolve()
    bundle = repo / "Analysis/final_report_reproducibility"
    inputs = bundle / "inputs"
    manifest = read_json(inputs / "manifest.json")
    checkpoint = (args.checkpoint or args.mpnn_dir / "vanilla_model_weights/v_48_020.pt").resolve()
    if output.exists():
        raise ValueError("Use a new output directory; completed or partial repeats are never overwritten")
    for relative, expected in manifest["input_sha256"].items():
        if digest(bundle / relative) != expected:
            raise ValueError("Input checksum mismatch: " + relative)
    for relative, expected in manifest["canonical_source_sha256"].items():
        if digest(repo / relative) != expected:
            raise ValueError("Canonical source checksum mismatch: " + relative)
    if digest(checkpoint) != manifest["backbone"]["checkpoint_sha256"]:
        raise ValueError("Use the recorded original v_48_020.pt checkpoint")
    source = args.mpnn_dir.resolve() / "protein_mpnn_utils.py"
    normalized_source = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if normalized_source != manifest["backbone"]["source_lf_sha256"]:
        raise ValueError("ProteinMPNN source does not match the recorded upstream revision")
    sys.path.insert(0, str(repo / "Code"))
    sys.path.insert(0, str(repo / "Analysis/local_heads"))
    import torch
    from scorer.data import load_dataset, fixed_orders, backbone_features
    from scorer.local_heads import build_head, local_region
    from scorer.predictor import load_backbone, weight_digest
    from scorer.train_local_heads import LocalFeatureBank, evaluate_head
    from scorer.frozen_local_baseline import FrozenLogLikelihood, verify_projection
    from local_metrics import score, validate_truth, preference

    # These thresholds were fixed before inference and recorded in started.json.
    # They are not changed in response to results. Exact equality is also reported.
    tolerances = dict(prediction_atol=1e-5, prediction_rtol=1e-5,
                      continuous_metric_atol=1e-6, accuracy_atol=0.0,
                      maximum_changed_preferences=0)
    if tolerances != manifest["predeclared_acceptance"]:
        raise ValueError("Acceptance thresholds differ from the recorded input manifest")
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(137)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(137)
    output.mkdir(parents=True)
    start = time.perf_counter()
    environment = dict(python=sys.version, executable=sys.executable,
                       platform=platform.platform(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, device=args.device,
                       gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
                       threads=torch.get_num_threads(), deterministic_algorithms=True,
                       tf32=False, CUBLAS_WORKSPACE_CONFIG=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    try:
        environment["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        environment["nvidia_smi"] = None
    run_record = dict(scope="fresh_backbone_and_24_saved_heads_plus_frozen_on_all_885_test_pairs",
                      training=False, feature_cache_reused=False, evaluation_only=True,
                      evidence_snapshot_commit=manifest["evidence_snapshot_commit"],
                      source_manifest_sha256=digest(inputs / "manifest.json"),
                      replay_script_sha256=digest(__file__),
                      command=[sys.executable, "-B", *sys.argv],
                      environment=environment, tolerances=tolerances,
                      original_training_environment=manifest["original_training_environment"],
                      backbone_checkpoint_sha256=digest(checkpoint),
                      backbone_source_sha256=digest(source),
                      backbone_source_lf_sha256=normalized_source)
    write_json(output / "started.json", run_record)
    print(json.dumps({"phase": "loading", "device": args.device, "tolerances": tolerances}), flush=True)
    _, parents, rows = load_dataset(inputs / "heldout_dataset.json")
    if len(rows) != 885 or len(parents) != 20 or any(row["split"] != "test" for row in rows):
        raise ValueError("The replay must use the complete fixed 885-pair/20-parent test cohort")
    for row in rows:
        parent = parents[row["parent_id"]]
        changed, region = local_region(parent["coordinates"], row["reference_sequence"], row["variant_sequence"])
        row.update(swapped_indices=changed, region_indices=region, d=-row["target"],
                   family=parent["hssp_family"], component=parent["homology_group"],
                   restores_wild_type=any(row["reference_sequence"][i] == parent["reference_sequence"][i]
                                          or row["variant_sequence"][i] == parent["reference_sequence"][i]
                                          for i in changed))
    truth = validate_truth([r for r in read_csv(repo / "Analysis/local_heads/heldout_pairs.csv") if r["split"] == "test"])
    if set(truth) != {r["pair_id"] for r in rows}:
        raise ValueError("Replay pair IDs differ from the published test cohort")
    for row in rows:
        expected = truth[row["pair_id"]]
        for field in ("parent_id", "reference_sequence", "variant_sequence"):
            if row[field] != expected[field]:
                raise ValueError("Cohort field mismatch: " + field)
        if row["target"] != expected["target"] or row["region_indices"] != [int(x) for x in expected["region_indices"].split()]:
            raise ValueError("Target or local region differs from the published cohort")
    extractor, _ = load_backbone(args.mpnn_dir.resolve(), checkpoint, args.device)
    before = weight_digest(extractor.model)
    orders = {pid: fixed_orders(len(parent["reference_sequence"]), 8, 137, pid) for pid, parent in parents.items()}
    sequences = defaultdict(set)
    for row in rows:
        sequences[row["parent_id"]].update((row["reference_sequence"], row["variant_sequence"]))
    values = {}
    feature_hash = hashlib.sha256()
    extractor_calls = 0
    extraction_start = time.perf_counter()
    for pid in sorted(sequences):
        features = backbone_features(parents[pid], args.device)
        entries = sorted(sequences[pid])
        for index, order in enumerate(orders[pid]):
            for offset in range(0, len(entries), 128):
                batch = entries[offset:offset + 128]
                vectors, masks = extractor(features, batch, order)
                extractor_calls += 1
                for sequence, vector, mask in zip(batch, vectors, masks):
                    item = (vector.detach().cpu().float().contiguous().clone(),
                            mask.detach().cpu().float().contiguous().clone())
                    values[pid, sequence, index] = item
                    feature_hash.update(json.dumps([pid, sequence, index]).encode())
                    for tensor in item:
                        feature_hash.update(tensor.numpy().tobytes())
        print(json.dumps({"phase": "fresh_features", "parent": pid, "parents_done": len({k[0] for k in values}),
                          "sequence_order_features": len(values), "seconds": round(time.perf_counter() - extraction_start, 3)}), flush=True)
    extraction_seconds = time.perf_counter() - extraction_start

    class FreshBank(LocalFeatureBank):
        def __init__(self):
            self.device = args.device

        def get_many(self, pid, sequences, index):
            return [values[pid, sequence, index] for sequence in sequences]

    backend = FreshBank()
    example = rows[0]
    pid = example["parent_id"]
    projection_check = verify_projection(extractor, backbone_features(parents[pid], args.device),
                                         [example["reference_sequence"], example["variant_sequence"]], orders[pid][0])
    expected_predictions = defaultdict(dict)
    for row in read_csv(repo / "Analysis/local_heads/heldout_predictions.csv"):
        if row["split"] == "test":
            expected_predictions[row["run_id"]][row["pair_id"]] = float(row["canonical_score"])
    registry = read_json(repo / "Analysis/local_heads/checkpoint_registry.json")["runs"]
    runs = [r for r in registry if not r["control"]]
    runs.append(dict(run_id="frozen", objective="ranking", head="whole_chain_mean", seed=None))
    if set(expected_predictions) != {r["run_id"] for r in runs}:
        raise ValueError("Expected exactly 24 learned fits and one frozen reference")
    comparison = []
    output_rows = []
    failed = []
    for run in runs:
        run_id, objective, head_name = run["run_id"], run["objective"], run["head"]
        if run_id == "frozen":
            head = FrozenLogLikelihood(extractor.model.W_out).to(args.device)
        else:
            head_path = inputs / "checkpoints" / run_id / "head.pt"
            if digest(head_path) != run["head_sha256"]:
                raise ValueError("Saved fitted checkpoint differs: " + run_id)
            saved = torch.load(head_path, map_location=args.device, weights_only=True)
            head = build_head(head_name, 149, 64, 4).to(args.device)
            head.load_state_dict(saved["head_state_dict"], strict=True)
        result = evaluate_head(head, rows, backend, head_name, objective, 8, 64)
        predictions = {r["pair_id"]: -r["q"] for r in result["predictions"]}
        expected = expected_predictions[run_id]
        if set(predictions) != set(truth) or set(expected) != set(truth):
            raise ValueError("Missing/extra prediction coverage: " + run_id)
        errors = [abs(predictions[pid] - expected[pid]) for pid in truth]
        close = all(math.isclose(predictions[pid], expected[pid], rel_tol=tolerances["prediction_rtol"],
                                abs_tol=tolerances["prediction_atol"]) for pid in truth)
        changed = sum(preference(predictions[pid], 1e-8) != preference(expected[pid], 1e-8) for pid in truth)
        observed_metrics = score(truth, predictions, regression=objective == "regression")[0]
        expected_metrics = score(truth, expected, regression=objective == "regression")[0]
        metric_differences = {}
        metric_pass = True
        for field, expected_value in expected_metrics.items():
            actual = observed_metrics[field]
            if expected_value is None:
                metric_pass = metric_pass and actual is None
            elif isinstance(expected_value, (int, float)):
                difference = actual - expected_value
                metric_differences[field] = difference
                threshold = tolerances["accuracy_atol"] if "accuracy" in field else tolerances["continuous_metric_atol"]
                metric_pass = metric_pass and abs(difference) <= threshold
            else:
                metric_pass = metric_pass and actual == expected_value
        passed = close and changed == 0 and metric_pass
        if not passed:
            failed.append(run_id)
        comparison.append(dict(run_id=run_id, pairs=len(predictions), passed=passed,
                               predictions_exactly_equal=all(e == 0 for e in errors),
                               maximum_absolute_prediction_difference=max(errors),
                               mean_absolute_prediction_difference=statistics.mean(errors),
                               changed_preferences=changed, predictions_within_tolerance=close,
                               metrics_within_tolerance=metric_pass, metric_differences=metric_differences,
                               repeated_metrics=observed_metrics, published_metrics=expected_metrics))
        for pid in sorted(truth):
            output_rows.append(dict(run_id=run_id, pair_id=pid, canonical_score=predictions[pid],
                                    published_canonical_score=expected[pid], difference=predictions[pid] - expected[pid]))
        print(json.dumps({"phase": "readout", "run_id": run_id, "passed": passed,
                          "maximum_absolute_difference": max(errors), "changed_preferences": changed}), flush=True)
    if before != weight_digest(extractor.model):
        raise ValueError("Frozen ProteinMPNN weights changed during evaluation")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    run_record.update(status="passed" if not failed else "failed", failed_runs=failed,
                      test_pairs=885, test_parents=20, unique_parent_sequence_endpoints=sum(map(len, sequences.values())),
                      orders=8, fresh_sequence_order_features=len(values), extractor_calls=extractor_calls,
                      feature_tensor_sha256=feature_hash.hexdigest(), feature_extraction_seconds=extraction_seconds,
                      frozen_projection_check=projection_check, backbone_weights_unchanged=True,
                      comparison=comparison, prediction_rows=len(output_rows),
                      predictions_sha256=digest(output / "predictions.csv"), total_seconds=time.perf_counter() - start)
    write_json(output / "repeat.json", run_record)
    print(json.dumps({"status": run_record["status"], "prediction_rows": len(output_rows),
                      "total_seconds": run_record["total_seconds"], "failed_runs": failed}), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
