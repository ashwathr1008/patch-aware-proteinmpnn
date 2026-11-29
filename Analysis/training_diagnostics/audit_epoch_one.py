"""Independent epoch-one audit; never reads or scores test predictions.

`weights` is CPU-only and checks trained weights plus saved optimizer steps.
`validation` scores the three seeded epoch0 heads using read-only frozen
features, and recomputes selected epoch1 MAE from saved validation predictions.
It neither trains nor changes source runs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(ROOT / "Code"))
import torch
from baseline.run_baseline import sha256
from scorer.data import load_dataset
from scorer.predictor import StabilityHead, weight_digest
from scorer.train_family_heads import MemoryFeatureBank, evaluate_head


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def weight_audit(run):
    complete, config, history = (read_json(run / name) for name in ("complete.json", "config.json", "history.json"))
    if complete["head_sha256"] != sha256(run / "head.pt"):
        raise ValueError("Selected checkpoint hash differs")
    bundle = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    if config != bundle["config"] or last["signature"] != complete["signature"]:
        raise ValueError("Saved source artifacts disagree")
    torch.manual_seed(config["seed"])
    initial = StabilityHead(config["input_width"], config["hidden_width"])
    trained = bundle["head_state_dict"]
    differences = {name: (trained[name].cpu() - value).double() for name, value in initial.state_dict().items()}
    changed = {name: int(torch.count_nonzero(value)) for name, value in differences.items()}
    splits = read_json(run / "splits.json")
    train_pairs = sum(row["split"] == "train" for row in splits["pairs"])
    updates_per_epoch = math.ceil(train_pairs / config["batch_size"])
    steps = [int(state["step"].item()) for state in last["optimizer_state_dict"]["state"].values()]
    expected_steps = updates_per_epoch * last["epoch"]
    if not steps or set(steps) != {expected_steps}:
        raise ValueError("Saved optimizer steps do not match completed epochs")
    if not all(changed.values()) or config["backbone_digest_before"] != config["backbone_digest_after"]:
        raise ValueError("Head updates or frozen backbone evidence failed")
    best = min(history, key=lambda h: h["validation_mae"])
    if best["epoch"] != config["best_epoch"] or best["validation_mae"] != config["best_validation_mae"]:
        raise ValueError("Selection did not use lowest validation MAE")
    return dict(model=config["model"], seed=config["seed"], train_pairs=train_pairs,
        updates_per_epoch=updates_per_epoch, best_epoch=config["best_epoch"], epochs_run=last["epoch"],
        selected_checkpoint_updates=updates_per_epoch * config["best_epoch"], optimizer_updates_verified=expected_steps,
        optimizer_parameter_step_counts=sorted(set(steps)), selected_parameters_changed=sum(changed.values()),
        selected_parameter_l2_change=math.sqrt(sum(float((delta * delta).sum()) for delta in differences.values())),
        changed_per_parameter=changed, initial_head_sha256=weight_digest(initial), selected_head_sha256=complete["head_sha256"],
        train_mse_first=history[0]["train_mse"], train_mse_last=history[-1]["train_mse"],
        validation_mae_best=best["validation_mae"], validation_mae_last=history[-1]["validation_mae"],
        saved_nonzero_head_gradient_evidence=config["head_nonzero_gradient_verified"],
        backbone_hash_unchanged=True, source_config_sha256=sha256(run / "config.json"),
        source_history_sha256=sha256(run / "history.json"), source_last_checkpoint_sha256=sha256(run / "last.pt"),
        test_data_or_predictions_scored=False)


class ReadOnlyCache:
    """Read the exact existing CUDA extraction namespace, with no cache writes."""
    def __init__(self, source_root, config):
        candidates = []
        source_hash = sha256(source_root / config["mpnn_dir"] / "protein_mpnn_utils.py")
        for metadata in (source_root / config["cache_dir"]).glob("*/metadata.json"):
            content = read_json(metadata)
            identity = content["identity"]
            if (identity["weights"] == config["backbone_digest_before"] and
                identity["checkpoint"] == config["checkpoint_sha256"] and
                identity["source"] == source_hash and
                identity["features"] == "final_decoder_plus_actual_identity_float32" and
                content["width"] == config["input_width"] and content["torch"] == str(torch.__version__) and
                identity["device"] == config["device"]):
                candidates.append(metadata.parent / "features.sqlite")
        if len(candidates) != 1:
            raise ValueError("Expected one compatible source frozen-feature namespace")
        self.path = candidates[0]
        self.width = config["input_width"]
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)

    def get_many(self, features, sequences, order):
        digest = hashlib.sha256()
        for name, tensor in sorted(features.items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}".encode())
            digest.update(value.numpy().tobytes())
        prefix = digest.hexdigest() + "|" + json.dumps(order)
        values = []
        for sequence in sequences:
            key = hashlib.sha256((prefix + "|" + sequence).encode()).hexdigest()
            row = self.db.execute("SELECT length,width,vectors,mask,digest FROM features WHERE key=?", (key,)).fetchone()
            if row is None:
                raise ValueError("Required validation feature missing; diagnostic does not extract or write features")
            length, width, vectors, mask, checksum = row
            if width != self.width or length != len(sequence) or hashlib.sha256(vectors + mask).hexdigest() != checksum:
                raise ValueError("Invalid cached frozen feature")
            values.append((torch.frombuffer(bytearray(vectors), dtype=torch.float32).reshape(length, width).clone(),
                           torch.frombuffer(bytearray(mask), dtype=torch.float32).clone()))
        return values

    def close(self):
        self.db.close()


def validation_audit(runs, device, threads, memory_gib):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    config = read_json(runs[0] / "config.json")
    source_root = runs[0].parents[3]
    manifest = source_root / config["datasets"]["swap"]
    raw, parents, pairs = load_dataset(manifest)
    rows = [p for p in pairs if p["split"] == "validation"]
    cache = ReadOnlyCache(source_root, config)
    bank = MemoryFeatureBank(cache, parents, config["orders"], device, memory_gib, "cpu")
    zero_mae = sum(abs(p["target"]) for p in rows) / len(rows)
    initial_metrics, result = {}, []
    try:
        for run in runs:
            cfg = read_json(run / "config.json")
            if cfg["orders"] != config["orders"] or cfg["checkpoint_sha256"] != config["checkpoint_sha256"]:
                raise ValueError("Run frozen features/orders differ")
            seed = cfg["seed"]
            if seed not in initial_metrics:
                torch.manual_seed(seed)
                head = StabilityHead(cfg["input_width"], cfg["hidden_width"]).to(device)
                initial_metrics[seed] = evaluate_head(head, rows, bank, cfg["order_count"], cfg["batch_size"])["all"]
            saved = read_json(run / "validation_metrics.json")
            truth = {p["pair_id"]: p for p in rows}
            if len(saved["predictions"]) != len(truth) or {p["pair_id"] for p in saved["predictions"]} != set(truth):
                raise ValueError("Saved validation pair coverage differs")
            for p in saved["predictions"]:
                if p["parent_id"] != truth[p["pair_id"]]["parent_id"] or p["target"] != truth[p["pair_id"]]["target"] or not math.isfinite(p["prediction"]):
                    raise ValueError("Saved validation identity/target/prediction differs")
            selected_mae = sum(abs(p["prediction"] - p["target"]) for p in saved["predictions"]) / len(rows)
            if not math.isclose(selected_mae, cfg["best_validation_mae"], abs_tol=1e-10, rel_tol=1e-10):
                raise ValueError("Saved selected validation MAE not reproduced")
            result.append(dict(model=cfg["model"], seed=seed, validation_count=len(rows),
                epoch0_mae=initial_metrics[seed]["mae"], selected_epoch=cfg["best_epoch"], selected_mae=selected_mae,
                selected_minus_epoch0_mae=selected_mae - initial_metrics[seed]["mae"], zero_prediction_mae=zero_mae,
                validation_only=True, cache_open_mode="read_only", inference_device=device,
                selected_metric_source="recomputed from saved validation predictions; not a new inference",
                source_validation_predictions_sha256=sha256(run / "validation_metrics.json"),
                initialized_head_shared_between_conditions=True))
    finally:
        cache.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("weights", "validation"))
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Project-family-retrain-20261128/Results/family-retrain-20261128")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-gib", type=float, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a fresh diagnostic output")
    runs = [args.source.resolve() / model / f"seed-{seed}" for model in ("swap", "mixed") for seed in (137, 271, 409)]
    result = dict(action=args.action, source=os.path.relpath(args.source.resolve(), ROOT).replace("\\", "/"), tests_scored=False,
                  results=[weight_audit(run) for run in runs])
    if args.action == "validation":
        result["validation_diagnostic"] = validation_audit(runs, args.device, args.threads, args.memory_gib)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
