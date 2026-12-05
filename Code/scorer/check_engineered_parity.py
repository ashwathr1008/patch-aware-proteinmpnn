"""Verify all 24 engineered channels against upstream on one TRAIN pair.

Uses all eight prespecified orders and reads existing cache entries through a
read-only SQLite connection. It never populates the cache, fits a head, or scores
validation/test pairs. Numerical cache comparisons allow 1e-5 absolute/relative
error because original extraction may have used a different GPU batch shape.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from baseline.run_baseline import sha256
from scorer.data import backbone_features, fixed_orders, load_dataset
from scorer.engineered_features import CHANNELS, FrozenEngineeredFeatures
from scorer.predictor import VOCABULARY, load_backbone, weight_digest
from scorer.train_family_heads import write_json

ROOT = Path(__file__).resolve().parents[2]


def compare(observed, expected, label, tolerance=1e-5):
    if observed.shape != expected.shape or not bool(torch.isfinite(observed).all()):
        raise ValueError("Nonfinite or incorrectly shaped parity output: " + label)
    maximum = float((observed - expected).abs().max())
    okay = bool(torch.allclose(observed, expected, rtol=tolerance, atol=tolerance))
    if not okay:
        raise ValueError(f"{label} parity failed: maximum absolute error {maximum}")
    return {"maximum_absolute_error": maximum, "allclose": okay,
            "atol": tolerance, "rtol": tolerance}


def expected_block(logp, tokens):
    placed = logp.gather(-1, tokens.unsqueeze(-1))
    return torch.cat((logp, placed, -(logp.exp() * logp).sum(-1, keepdim=True),
                      placed - logp.max(-1, keepdim=True).values), -1)


def cache_key(features, sequence, order):
    # The exact FeatureCache key; replicate only the serialization so this check
    # can prove a read-only hit rather than silently extracting a missing entry.
    digest = hashlib.sha256()
    for name, tensor in sorted(features.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    prefix = digest.hexdigest() + "|" + json.dumps(order)
    return hashlib.sha256((prefix + "|" + sequence).encode()).hexdigest()


def read_cached(db, features, sequence, order, device):
    key = cache_key(features, sequence, order)
    row = db.execute("SELECT length,width,vectors,mask,digest FROM features WHERE key=?", (key,)).fetchone()
    if row is None:
        raise ValueError("Expected existing cache entry is missing: " + key)
    length, width, vectors, mask, digest = row
    if length != len(sequence) or width != 149 or hashlib.sha256(vectors + mask).hexdigest() != digest:
        raise ValueError("Cached entry shape/checksum mismatch")
    return (torch.frombuffer(bytearray(vectors), dtype=torch.float32).reshape(length, width).to(device),
            torch.frombuffer(bytearray(mask), dtype=torch.float32).to(device),
            {"key": key, "entry_sha256": digest})


@torch.no_grad()
def run(config_path, output_path, pair_id=None):
    plan = json.loads(config_path.read_text())
    device = plan["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_path = (ROOT / plan["data"]).resolve()
    _, parents, rows = load_dataset(data_path)
    candidates = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["pair_id"])
    if pair_id is None:
        pair = candidates[0]
    else:
        pair = next((r for r in candidates if r["pair_id"] == pair_id), None)
        if pair is None:
            raise ValueError("Requested pair is absent from the TRAIN partition")
    if parents[pair["parent_id"]]["split"] != "train":
        raise ValueError("Parent must belong to TRAIN")
    checkpoint = (ROOT / plan["checkpoint"]).resolve()
    mpnn = (ROOT / plan["mpnn_dir"]).resolve()
    extractor, _ = load_backbone(mpnn, checkpoint, device)
    before = weight_digest(extractor.model)
    source = mpnn / "protein_mpnn_utils.py"
    identity = dict(weights=before, checkpoint=sha256(checkpoint), source=sha256(source),
                    device=device, coordinate_noise=0,
                    features="final_decoder_plus_actual_identity_float32")
    metadata = {"format": 1, "identity": identity, "vocabulary": VOCABULARY,
                "width": 149, "torch": str(torch.__version__)}
    namespace = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    directory = (ROOT / plan["cache_dir"] / namespace).resolve()
    metadata_path = directory / "metadata.json"
    if json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Existing feature-cache metadata differs")
    database_path = directory / "features.sqlite"
    features = backbone_features(parents[pair["parent_id"]], device)
    sequences = [pair["reference_sequence"], pair["variant_sequence"]]
    tokens = torch.tensor([[VOCABULARY.index(a) for a in s] for s in sequences], device=device)
    orders = fixed_orders(len(sequences[0]), plan["orders"], plan["order_seed"], pair["parent_id"])
    if len(orders) != 8:
        raise ValueError("This evidence requires all eight historical decoding orders")
    augmentation = FrozenEngineeredFeatures(extractor.model.W_out).to(device)
    records = []
    db = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    try:
        for index, order in enumerate(orders):
            seen = []
            hook = extractor.model.register_forward_hook(lambda _m, _a, output: seen.append(output.detach().clone()))
            try:
                vectors, mask = extractor(features, sequences, order)
            finally:
                hook.remove()
            if len(seen) != 1:
                raise ValueError("Expected one upstream ProteinMPNN forward output")
            expected = expected_block(seen[0], tokens)
            actual = augmentation(vectors, mask)
            direct = {
                "unchanged_149": compare(actual[..., :149], vectors, "original channels", 0.),
                "log_probabilities_21": compare(actual[..., 149:170], seen[0], "upstream log probabilities", 1e-6),
                "log_probability_placed": compare(actual[..., 170:171], expected[..., 21:22], "placed log probability", 1e-6),
                "entropy": compare(actual[..., 171:172], expected[..., 22:23], "entropy", 1e-6),
                "placed_minus_best_margin": compare(actual[..., 172:173], expected[..., 23:24], "margin", 1e-6),
            }
            loaded = [read_cached(db, features, sequence, order, device) for sequence in sequences]
            cached_vectors = torch.stack([item[0] for item in loaded])
            cached_masks = torch.stack([item[1] for item in loaded])
            if not torch.equal(cached_masks, mask):
                raise ValueError("Cached/direct residue masks disagree")
            cached_actual = augmentation(cached_vectors, cached_masks)
            cached = {
                "decoder_states_128": compare(cached_vectors[..., :128], vectors[..., :128], "cached decoder states"),
                "identities_21": compare(cached_vectors[..., 128:], vectors[..., 128:], "cached identities", 0.),
                "log_probabilities_21": compare(cached_actual[..., 149:170], expected[..., :21], "cached log probabilities"),
                "log_probability_placed": compare(cached_actual[..., 170:171], expected[..., 21:22], "cached placed log probability"),
                "entropy": compare(cached_actual[..., 171:172], expected[..., 22:23], "cached entropy"),
                "placed_minus_best_margin": compare(cached_actual[..., 172:173], expected[..., 23:24], "cached margin"),
            }
            records.append({"order_index": index, "order": order,
                            "direct_upstream": direct, "existing_cache": cached,
                            "cache_entries": [item[2] for item in loaded]})
    finally:
        db.close()
    if weight_digest(extractor.model) != before:
        raise ValueError("Frozen backbone changed during parity verification")
    evidence = {
        "schema_version": 1, "status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "All 24 raw engineered channels, two endpoints of one training pair, all eight historical orders; no training or held-out inference",
        "pair_id": pair["pair_id"], "parent_id": pair["parent_id"], "partition": "train",
        "length": len(sequences[0]), "endpoint_sequence_sha256": [hashlib.sha256(s.encode()).hexdigest() for s in sequences],
        "input_width": 173, "channels": CHANNELS, "vocabulary": VOCABULARY,
        "normalization": "none", "order_generator": "stability_orders_v1", "order_seed": plan["order_seed"],
        "orders": records, "device": device, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "backbone_weight_digest_before": before, "backbone_unchanged": True,
        "cache": {"path": str(database_path), "mode": "read-only; no missing-entry extraction", "namespace": namespace,
                  "metadata_sha256": sha256(metadata_path), "entries_checked": len(records) * 2},
        "sources": {str(path): sha256(path) for path in (
            config_path.resolve(), data_path, checkpoint, source, Path(__file__).resolve(),
            ROOT / "Code/scorer/engineered_features.py", ROOT / "Code/scorer/predictor.py",
            ROOT / "Code/scorer/cache.py", ROOT / "Code/scorer/data.py")},
    }
    if output_path.exists():
        raise ValueError("Evidence output already exists; choose a fresh output")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, evidence)
    print(json.dumps({"status": "passed", "output": str(output_path), "training_pair": pair["pair_id"],
                      "orders": len(records), "cache_entries_checked": len(records) * 2,
                      "maximum_direct_error": max(r["maximum_absolute_error"] for item in records for r in item["direct_upstream"].values()),
                      "maximum_cached_error": max(r["maximum_absolute_error"] for item in records for r in item["existing_cache"].values())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "Code/scorer/run_swap173.json")
    parser.add_argument("--output", type=Path, default=ROOT / "Results/swap173-20261201/feature_parity.json")
    parser.add_argument("--pair-id")
    args = parser.parse_args()
    run(args.config, args.output, args.pair_id)


if __name__ == "__main__":
    main()
