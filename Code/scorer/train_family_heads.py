"""Matched MSE training for family-separated swap and mixed heads.

Run check/precache/train/evaluate --config CONFIG. Test inference is a separate
action and requires every prespecified model/seed to have completed training.
"""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn.utils.rnn import pad_sequence
from baseline.run_baseline import sha256
from scorer.cache import FeatureCache, precache
from scorer.data import load_dataset, backbone_features, fixed_orders
from scorer.predictor import StabilityHead, load_backbone, weight_digest
from scorer.train import metrics

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(seeds=[137, 271, 409], order_seed=137, orders=8,
                maximum_epochs=100, patience=8, min_delta=0.001,
                batch_size=64, feature_batch_size=32, hidden_width=64,
                lr=0.001, weight_decay=0.01, device="cuda", threads=8,
                feature_memory_gib=4, feature_store_device="cpu")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint(path, value):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def fingerprint(rows):
    fields = ("pair_id", "parent_id", "reference_sequence", "variant_sequence", "target", "is_swap")
    values = sorted(tuple(row[k] for k in fields) for row in rows)
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def validate_datasets(datasets):
    """Cross-check both manifests, not just their individual loader checks."""
    if set(datasets) != {"swap", "mixed"}:
        raise ValueError("Exactly swap and mixed datasets are required")
    counts, parents, sequences, groups = [], {}, {}, {}
    for name, data in datasets.items():
        partitions = data["partitions"]
        if any(not partitions[s] for s in ("train", "validation", "test")):
            raise ValueError("Every partition must be nonempty")
        counts.append(len(partitions["train"]))
        if name == "swap" and not all(p["is_swap"] for rows in partitions.values() for p in rows):
            raise ValueError("Swap dataset contains a composition-changing pair")
        for pid, parent in data["parents"].items():
            identity = tuple(parent[k] for k in ("reference_sequence", "pdb_sha256", "chain", "split", "homology_group"))
            if pid in parents and parents[pid] != identity:
                raise ValueError("Parent identity/split differs across manifests")
            parents[pid] = identity
            group, split = parent["homology_group"], parent["split"]
            if group in groups and groups[group] != split:
                raise ValueError("Family crosses manifests/partitions")
            groups[group] = split
            seq = parent["reference_sequence"]
            if seq in sequences and sequences[seq] != split:
                raise ValueError("Identical reference crosses manifests/partitions")
            sequences[seq] = split
        for split, rows in partitions.items():
            for row in rows:
                for field in ("reference_sequence", "variant_sequence"):
                    seq = row[field]
                    if seq in sequences and sequences[seq] != split:
                        raise ValueError("Identical sequence crosses manifests/partitions")
                    sequences[seq] = split
    if counts[0] != counts[1]:
        raise ValueError("Training pair counts must match")
    if set(datasets["swap"]["parents"]) != set(datasets["mixed"]["parents"]):
        raise ValueError("Both datasets must use the identical parent cohort")
    for split in ("validation", "test"):
        left, right = (datasets[k]["partitions"][split] for k in ("swap", "mixed"))
        if not all(p["is_swap"] for p in left + right) or fingerprint(left) != fingerprint(right):
            raise ValueError("Held-out swap pairs/labels must match exactly")


class EarlyStopping:
    def __init__(self, patience, min_delta):
        if patience < 1 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid stopping parameters")
        self.patience, self.min_delta = patience, min_delta
        self.best, self.reference = float("inf"), float("inf")
        self.best_epoch, self.stale = None, 0

    def update(self, value, epoch):
        if not math.isfinite(value):
            raise ValueError("Nonfinite validation MAE")
        improved = value < self.best
        if improved:
            self.best, self.best_epoch = value, epoch
        if value < self.reference - self.min_delta:
            self.reference, self.stale = value, 0
        else:
            self.stale += 1
        return improved, self.stale >= self.patience


class MemoryFeatureBank:
    """Bounded LRU over verified disk features, with batched head execution.

    The key includes parent and fixed order; a single bank belongs to one
    immutable set of parents/orders/checkpoint. No cross-run implicit reuse.
    """
    def __init__(self, cache, parents, orders, device, memory_gib=4, store_device="cpu"):
        self.cache, self.parents, self.orders, self.device = cache, parents, orders, device
        self.store_device = store_device
        self.maximum_bytes = int(memory_gib * 1024 ** 3)
        self.entries, self.features = OrderedDict(), {}
        self.used_bytes = 0

    def _remember(self, key, value):
        size = sum(t.numel() * t.element_size() for t in value)
        if size > self.maximum_bytes:
            return
        while self.entries and self.used_bytes + size > self.maximum_bytes:
            _, old = self.entries.popitem(last=False)
            self.used_bytes -= sum(t.numel() * t.element_size() for t in old)
        self.entries[key] = value
        self.used_bytes += size

    def get_many(self, pid, sequences, index):
        found, missing = {}, []
        for sequence in dict.fromkeys(sequences):
            key = (pid, sequence, index)
            if key in self.entries:
                self.entries.move_to_end(key)
                found[sequence] = self.entries[key]
            else:
                missing.append(sequence)
        if missing:
            if pid not in self.features:
                self.features[pid] = backbone_features(self.parents[pid], self.device)
            values = self.cache.get_many(self.features[pid], missing, self.orders[pid][index])
            for sequence, value in zip(missing, values):
                value = tuple(t.to(self.store_device) for t in value)
                found[sequence] = value
                self._remember((pid, sequence, index), value)
        return [found[s] for s in sequences]

    def predict(self, head, pairs, indices):
        groups = defaultdict(list)
        for i, (pair, index) in enumerate(zip(pairs, indices)):
            groups[(pair["parent_id"], index)].append(i)
        references, variants = [None] * len(pairs), [None] * len(pairs)
        for (pid, index), positions in groups.items():
            sequences = [pairs[i][field] for i in positions for field in ("reference_sequence", "variant_sequence")]
            values = self.get_many(pid, sequences, index)
            for offset, i in enumerate(positions):
                references[i], variants[i] = values[2 * offset:2 * offset + 2]
        values = references + variants
        vectors = pad_sequence([v[0] for v in values], batch_first=True).to(self.device)
        masks = pad_sequence([v[1] for v in values], batch_first=True).to(self.device)
        scores = head(vectors, masks)
        return scores[len(pairs):] - scores[:len(pairs)]


def evaluate_head(head, rows, backend, order_count, batch_size):
    head.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            values = torch.stack([backend.predict(head, batch, [i] * len(batch))
                                  for i in range(order_count)]).mean(0).cpu().tolist()
            for row, value in zip(batch, values):
                if not math.isfinite(value):
                    raise ValueError("Nonfinite held-out prediction")
                predictions.append({k: row[k] for k in ("pair_id", "parent_id", "target", "is_swap")} | {"prediction": value})
    return {"all": metrics(predictions), "predictions": predictions}


def assert_frozen(extractor):
    if extractor.training or any(p.requires_grad or p.grad is not None for p in extractor.parameters()):
        raise RuntimeError("Frozen extractor invariant failed")


def fit_one(plan, name, seed, dataset, extractor, backend, signature, output,
            resume=False, epoch_callback=None):
    """Train one seed; optional callback is only an interruption test hook."""
    if (output / "complete.json").exists():
        verify_complete(output, signature)
        return
    if output.exists() and not resume:
        raise ValueError("Incomplete output exists; pass --resume to restore optimizer/RNG state")
    if output.exists() and not (output / "last.pt").exists():
        raise ValueError("Incomplete output has no resumable last.pt; use a fresh output")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    head = StabilityHead(extractor.width, plan["hidden_width"]).to(plan["device"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    stopper = EarlyStopping(plan["patience"], plan["min_delta"])
    before = weight_digest(extractor.model)
    config = dict(plan, model=name, seed=seed, input_width=extractor.width,
                  vocabulary={aa: i for i, aa in enumerate(extractor.vocabulary)},
                  checkpoint_sha256=signature["checkpoint_sha256"],
                  dataset_sha256=signature["datasets"][name], orders=backend.orders,
                  order_count=plan["orders"], loss="MSE", optimizer="AdamW",
                  units="kcal/mol", sign_convention="positive_destabilizing",
                  prediction="variant_score_minus_reference_score", test_used_for_selection=False,
                  backbone_digest_before=before)
    history, best_state, best_validation, gradient_seen, epoch = [], None, None, False, 0
    if (output / "last.pt").exists():
        state = torch.load(output / "last.pt", map_location=plan["device"], weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume plan/data/code signature differs")
        head.load_state_dict(state["head_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        stopper.__dict__.update(state["stopping"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        history, best_state, best_validation = state["history"], state["best_state"], state["best_validation"]
        gradient_seen, epoch = state["gradient_seen"], state["epoch"]
    else:
        write_json(output / "signature.json", signature)
        write_json(output / "splits.json", {"homology": dataset["raw"]["homology"],
                   "parents": dataset["raw"]["parents"],
                   "pairs": [{k: p[k] for k in ("pair_id", "parent_id", "split")}
                             for rows in dataset["partitions"].values() for p in rows]})
    assert_frozen(extractor)
    while epoch < plan["maximum_epochs"] and stopper.stale < plan["patience"]:
        epoch += 1
        started = time.monotonic()
        head.train()
        training = list(dataset["partitions"]["train"])
        rng.shuffle(training)
        total = 0.
        for start in range(0, len(training), plan["batch_size"]):
            batch = training[start:start + plan["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            indices = [rng.randrange(plan["orders"]) for _ in batch]
            prediction = backend.predict(head, batch, indices)
            target = torch.tensor([p["target"] for p in batch], dtype=prediction.dtype, device=plan["device"])
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            assert_frozen(extractor)
            gradients = [p.grad for p in head.parameters() if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in gradients):
                raise RuntimeError("Nonfinite head gradients")
            if not gradient_seen:
                gradient_seen = any(bool(torch.count_nonzero(g)) for g in gradients)
            optimizer.step()
            total += loss.item() * len(batch)
        validation = evaluate_head(head, dataset["partitions"]["validation"], backend,
                                   plan["orders"], plan["batch_size"])
        improved, stopped = stopper.update(validation["all"]["mae"], epoch)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_validation = validation
        history.append(dict(epoch=epoch, train_mse=total / len(training),
                            validation_mae=validation["all"]["mae"], stale_epochs=stopper.stale,
                            seconds=time.monotonic() - started))
        state = dict(signature=signature, epoch=epoch, head_state_dict=head.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(), stopping=stopper.__dict__,
                     python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     history=history, best_state=best_state, best_validation=best_validation,
                     gradient_seen=gradient_seen)
        save_checkpoint(output / "last.pt", state)
        write_json(output / "history.json", history)
        config.update(best_epoch=stopper.best_epoch, best_validation_mae=stopper.best,
                      epochs_run=epoch, early_stopped=stopped)
        save_checkpoint(output / "head.pt", {"head_state_dict": best_state, "config": config})
        print(json.dumps(dict(model=name, seed=seed, **history[-1])), flush=True)
        if epoch_callback:
            epoch_callback(epoch)
    after = weight_digest(extractor.model)
    if before != after or not gradient_seen:
        raise RuntimeError("Frozen weights/head gradients verification failed")
    config.update(best_epoch=stopper.best_epoch, best_validation_mae=stopper.best,
                  epochs_run=epoch, early_stopped=stopper.stale >= plan["patience"],
                  backbone_digest_after=after, head_nonzero_gradient_verified=gradient_seen)
    save_checkpoint(output / "head.pt", {"head_state_dict": best_state, "config": config})
    write_json(output / "history.json", history)
    write_json(output / "config.json", config)
    write_json(output / "validation_metrics.json", best_validation)
    write_json(output / "complete.json", dict(signature=signature, best_epoch=stopper.best_epoch,
               best_validation_mae=stopper.best, epochs_run=epoch, head_sha256=sha256(output / "head.pt")))


def verify_complete(output, signature):
    if not (output / "complete.json").exists():
        raise ValueError("Every prespecified model/seed must complete before test evaluation")
    result = json.loads((output / "complete.json").read_text())
    if result["signature"] != signature or result["head_sha256"] != sha256(output / "head.pt"):
        raise ValueError("Completed run plan/data/code/checkpoint changed")
    return result


def load_plan(path):
    supplied = json.loads(path.read_text(encoding="utf-8-sig"))
    plan = {**DEFAULTS, **supplied}
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Unique prespecified seeds required")
    if any(not isinstance(plan[k], int) or plan[k] < 1 for k in
           ("orders", "maximum_epochs", "patience", "batch_size", "feature_batch_size", "hidden_width", "threads")):
        raise ValueError("Positive integer experiment sizes required")
    if any(not math.isfinite(plan[k]) for k in ("lr", "weight_decay", "feature_memory_gib")) or \
            plan["lr"] <= 0 or plan["weight_decay"] < 0 or plan["feature_memory_gib"] < 0:
        raise ValueError("Invalid optimizer/cache parameters")
    EarlyStopping(plan["patience"], plan["min_delta"])
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "precache", "train", "evaluate"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.config)
    datasets = {}
    for name, relative in plan["datasets"].items():
        path = ROOT / relative
        raw, parents, pairs = load_dataset(path)
        datasets[name] = dict(path=path, raw=raw, parents=parents,
                              partitions={s: [p for p in pairs if p["split"] == s]
                                          for s in ("train", "validation", "test")})
    validate_datasets(datasets)
    signature = dict(plan=plan, datasets={k: sha256(v["path"]) for k, v in datasets.items()},
                     checkpoint_sha256=sha256(ROOT / plan["checkpoint"]),
                     proteinmpnn_source_sha256=sha256(ROOT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                     code={p: sha256(Path(__file__).parent / p) for p in
                           ("train_family_heads.py", "cache.py", "data.py", "predictor.py", "train.py")},
                     torch=str(torch.__version__), cuda=torch.version.cuda)
    if args.action == "check":
        print(json.dumps(dict(partitions={k: {s: len(r) for s, r in v["partitions"].items()}
                                          for k, v in datasets.items()}, signature=signature,
                              no_training_started=True), indent=2))
        return
    output = ROOT / plan["output"]
    if args.action == "evaluate":
        for name in datasets:
            for seed in plan["seeds"]:
                verify_complete(output / name / f"seed-{seed}", signature)
        if (output / "test_results.json").exists():
            raise ValueError("Test evaluation already completed; read test_results.json")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor, _ = load_backbone(ROOT / plan["mpnn_dir"], ROOT / plan["checkpoint"], plan["device"])
    before = weight_digest(extractor.model)
    parents = {pid: parent for dataset in datasets.values() for pid, parent in dataset["parents"].items()}
    orders = {pid: fixed_orders(len(p["reference_sequence"]), plan["orders"], plan["order_seed"], pid)
              for pid, p in parents.items()}
    identity = dict(weights=before, checkpoint=signature["checkpoint_sha256"],
                    source=signature["proteinmpnn_source_sha256"], device=plan["device"],
                    coordinate_noise=0, features="final_decoder_plus_actual_identity_float32")
    cache = FeatureCache(ROOT / plan["cache_dir"], extractor, identity,
                         feature_batch_size=plan["feature_batch_size"], memory_entries=0)
    backend = MemoryFeatureBank(cache, parents, orders, plan["device"],
                                plan["feature_memory_gib"], plan["feature_store_device"])
    try:
        if args.action == "precache":
            pairs = {p["pair_id"]: p for d in datasets.values() for s in ("train", "validation")
                     for p in d["partitions"][s]}
            precache(cache, parents, list(pairs.values()), orders, plan["device"])
        elif args.action == "train":
            for name, dataset in datasets.items():
                for seed in plan["seeds"]:
                    fit_one(plan, name, seed, dataset, extractor, backend, signature,
                            output / name / f"seed-{seed}", resume=args.resume)
            summary = {name: [verify_complete(output / name / f"seed-{seed}", signature)
                              for seed in plan["seeds"]] for name in datasets}
            write_json(output / "training_complete.json", dict(signature=signature, runs=summary))
        else:
            results = {}
            for name, dataset in datasets.items():
                results[name] = []
                for seed in plan["seeds"]:
                    run = output / name / f"seed-{seed}"
                    bundle = torch.load(run / "head.pt", map_location=plan["device"], weights_only=True)
                    head = StabilityHead(extractor.width, plan["hidden_width"]).to(plan["device"])
                    head.load_state_dict(bundle["head_state_dict"])
                    destination = run / "test_metrics.json"
                    if destination.exists():
                        result = json.loads(destination.read_text())
                        if result["signature"] != signature or result["head_sha256"] != sha256(run / "head.pt"):
                            raise ValueError("Existing partial test results differ")
                    else:
                        result = evaluate_head(head, dataset["partitions"]["test"], backend,
                                               plan["orders"], plan["batch_size"])
                        result.update(signature=signature, head_sha256=sha256(run / "head.pt"), seed=seed)
                        write_json(destination, result)
                    results[name].append(dict(seed=seed, **result["all"]))
            summary = {name: dict(mae_mean=statistics.mean(r["mae"] for r in rows),
                       mae_sd=statistics.stdev(r["mae"] for r in rows) if len(rows) > 1 else None,
                       seeds=rows) for name, rows in results.items()}
            write_json(output / "test_results.json", dict(signature=signature, results=summary,
                       selection="Each seed's best shared-swap validation MAE; no test-based seed selection"))
            print(json.dumps(summary, indent=2))
        if weight_digest(extractor.model) != before:
            raise RuntimeError("Backbone changed")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
