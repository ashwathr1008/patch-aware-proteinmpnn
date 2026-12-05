"""Validation-only, fixed-duration continuation of the six archived MSE fits.

Original files are immutable. Resume epoch-nine AdamW and RNG state into a new
directory, train through epoch thirty without early stopping, retain the best
validation checkpoint across all thirty epochs, and never score test data.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from baseline.run_baseline import sha256
from scorer.cache import FeatureCache
from scorer.data import load_dataset, fixed_orders
from scorer.predictor import StabilityHead, load_backbone, weight_digest
from scorer.train_family_heads import (MemoryFeatureBank, EarlyStopping, assert_frozen,
    evaluate_head, save_checkpoint, validate_datasets, write_json)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("complete.json", "signature.json", "config.json", "history.json",
                "last.pt", "head.pt", "validation_metrics.json")
REGISTRY = [(name, seed) for name in ("swap", "mixed") for seed in (137, 271, 409)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_plan(path):
    plan = read_json(path)
    if set(plan) != {"source_root", "source_output", "output", "protocol", "source_epoch", "target_epoch"}:
        raise ValueError("Unexpected continuation configuration fields")
    if plan["source_epoch"] != 9 or plan["target_epoch"] != 30:
        raise ValueError("This experiment is fixed at original epoch nine through epoch thirty")
    original = (ROOT / plan["source_root"]).resolve()
    source = (original / plan["source_output"]).resolve()
    output = (ROOT / plan["output"]).resolve()
    if not source.is_relative_to(original) or not output.is_relative_to((ROOT / "Results").resolve()):
        raise ValueError("Source/output outside the declared experiment directories")
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Continuation output must be separate from original artifacts")
    return plan


def state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(state_equal(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(state_equal(a, b) for a, b in zip(left, right))
    return left == right


def validate_prefix(state, history, epoch, count, batch_size, seed, orders):
    if state["epoch"] != epoch or state["history"] != history or [r["epoch"] for r in history] != list(range(1, epoch + 1)):
        raise ValueError("Original checkpoint/history prefix differs")
    if not all(math.isfinite(r[k]) for r in history for k in ("train_mse", "validation_mae")):
        raise ValueError("Original history contains nonfinite metrics")
    best = min(history, key=lambda r: r["validation_mae"])
    if state["stopping"]["best_epoch"] != best["epoch"] or state["stopping"]["best"] != best["validation_mae"]:
        raise ValueError("Original selected validation checkpoint differs")
    expected_steps = math.ceil(count / batch_size) * epoch
    steps = {int(v["step"].item()) for v in state["optimizer_state_dict"]["state"].values()}
    if steps != {expected_steps} or not state["gradient_seen"]:
        raise ValueError("Original optimizer update/gradient evidence differs")
    rng = random.Random(seed)
    for _ in range(epoch):
        rows = list(range(count))
        rng.shuffle(rows)
        for _ in rows:
            rng.randrange(orders)
    if rng.getstate() != state["python_rng"]:
        raise ValueError("Original pair/order sampling RNG differs")
    return expected_steps


def verify_evidence(directory, hashes):
    for filename, digest in hashes.items():
        if filename not in SOURCE_FILES or sha256(directory / filename) != digest:
            raise ValueError("Original source evidence changed: " + filename)


def prepare(plan):
    original = (ROOT / plan["source_root"]).resolve()
    source = original / plan["source_output"]
    first = read_json(source / "swap/seed-137/complete.json")["signature"]
    settings = first["plan"]
    if settings["seeds"] != [137, 271, 409] or settings["device"] != "cuda":
        raise ValueError("Original six-seed/CUDA protocol differs")
    if first["torch"] != str(torch.__version__) or first["cuda"] != torch.version.cuda:
        raise ValueError("Exact original Torch/CUDA versions required")
    for filename, digest in first["code"].items():
        if sha256(original / "Code/scorer" / filename) != digest or sha256(ROOT / "Code/scorer" / filename) != digest:
            raise ValueError("Archived/current dependency code differs: " + filename)
    if sha256(original / settings["checkpoint"]) != first["checkpoint_sha256"] or \
       sha256(original / settings["mpnn_dir"] / "protein_mpnn_utils.py") != first["proteinmpnn_source_sha256"]:
        raise ValueError("Frozen ProteinMPNN checkpoint/source differs")
    datasets = {}
    for name, relative in settings["datasets"].items():
        path = original / relative
        if sha256(path) != first["datasets"][name]:
            raise ValueError("Original cohort manifest changed")
        raw, parents, pairs = load_dataset(path)
        datasets[name] = dict(raw=raw, parents=parents, partitions={s: [p for p in pairs if p["split"] == s]
                                                                 for s in ("train", "validation", "test")})
    validate_datasets(datasets)
    orders = {pid: fixed_orders(len(p["reference_sequence"]), settings["orders"], settings["order_seed"], pid)
              for pid, p in datasets["swap"]["parents"].items()}
    evidence = {}
    for name, seed in REGISTRY:
        directory = source / name / f"seed-{seed}"
        complete, config, history, validation = (read_json(directory / f) for f in
                                                ("complete.json", "config.json", "history.json", "validation_metrics.json"))
        state = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        head = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)
        if complete["signature"] != first or state["signature"] != first or read_json(directory / "signature.json") != first:
            raise ValueError("Original run signature differs")
        if sha256(directory / "head.pt") != complete["head_sha256"] or not state_equal(head["head_state_dict"], state["best_state"]):
            raise ValueError("Original selected head bytes/state differs")
        if head["config"] != config or config["model"] != name or config["seed"] != seed or config["orders"] != orders:
            raise ValueError("Original model/seed/order configuration differs")
        for key, value in settings.items():
            if key != "orders" and config[key] != value:
                raise ValueError("Original training setting differs: " + key)
        if config["order_count"] != settings["orders"] or config["epochs_run"] != plan["source_epoch"]:
            raise ValueError("Original order count or completed epoch differs")
        rows = datasets[name]["partitions"]
        updates = validate_prefix(state, history, plan["source_epoch"], len(rows["train"]), settings["batch_size"], seed, settings["orders"])
        best = min(history, key=lambda r: r["validation_mae"])
        if any(obj["best_epoch"] != best["epoch"] or obj["best_validation_mae"] != best["validation_mae"] for obj in (config, complete)):
            raise ValueError("Original best-validation metadata differs")
        if validation != state["best_validation"] or validation["all"]["mae"] != best["validation_mae"]:
            raise ValueError("Original best-validation predictions differ")
        truth = {p["pair_id"]: p for p in rows["validation"]}
        if len(validation["predictions"]) != len(truth) or {p["pair_id"] for p in validation["predictions"]} != set(truth):
            raise ValueError("Original validation coverage differs")
        for p in validation["predictions"]:
            if any(p[k] != truth[p["pair_id"]][k] for k in ("parent_id", "target", "is_swap")) or not math.isfinite(p["prediction"]):
                raise ValueError("Original validation identity/target/prediction differs")
        mae = sum(abs(p["prediction"] - p["target"]) for p in validation["predictions"]) / len(truth)
        if not math.isclose(mae, best["validation_mae"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Original validation MAE does not reproduce")
        if state["cuda_rng"] is None or config["backbone_digest_before"] != config["backbone_digest_after"]:
            raise ValueError("Original CUDA RNG or frozen backbone evidence missing")
        evidence[f"{name}/seed-{seed}"] = dict(files={f: sha256(directory / f) for f in SOURCE_FILES},
            original_updates=updates, train_count=len(rows["train"]), validation_count=len(rows["validation"]))
    signature = dict(schema_version=1, plan=plan, original_signature=first, source_runs=evidence,
        code={"continue_family_heads.py": sha256(Path(__file__))}, protocol_sha256=sha256(ROOT / plan["protocol"]),
        tests_scored=False, stopping="fixed epoch thirty; validation checkpoint selection includes original prefix")
    return settings, datasets, orders, signature


class NoExtraction:
    def __init__(self, extractor):
        self.width = extractor.width
    def __call__(self, *_args):
        raise ValueError("Frozen feature missing: continuation cannot extract or mutate the original cache")


class ReadOnlyFeatureCache(FeatureCache):
    def __init__(self, root, extractor, identity, batch_size):
        metadata = dict(format=1, identity=identity, vocabulary=extractor.vocabulary,
                        width=extractor.width, torch=str(torch.__version__))
        namespace = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        directory = Path(root) / namespace
        if read_json(directory / "metadata.json") != metadata:
            raise ValueError("Original frozen cache metadata differs")
        self.path = directory / "features.sqlite"
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        self.extractor, self.feature_batch_size = NoExtraction(extractor), batch_size
        self.memory_entries, self.memory = 0, {}
        self.stats = dict(hits=0, misses=0, extractor_calls=0)


def verify_complete(output, signature):
    complete = read_json(output / "complete.json")
    if complete["signature"] != signature or complete["epochs_run"] != signature["plan"]["target_epoch"]:
        raise ValueError("Continuation completion signature/epoch differs")
    for filename, digest in complete["artifacts"].items():
        if sha256(output / filename) != digest:
            raise ValueError("Continuation artifact changed: " + filename)
    return complete


def continue_one(settings, plan, name, seed, dataset, extractor, bank, signature, source, output,
                 resume=False, epoch_callback=None):
    key = f"{name}/seed-{seed}"
    verify_evidence(source, signature["source_runs"][key]["files"])
    if (output / "complete.json").exists():
        verify_complete(output, signature)
        return
    if output.exists() and (not resume or not (output / "last.pt").exists()):
        raise ValueError("Incomplete continuation requires --resume and a saved last.pt")
    original_history = read_json(source / "history.json")
    config = read_json(source / "config.json")
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "last.pt" if (output / "last.pt").exists() else source / "last.pt"
    state = torch.load(state_path, map_location=settings["device"], weights_only=True)
    if state_path.parent == output and (state["signature"] != signature or state["model"] != name or state["seed"] != seed):
        raise ValueError("Continuation resume signature/model/seed differs")
    if state["history"][:plan["source_epoch"]] != original_history or not plan["source_epoch"] <= state["epoch"] <= plan["target_epoch"]:
        raise ValueError("Continuation modified original history prefix or epoch bounds")
    head = StabilityHead(extractor.width, settings["hidden_width"]).to(settings["device"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    head.load_state_dict(state["head_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    stopper = EarlyStopping(settings["patience"], settings["min_delta"])
    stopper.__dict__.update(state["stopping"])
    rng = random.Random()
    rng.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
    history, best_state, best_validation = copy.deepcopy(state["history"]), state["best_state"], state["best_validation"]
    gradient_seen, epoch = state["gradient_seen"], state["epoch"]
    before = weight_digest(extractor.model)
    if before != config["backbone_digest_after"] or bank.orders != config["orders"]:
        raise ValueError("Continuation backbone/order identity differs")
    config.update(continuation=plan, original_best_epoch=config["best_epoch"],
                  original_best_validation_mae=config["best_validation_mae"], early_stopping_enabled=False,
                  maximum_epochs=plan["target_epoch"], test_used_for_selection=False, output=plan["output"])
    write_json(output / "signature.json", signature)
    assert_frozen(extractor)
    while epoch < plan["target_epoch"]:
        epoch += 1
        started = time.monotonic()
        head.train()
        training = list(dataset["partitions"]["train"])
        rng.shuffle(training)
        total = 0.
        for start in range(0, len(training), settings["batch_size"]):
            batch = training[start:start + settings["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            indices = [rng.randrange(settings["orders"]) for _ in batch]
            prediction = bank.predict(head, batch, indices)
            target = torch.tensor([p["target"] for p in batch], dtype=prediction.dtype, device=settings["device"])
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
        validation = evaluate_head(head, dataset["partitions"]["validation"], bank, settings["orders"], settings["batch_size"])
        improved, _ = stopper.update(validation["all"]["mae"], epoch)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_validation = validation
        history.append(dict(epoch=epoch, train_mse=total / len(training), validation_mae=validation["all"]["mae"],
                            stale_epochs=stopper.stale, seconds=time.monotonic() - started))
        save_checkpoint(output / "last.pt", dict(signature=signature, model=name, seed=seed, epoch=epoch,
            head_state_dict=head.state_dict(), optimizer_state_dict=optimizer.state_dict(), stopping=stopper.__dict__,
            python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            history=history, best_state=best_state, best_validation=best_validation, gradient_seen=gradient_seen))
        config.update(best_epoch=stopper.best_epoch, best_validation_mae=stopper.best, epochs_run=epoch, early_stopped=False)
        save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
        write_json(output / "history.json", history)
        print(json.dumps(dict(model=name, seed=seed, **history[-1])), flush=True)
        if epoch_callback:
            epoch_callback(epoch)
    after = weight_digest(extractor.model)
    if before != after or not gradient_seen or history[:plan["source_epoch"]] != original_history:
        raise RuntimeError("Frozen weights/gradient/original history invariant failed")
    config.update(backbone_digest_after=after, head_nonzero_gradient_verified=gradient_seen)
    save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
    write_json(output / "config.json", config)
    write_json(output / "validation_metrics.json", best_validation)
    verify_evidence(source, signature["source_runs"][key]["files"])
    artifacts = {f: sha256(output / f) for f in ("signature.json", "last.pt", "head.pt", "history.json", "config.json", "validation_metrics.json")}
    write_json(output / "complete.json", dict(signature=signature, model=name, seed=seed, epochs_run=epoch,
        best_epoch=stopper.best_epoch, best_validation_mae=stopper.best, tests_scored=False,
        original_prefix_unchanged=True, original_updates=signature["source_runs"][key]["original_updates"],
        total_updates=math.ceil(len(dataset["partitions"]["train"]) / settings["batch_size"]) * epoch,
        artifacts=artifacts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.config)
    settings, datasets, orders, signature = prepare(plan)
    output = ROOT / plan["output"]
    original = (ROOT / plan["source_root"]).resolve()
    if args.action == "check":
        print(json.dumps(dict(registry=list(signature["source_runs"]), source_epoch=plan["source_epoch"], target_epoch=plan["target_epoch"],
            source_checks_passed=True, no_training_started=True, tests_scored=False,
            continuation_source_sha256=signature["code"]["continue_family_heads.py"], protocol_sha256=signature["protocol_sha256"]), indent=2))
        return
    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor, _ = load_backbone(original / settings["mpnn_dir"], original / settings["checkpoint"], settings["device"])
    old = signature["original_signature"]
    identity = dict(weights=weight_digest(extractor.model), checkpoint=old["checkpoint_sha256"],
        source=old["proteinmpnn_source_sha256"], device=settings["device"], coordinate_noise=0,
        features="final_decoder_plus_actual_identity_float32")
    cache = ReadOnlyFeatureCache(original / settings["cache_dir"], extractor, identity, settings["feature_batch_size"])
    bank = MemoryFeatureBank(cache, datasets["swap"]["parents"], orders, settings["device"],
                             settings["feature_memory_gib"], settings["feature_store_device"])
    try:
        for name, seed in REGISTRY:
            relative = Path(name) / f"seed-{seed}"
            continue_one(settings, plan, name, seed, datasets[name], extractor, bank, signature,
                         original / plan["source_output"] / relative, output / relative, args.resume)
    finally:
        cache.close()


if __name__ == "__main__":
    main()
