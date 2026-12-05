"""All-measured MSE locality extension, preserving six original whole-chain fits.

The original 40,492/1,500/1,500 cohorts, targets, sampler, orders and stopping
rule are unchanged. Six new local fits are selected with the six verified
whole-chain fits before the separate evaluate action reads test predictions.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from baseline.run_baseline import sha256
from scorer.cache import FeatureCache, cached_predictions, precache
from scorer.data import load_dataset, fixed_orders
from scorer.local_heads import HEADS, build_head, local_region
from scorer.predictor import load_backbone, StabilityHead, weight_digest
from scorer.train_family_heads import (MemoryFeatureBank, EarlyStopping, assert_frozen,
    evaluate_head as legacy_evaluate, save_checkpoint, write_json, validate_datasets)
from scorer.train_local_heads import LocalFeatureBank

ROOT = Path(__file__).resolve().parents[2]
MATCHED_SETTINGS = dict(seeds=[137, 271, 409], order_seed=137, orders=8,
    maximum_epochs=100, patience=8, min_delta=.001, batch_size=64, hidden_width=64,
    lr=.001, weight_decay=.01)
DEFAULTS = dict(MATCHED_SETTINGS, feature_batch_size=128, device="cuda", threads=8,
               feature_memory_gib=24, feature_store_device="cpu", attention_heads=4)
SOURCE_NAMES = ("train_family_heads.py", "cache.py", "data.py", "predictor.py", "train.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_plan(path):
    plan = {**DEFAULTS, **read_json(path)}
    for name, required in MATCHED_SETTINGS.items():
        if plan[name] != required:
            raise ValueError("Full extension must preserve original setting: " + name)
    for name in ("feature_batch_size", "threads", "attention_heads"):
        if not isinstance(plan[name], int) or plan[name] < 1:
            raise ValueError("Invalid execution setting")
    if not math.isfinite(plan["feature_memory_gib"]) or plan["feature_memory_gib"] < 0:
        raise ValueError("Invalid feature memory")
    return plan


def load_cohorts(plan):
    datasets = {}
    for condition, path in plan["datasets"].items():
        raw, parents, pairs = load_dataset(ROOT / path)
        for pair in pairs:
            parent = parents[pair["parent_id"]]
            if not parent.get("hssp_family"):
                raise ValueError("Original corrected HSSP family metadata required")
            # Ordinary mixed training mutations have no local-head use.
            if condition == "swap" or pair["split"] != "train":
                if not pair["is_swap"]:
                    raise ValueError("Original swap cohort must preserve composition")
                changed, region = local_region(parent["coordinates"], pair["reference_sequence"], pair["variant_sequence"])
            else:
                changed, region = [], []
            pair.update(family=parent["hssp_family"], component=parent["homology_group"],
                        region_indices=region, swapped_indices=changed, d=-pair["target"])
            pair["restores_wild_type"] = any(pair["reference_sequence"][i] == parent["reference_sequence"][i]
                or pair["variant_sequence"][i] == parent["reference_sequence"][i] for i in changed)
        datasets[condition] = dict(raw=raw, parents=parents, pairs=pairs,
            partitions={split: [p for p in pairs if p["split"] == split] for split in ("train", "validation", "test")})
    validate_datasets(datasets)
    for dataset in datasets.values():
        if {s: len(v) for s, v in dataset["partitions"].items()} != dict(train=40492, validation=1500, test=1500):
            raise ValueError("Expected the exact original full measured cohort counts")
        families = {}
        for parent in dataset["parents"].values():
            family, split = parent["hssp_family"], parent["split"]
            if families.setdefault(family, split) != split:
                raise ValueError("HSSP family crosses partitions")
    return datasets


def signature_for(plan):
    return dict(plan=plan, datasets={name: sha256(ROOT / path) for name, path in plan["datasets"].items()},
                checkpoint_sha256=sha256(ROOT / plan["checkpoint"]),
                source_sha256=sha256(ROOT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                protocol_sha256=sha256(ROOT / "Analysis/full_local_heads/protocol.json"),
                code={name: sha256(Path(__file__).parent / name) for name in
                      ("train_full_local_heads.py", "train_local_heads.py", "local_heads.py") + SOURCE_NAMES},
                torch=str(torch.__version__), cuda=torch.version.cuda,
                q_orientation="variant_minus_reference_stability", target="positive_destabilizing_kcal_per_mol")


def planned_runs(plan):
    return [(condition, head, seed) for condition in ("swap", "mixed")
            for head in (HEADS if condition == "swap" else HEADS[:1]) for seed in plan["seeds"]]


def run_path(output, condition, head, seed):
    return output / condition / "regression" / head / f"seed-{seed}"


class HeadBackend:
    def __init__(self, bank, head_name):
        self.bank, self.head_name, self.orders = bank, head_name, bank.orders

    def predict(self, head, pairs, indices):
        return self.bank.predict(head, pairs, indices, self.head_name)


def evaluate(head, rows, backend, order_count, batch_size):
    # Identical Vani evaluation arithmetic is retained for validation selection.
    result = legacy_evaluate(head, rows, backend, order_count, batch_size)
    lookup = {r["pair_id"]: r for r in rows}
    for row in result["predictions"]:
        original = lookup[row["pair_id"]]
        row.update({k: original[k] for k in ("family", "component", "region_indices", "swapped_indices", "restores_wild_type")})
        row.update(d=-row["target"], q=-row["prediction"])
    result["metrics"] = result.pop("all")
    return result


def verify_source(plan, condition, seed, signature, orders=None):
    source = ROOT / plan["reuse_root"] / condition / f"seed-{seed}"
    complete, config, history = (read_json(source / name) for name in ("complete.json", "config.json", "history.json"))
    if sha256(source / "head.pt") != complete["head_sha256"]:
        raise ValueError("Original checkpoint checksum mismatch")
    old_signature = complete["signature"]
    if old_signature["datasets"][condition] != signature["datasets"][condition] or config["dataset_sha256"] != signature["datasets"][condition]:
        raise ValueError("Original dataset differs; whole-chain reuse forbidden")
    if config["checkpoint_sha256"] != signature["checkpoint_sha256"] or old_signature["proteinmpnn_source_sha256"] != signature["source_sha256"]:
        raise ValueError("Original frozen model/source differs")
    if old_signature["torch"] != str(torch.__version__) or old_signature["cuda"] != torch.version.cuda:
        raise ValueError("Original execution library versions differ")
    for name in SOURCE_NAMES:
        if old_signature["code"][name] != sha256(Path(__file__).parent / name):
            raise ValueError("Original trainer dependency changed: " + name)
    for name, value in MATCHED_SETTINGS.items():
        if old_signature["plan"][name] != value:
            raise ValueError("Original training protocol differs: " + name)
    if config["seed"] != seed or config["model"] != condition or config["loss"] != "MSE" or config["optimizer"] != "AdamW":
        raise ValueError("Original fit identity/objective differs")
    if config["units"] != "kcal/mol" or config["sign_convention"] != "positive_destabilizing" or config["test_used_for_selection"] is not False:
        raise ValueError("Original target/selection convention differs")
    if config["backbone_digest_before"] != config["backbone_digest_after"] or not config["head_nonzero_gradient_verified"]:
        raise ValueError("Original frozen-weight or gradient evidence failed")
    if orders is not None and config["orders"] != orders:
        raise ValueError("Fixed orders differ from original fit")
    if [h["epoch"] for h in history] != list(range(1, complete["epochs_run"] + 1)):
        raise ValueError("Original history epochs invalid")
    best = min(history, key=lambda h: h["validation_mae"])
    if best["epoch"] != complete["best_epoch"] or best["validation_mae"] != complete["best_validation_mae"]:
        raise ValueError("Original checkpoint did not follow validation MAE")
    return source, complete, config, history


def verify_complete(path, signature, expected=None):
    if not (path / "complete.json").exists():
        raise ValueError("All six local fits and six verified reused fits must complete")
    record = read_json(path / "complete.json")
    if record["signature"] != signature or record["head_sha256"] != sha256(path / "head.pt") or \
            record["validation_sha256"] != sha256(path / "validation_metrics.json"):
        raise ValueError("Fit signature/checkpoint/validation changed")
    if expected is not None and tuple(record[k] for k in ("condition", "head", "seed")) != expected:
        raise ValueError("Fit identity differs")
    return record


def reuse_whole_chain(plan, condition, seed, dataset, extractor, bank, signature, output):
    if (output / "complete.json").exists():
        verify_complete(output, signature, (condition, "whole_chain_mean", seed))
        return
    if output.exists():
        raise ValueError("Incomplete reuse artifact; use a fresh output after reviewing it")
    source, complete, original_config, history = verify_source(plan, condition, seed, signature, bank.orders)
    bundle = torch.load(source / "head.pt", map_location=plan["device"], weights_only=True)
    if bundle["config"] != original_config:
        raise ValueError("Original checkpoint/config differ")
    head = build_head("whole_chain_mean", extractor.width, plan["hidden_width"]).to(plan["device"])
    head.load_state_dict(bundle["head_state_dict"])
    backend = HeadBackend(bank, "whole_chain_mean")
    # Exact same checkpoint, numerical old/new batching parity, training inputs only.
    sample = dataset["partitions"]["train"][:min(64, len(dataset["partitions"]["train"]))]
    indices = [i % plan["orders"] for i in range(len(sample))]
    with torch.no_grad():
        old = cached_predictions(bank.cache, head, dataset["parents"], sample, bank.orders, indices, plan["device"])
        new = backend.predict(head, sample, indices)
    error = float((old - new).abs().max())
    if not torch.allclose(old, new, atol=1e-6, rtol=1e-6):
        raise ValueError("Old/new full-chain feature/head predictions disagree")
    validation = evaluate(head, dataset["partitions"]["validation"], backend, plan["orders"], plan["batch_size"])
    old_validation = read_json(source / "validation_metrics.json")
    if not math.isclose(validation["metrics"]["mae"], complete["best_validation_mae"], abs_tol=1e-7, rel_tol=1e-7):
        raise ValueError("Original best validation MAE cannot be reproduced")
    by_id = {p["pair_id"]: p for p in old_validation["predictions"]}
    if set(by_id) != {p["pair_id"] for p in validation["predictions"]}:
        raise ValueError("Original validation pair IDs differ")
    validation_error = max(abs(p["prediction"] - by_id[p["pair_id"]]["prediction"]) for p in validation["predictions"])
    if validation_error > 1e-6:
        raise ValueError("Original validation predictions cannot be reproduced")
    output.mkdir(parents=True)
    for name in ("head.pt", "history.json", "config.json"):
        shutil.copyfile(source / name, output / name)
    checks = dict(source_run=str(source), source_complete_sha256=sha256(source / "complete.json"),
                  source_head_sha256=sha256(source / "head.pt"), source_config_sha256=sha256(source / "config.json"),
                  source_history_sha256=sha256(source / "history.json"),
                  source_validation_sha256=sha256(source / "validation_metrics.json"),
                  training_prediction_max_absolute_error=error, training_parity_atol=1e-6, training_parity_rtol=1e-6,
                  validation_prediction_max_absolute_error=validation_error, validation_atol=1e-6,
                  validation_mae_recomputed=validation["metrics"]["mae"],
                  dataset_and_source_and_checkpoint_and_orders_verified=True,
                  head_state_conversion="none; unchanged StabilityHead and exact copied checkpoint bytes",
                  test_predictions_read=False)
    write_json(output / "reuse_checks.json", checks)
    write_json(output / "validation_metrics.json", validation)
    write_json(output / "complete.json", dict(signature=signature, condition=condition, objective="regression",
               head="whole_chain_mean", seed=seed, reused=True, source_run=str(source), reuse_checks=checks,
               best_epoch=complete["best_epoch"], epochs_run=complete["epochs_run"],
               validation=validation["metrics"], head_sha256=sha256(output / "head.pt"),
               validation_sha256=sha256(output / "validation_metrics.json")))
    print(json.dumps(dict(reused=condition, seed=seed, validation_mae=validation["metrics"]["mae"], parity_error=error)), flush=True)


def fit_local(plan, head_name, seed, dataset, extractor, bank, signature, output, resume=False, epoch_callback=None):
    if (output / "complete.json").exists():
        verify_complete(output, signature, ("swap", head_name, seed))
        return
    if output.exists() and (not resume or not (output / "last.pt").exists()):
        raise ValueError("Incomplete run requires --resume and last.pt")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    head = build_head(head_name, extractor.width, plan["hidden_width"], plan["attention_heads"]).to(plan["device"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    stopper = EarlyStopping(plan["patience"], plan["min_delta"])
    backend = HeadBackend(bank, head_name)
    before = weight_digest(extractor.model)
    config = dict(plan, condition="swap", objective="regression", head=head_name, seed=seed,
                  input_width=extractor.width, vocabulary={aa: i for i, aa in enumerate(extractor.vocabulary)},
                  checkpoint_sha256=signature["checkpoint_sha256"], dataset_sha256=signature["datasets"]["swap"],
                  orders=bank.orders, order_count=plan["orders"], loss="MSE", optimizer="AdamW",
                  units="kcal/mol", sign_convention="positive_destabilizing", prediction="variant_score_minus_reference_score",
                  q_orientation="variant_minus_reference_stability", test_used_for_selection=False,
                  backbone_digest_before=before, parameters=sum(p.numel() for p in head.parameters()))
    history, best_state, best_validation, gradient_seen, epoch = [], None, None, False, 0
    if (output / "last.pt").exists():
        state = torch.load(output / "last.pt", map_location=plan["device"], weights_only=True)
        if state["signature"] != signature or state["head"] != head_name or state["seed"] != seed:
            raise ValueError("Resume signature/fit differs")
        head.load_state_dict(state["head_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        stopper.__dict__.update(state["stopping"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        history, best_state, best_validation = state["history"], state["best_state"], state["best_validation"]
        gradient_seen, epoch = state["gradient_seen"], state["epoch"]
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
                raise ValueError("Nonfinite head gradients")
            if not gradient_seen:
                gradient_seen = any(bool(torch.count_nonzero(g)) for g in gradients)
            optimizer.step()
            total += loss.item() * len(batch)
        validation = evaluate(head, dataset["partitions"]["validation"], backend, plan["orders"], plan["batch_size"])
        improved, stopped = stopper.update(validation["metrics"]["mae"], epoch)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_validation = validation
        history.append(dict(epoch=epoch, train_mse=total / len(training), validation_mae=validation["metrics"]["mae"],
                            stale_epochs=stopper.stale, seconds=time.monotonic() - started))
        save_checkpoint(output / "last.pt", dict(signature=signature, head=head_name, seed=seed, epoch=epoch,
            head_state_dict=head.state_dict(), optimizer_state_dict=optimizer.state_dict(), stopping=stopper.__dict__,
            python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            history=history, best_state=best_state, best_validation=best_validation, gradient_seen=gradient_seen))
        config.update(best_epoch=stopper.best_epoch, best_validation_mae=stopper.best, epochs_run=epoch, early_stopped=stopped)
        save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
        write_json(output / "history.json", history)
        print(json.dumps(dict(head=head_name, seed=seed, **history[-1])), flush=True)
        if epoch_callback:
            epoch_callback(epoch)
    after = weight_digest(extractor.model)
    if before != after or not gradient_seen:
        raise RuntimeError("Frozen weights/head gradients verification failed")
    config.update(best_epoch=stopper.best_epoch, best_validation_mae=stopper.best, epochs_run=epoch,
                  early_stopped=stopper.stale >= plan["patience"], backbone_digest_after=after,
                  head_nonzero_gradient_verified=gradient_seen)
    save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
    write_json(output / "config.json", config)
    write_json(output / "history.json", history)
    write_json(output / "validation_metrics.json", best_validation)
    write_json(output / "complete.json", dict(signature=signature, condition="swap", objective="regression", head=head_name,
               seed=seed, reused=False, best_epoch=stopper.best_epoch, epochs_run=epoch, validation=best_validation["metrics"],
               head_sha256=sha256(output / "head.pt"), validation_sha256=sha256(output / "validation_metrics.json")))


def select(plan, signature, output):
    runs = {}
    for condition, head, seed in planned_runs(plan):
        path = run_path(output, condition, head, seed)
        runs[str(path.relative_to(output)).replace("\\", "/")] = verify_complete(path, signature, (condition, head, seed))
    means = {head: statistics.mean(runs[f"swap/regression/{head}/seed-{s}"]["validation"]["mae"] for s in plan["seeds"])
             for head in HEADS}
    selection = dict(signature=signature, runs=runs, mean_validation=means,
                     selected=min(HEADS, key=lambda name: (means[name], HEADS.index(name))),
                     selection="Lowest mean validation MAE across seeds; ties whole/local/attention", test_opened=False)
    destination = output / "selection.json"
    if destination.exists() and read_json(destination) != selection:
        raise ValueError("Previously frozen validation selection differs")
    if not destination.exists():
        write_json(destination, selection)
    return selection


def convert_reused_test(rows, source_result):
    truth = {r["pair_id"]: r for r in rows}
    predictions = source_result["predictions"]
    if len(predictions) != len(truth) or {p["pair_id"] for p in predictions} != set(truth):
        raise ValueError("Original held-out pair coverage differs")
    converted = []
    for prediction in predictions:
        p = dict(prediction)
        original = truth[p["pair_id"]]
        if p["parent_id"] != original["parent_id"] or p["target"] != original["target"] or not math.isfinite(p["prediction"]):
            raise ValueError("Original held-out identity/target/prediction differs")
        p.update({k: original[k] for k in ("family", "component", "region_indices", "swapped_indices", "restores_wild_type")})
        p.update(d=-p["target"], q=-p["prediction"])
        converted.append(p)
    return dict(metrics=source_result["all"], predictions=converted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "precache", "reuse", "train", "select", "evaluate"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--head", choices=HEADS[1:])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    plan = load_plan(args.config)
    datasets = load_cohorts(plan)
    signature = signature_for(plan)
    output = ROOT / plan["output"]
    if args.seed is not None and args.seed not in plan["seeds"]:
        raise ValueError("Seed not prespecified")
    for condition in datasets:
        for seed in plan["seeds"]:
            verify_source(plan, condition, seed, signature)
    if args.action == "check":
        print(json.dumps(dict(counts={k: {s: len(r) for s, r in d["partitions"].items()} for k, d in datasets.items()},
            source_six_fit_metadata_verified=True, new_fits=6, reused_fits=6, gpu_parity_still_required=True,
            signature=signature), indent=2))
        return
    if args.action == "select":
        print(json.dumps(select(plan, signature, output)["selected"]))
        return
    if args.action == "evaluate":
        if not (output / "selection.json").exists():
            raise ValueError("Freeze selection after all twelve fits before reading test")
        selected = select(plan, signature, output)
        if (output / "test_results.json").exists():
            raise ValueError("Test evaluation already complete")
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(signature=signature, parents=datasets["swap"]["raw"]["parents"],
        homology=datasets["swap"]["raw"]["homology"], counts={k: {s: len(r) for s, r in d["partitions"].items()} for k, d in datasets.items()},
        resolved_filter=False, targets_changed=False, original_test_previously_inspected=True)
    if (output / "cohort.json").exists() and read_json(output / "cohort.json") != provenance:
        raise ValueError("Full cohort provenance differs")
    if not (output / "cohort.json").exists():
        write_json(output / "cohort.json", provenance)
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor, _ = load_backbone(ROOT / plan["mpnn_dir"], ROOT / plan["checkpoint"], plan["device"])
    before = weight_digest(extractor.model)
    parents = datasets["swap"]["parents"]
    orders = {pid: fixed_orders(len(p["reference_sequence"]), plan["orders"], plan["order_seed"], pid) for pid, p in parents.items()}
    identity = dict(weights=before, checkpoint=signature["checkpoint_sha256"], source=signature["source_sha256"],
                    device=plan["device"], coordinate_noise=0, features="final_decoder_plus_actual_identity_float32")
    cache = FeatureCache(ROOT / plan["cache_dir"], extractor, identity, feature_batch_size=plan["feature_batch_size"], memory_entries=0)
    bank = LocalFeatureBank(cache, parents, orders, plan["device"], plan["feature_memory_gib"], plan["feature_store_device"])
    try:
        if args.action == "precache":
            pairs = {p["pair_id"]: p for d in datasets.values() for s in ("train", "validation") for p in d["partitions"][s]}
            precache(cache, parents, list(pairs.values()), orders, plan["device"])
        elif args.action == "reuse":
            for condition in datasets:
                for seed in plan["seeds"]:
                    reuse_whole_chain(plan, condition, seed, datasets[condition], extractor, bank, signature,
                                      run_path(output, condition, "whole_chain_mean", seed))
        elif args.action == "train":
            for head in HEADS[1:]:
                for seed in plan["seeds"]:
                    if (args.head and head != args.head) or (args.seed and seed != args.seed):
                        continue
                    fit_local(plan, head, seed, datasets["swap"], extractor, bank, signature,
                              run_path(output, "swap", head, seed), args.resume)
        else:
            results, selection_hash = {}, sha256(output / "selection.json")
            for condition, head_name, seed in planned_runs(plan):
                path = run_path(output, condition, head_name, seed)
                complete = verify_complete(path, signature, (condition, head_name, seed))
                destination = path / "test_metrics.json"
                if destination.exists():
                    result = read_json(destination)
                    if result["signature"] != signature or result["selection_sha256"] != selection_hash or result["head_sha256"] != complete["head_sha256"]:
                        raise ValueError("Existing partial test output differs")
                else:
                    rows = datasets[condition]["partitions"]["test"]
                    if complete["reused"]:
                        source = Path(complete["source_run"])
                        result = convert_reused_test(rows, read_json(source / "test_metrics.json"))
                        result.update(reused_predictions=True, source_test_sha256=sha256(source / "test_metrics.json"), source_run=str(source))
                    else:
                        bundle = torch.load(path / "head.pt", map_location=plan["device"], weights_only=True)
                        head = build_head(head_name, extractor.width, plan["hidden_width"], plan["attention_heads"]).to(plan["device"])
                        head.load_state_dict(bundle["head_state_dict"])
                        result = evaluate(head, rows, HeadBackend(bank, head_name), plan["orders"], plan["batch_size"])
                        result["reused_predictions"] = False
                    result.update(signature=signature, selection_sha256=selection_hash, head_sha256=complete["head_sha256"],
                                  condition=condition, objective="regression", head=head_name, seed=seed)
                    write_json(destination, result)
                results[f"{condition}/regression/{head_name}/seed-{seed}"] = result["metrics"]
            write_json(output / "test_results.json", dict(signature=signature, selection_sha256=selection_hash,
                       selected=selected["selected"], results=results))
        if before != weight_digest(extractor.model):
            raise RuntimeError("Frozen backbone changed")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
