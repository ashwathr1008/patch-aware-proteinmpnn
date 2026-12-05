"""Validation-only tuning; explicit separate evaluation of the selected head."""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path
import bootstrap
sys.path.insert(0, str(bootstrap.PROJECT / "Code"))
import torch
from scorer.data import load_dataset, fixed_orders
from scorer.predictor import load_backbone, StabilityHead, weight_digest
from scorer.cache import cached_predictions, precache
from scorer.train import evaluate
from experiment_support import EarlyStopping, ExperimentCache
from prepare_training_experiments import digest, pair_fingerprint

ROOT = bootstrap.HERE / "training_experiments"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def datasets():
    paths = {"prior_10k": bootstrap.PROJECT / "Data/processed/vani_training_v3_10k/stability_pairs.json",
             "expanded": ROOT / "data/expanded_swaps/stability_pairs.json"}
    result = {}
    for name, path in paths.items():
        raw, parents, pairs = load_dataset(path)
        if not all(p["is_swap"] for p in pairs):
            raise ValueError("Only experimentally labelled swaps are allowed")
        result[name] = (path, raw, parents, {s: [p for p in pairs if p["split"] == s]
                                           for s in ("train", "validation", "test")})
    for split in ("validation", "test"):
        if pair_fingerprint(result["prior_10k"][3][split]) != pair_fingerprint(result["expanded"][3][split]):
            raise ValueError("Held-out examples differ")
    return result


def fit(plan, trial, seed, dataset, extractor, cache, orders, before, signature, output):
    path, raw, parents, partitions = dataset
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = StabilityHead(extractor.width, trial["hidden_width"]).to(plan["device"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=trial["lr"], weight_decay=trial["weight_decay"])
    stopper = EarlyStopping(plan["patience"], plan["min_delta"])
    history, gradient_seen = [], False
    output.mkdir(parents=True, exist_ok=False)
    write(output / "signature.json", signature)
    config = {**trial, "seed": seed, "input_width": extractor.width,
              "vocabulary": {aa: i for i, aa in enumerate(extractor.vocabulary)},
              "checkpoint_sha256": digest(bootstrap.PROJECT / plan["checkpoint"]),
              "dataset_sha256": digest(path), "units": "kcal/mol", "sign_convention": "positive_destabilizing",
              "prediction": "variant_score_minus_reference_score", "loss": "MSE", "optimizer": "AdamW",
              "order_count": plan["orders"], "order_seed": plan["order_seed"], "orders": orders,
              "maximum_epochs": plan["maximum_epochs"], "patience": plan["patience"],
              "min_delta": plan["min_delta"], "batch_size": plan["batch_size"],
              "backbone_digest_before": before, "test_used_for_selection": False}
    write(output / "splits.json", {"homology": raw["homology"], "parents": raw["parents"],
          "pairs": [{"pair_id": p["pair_id"], "parent_id": p["parent_id"], "split": s}
                    for s, rows in partitions.items() for p in rows]})
    for epoch in range(1, plan["maximum_epochs"] + 1):
        head.train()
        training = list(partitions["train"])
        rng.shuffle(training)
        total = 0.0
        for start in range(0, len(training), plan["batch_size"]):
            batch = training[start:start + plan["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            indices = [rng.randrange(len(orders[p["parent_id"]])) for p in batch]
            prediction = cached_predictions(cache, head, parents, batch, orders, indices, plan["device"])
            target = torch.tensor([p["target"] for p in batch], dtype=prediction.dtype, device=plan["device"])
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if extractor.training or any(p.requires_grad or p.grad is not None for p in extractor.parameters()):
                raise RuntimeError("Frozen backbone invariant failed")
            for parameter in head.parameters():
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all():
                        raise RuntimeError("Nonfinite head gradient")
                    gradient_seen |= bool((parameter.grad != 0).any())
            optimizer.step()
            total += loss.item() * len(batch)
        validation = evaluate(extractor, head, parents, partitions["validation"], orders,
                              plan["device"], cache, plan["batch_size"])
        improved, stop = stopper.update(validation["all"]["mae"], epoch)
        history.append({"epoch": epoch, "train_mse": total / len(training),
                        "validation_mae": validation["all"]["mae"], "stale_epochs": stopper.stale})
        write(output / "history.json", history)
        print(json.dumps({"trial": trial["id"], "seed": seed, **history[-1]}), flush=True)
        if improved:
            config.update(best_epoch=epoch, best_validation_mae=stopper.best)
            torch.save({"head_state_dict": head.state_dict(), "config": config}, output / "head.pt")
            write(output / "validation_metrics.json", validation)
        if stop:
            break
    after = weight_digest(extractor.model)
    if before != after or not gradient_seen:
        raise RuntimeError("Frozen weights/head gradients verification failed")
    config.update(epochs_run=epoch, early_stopped=stop, backbone_digest_after=after,
                  head_nonzero_gradient_verified=gradient_seen)
    bundle = torch.load(output / "head.pt", map_location="cpu", weights_only=True)
    bundle["config"] = config
    torch.save(bundle, output / "head.pt")
    write(output / "config.json", config)
    write(output / "complete.json", {"best_validation_mae": stopper.best, "best_epoch": stopper.best_epoch,
          "epochs_run": epoch, "head_sha256": digest(output / "head.pt"), "signature": signature})


def select(plan, signature):
    rows = []
    for trial in plan["trials"]:
        scores = []
        for seed in plan["seeds"]:
            output = ROOT / "runs" / trial["id"] / f"seed-{seed}"
            info = json.loads((output / "complete.json").read_text())
            if info["signature"] != signature or digest(output / "head.pt") != info["head_sha256"]:
                raise ValueError("Completed run changed or belongs to a different plan")
            scores.append(info["best_validation_mae"])
        rows.append({"trial": trial["id"], "validation_mae": statistics.mean(scores),
                     "seed_mae": scores})
    winner = min(rows, key=lambda row: (row["validation_mae"], row["trial"]))
    head = ROOT / "runs" / winner["trial"] / f"seed-{plan['seeds'][0]}" / "head.pt"
    selection = {"signature": signature, "trials": rows, "selected_trial": winner["trial"],
                 "head": str(head.relative_to(ROOT)), "head_sha256": digest(head),
                 "selection": "mean best validation MAE; first prespecified seed for inference",
                 "test_previously_inspected": True}
    write(ROOT / "selection.json", selection)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "precache", "train", "test"])
    args = parser.parse_args()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text())
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Prespecify unique seeds")
    ids = [trial["id"] for trial in plan["trials"]]
    if len(set(ids)) != len(ids) or any(Path(x).name != x or x in (".", "..") for x in ids):
        raise ValueError("Invalid trial identifiers")
    EarlyStopping(plan["patience"], plan["min_delta"])
    if any(plan[k] < 1 for k in ("maximum_epochs", "batch_size", "feature_batch_size", "orders", "threads")):
        raise ValueError("Experiment sizes must be positive")
    for trial in plan["trials"]:
        if trial["lr"] <= 0 or trial["weight_decay"] < 0 or trial["hidden_width"] < 1:
            raise ValueError("Invalid head hyperparameters")
        if trial["dataset"] not in ("prior_10k", "expanded"):
            raise ValueError("Unknown dataset")
    data = datasets()
    signature = {"plan_sha256": digest(plan_path),
                 "datasets": {key: digest(value[0]) for key, value in data.items()},
                 "code": {name: digest(bootstrap.HERE / name) for name in
                          ("train_experiments.py", "experiment_support.py", "prepare_training_experiments.py")},
                 "scorer_code": {name: digest(bootstrap.PROJECT / "Code/scorer" / name) for name in
                                 ("predictor.py", "cache.py", "data.py", "train.py")},
                 "checkpoint": digest(bootstrap.PROJECT / plan["checkpoint"]),
                 "proteinmpnn_source": digest(bootstrap.PROJECT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                 "torch": str(torch.__version__)}
    if args.action == "check":
        print(json.dumps({"partitions": {name: {s: len(rows) for s, rows in d[3].items()} for name, d in data.items()},
                          "trials": plan["trials"], "no_training_started": True}, indent=2))
        return
    torch.set_num_threads(plan["threads"])
    extractor, _ = load_backbone(bootstrap.PROJECT / plan["mpnn_dir"], bootstrap.PROJECT / plan["checkpoint"], plan["device"])
    before = weight_digest(extractor.model)
    orders = {pid: fixed_orders(len(p["reference_sequence"]), plan["orders"], plan["order_seed"], pid)
              for pid, p in data["expanded"][2].items()}
    identity = {"weights": before, "checkpoint": digest(bootstrap.PROJECT / plan["checkpoint"]),
                "source": digest(bootstrap.PROJECT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                "device": str(plan["device"]), "coordinate_noise": 0,
                "features": "final_decoder_plus_actual_identity_float32"}
    cache = ExperimentCache(ROOT / "cache", bootstrap.PROJECT / plan["read_only_seed_cache"],
                            extractor, identity, plan["feature_batch_size"])
    try:
        if args.action == "precache":
            d = data["expanded"]
            precache(cache, d[2], d[3]["train"] + d[3]["validation"], orders, plan["device"])
        elif args.action == "train":
            for trial in plan["trials"]:
                for seed in plan["seeds"]:
                    output = ROOT / "runs" / trial["id"] / f"seed-{seed}"
                    if (output / "complete.json").exists():
                        info = json.loads((output / "complete.json").read_text())
                        if info["signature"] != signature or info["head_sha256"] != digest(output / "head.pt"):
                            raise ValueError("Completed run differs from current experiment")
                        continue
                    fit(plan, trial, seed, data[trial["dataset"]], extractor, cache, orders, before, signature, output)
            print(json.dumps(select(plan, signature), indent=2))
        else:
            selection = json.loads((ROOT / "selection.json").read_text())
            if selection["signature"] != signature:
                raise ValueError("Plan/data changed after selection")
            head_path = ROOT / selection["head"]
            if digest(head_path) != selection["head_sha256"]:
                raise ValueError("Selected checkpoint changed")
            destination = ROOT / "final_test_metrics.json"
            if destination.exists():
                raise ValueError("Final test already evaluated; read final_test_metrics.json")
            bundle = torch.load(head_path, map_location=plan["device"], weights_only=True)
            head = StabilityHead(extractor.width, bundle["config"]["hidden_width"]).to(plan["device"])
            head.load_state_dict(bundle["head_state_dict"])
            d = data["expanded"]
            result = evaluate(extractor, head, d[2], d[3]["test"], orders, plan["device"], cache, plan["batch_size"])
            result.update(selection=selection, test_previously_inspected=True)
            if weight_digest(extractor.model) != before:
                raise RuntimeError("Backbone changed during evaluation")
            write(destination, result)
            print(json.dumps(result["all"], indent=2))
        if weight_digest(extractor.model) != before:
            raise RuntimeError("Backbone weights changed")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
