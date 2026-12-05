"""Matched local/whole-chain MSE and hinge fits on one resolved swap cohort.

All architectures and seeds must finish and be selected on validation before
the separate evaluate action can open test predictions. Ranking scores are
dimensionless; regression predictions are positive-destabilizing kcal/mol.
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
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn.utils.rnn import pad_sequence
from baseline.run_baseline import sha256
from scorer.cache import FeatureCache, precache
from scorer.data import load_dataset, fixed_orders, backbone_features
from scorer.frozen_local_baseline import FrozenLogLikelihood, verify_projection
from scorer.local_heads import HEADS, build_head, local_region
from scorer.predictor import load_backbone, weight_digest
from scorer.train_family_heads import (MemoryFeatureBank, EarlyStopping, assert_frozen, fingerprint,
                                       save_checkpoint, write_json)
from scoring.score_swaps import spearman

ROOT = Path(__file__).resolve().parents[2]
OBJECTIVES = ("regression", "ranking")
TIE = 1e-8
DEFAULTS = dict(seeds=[137, 271, 409], orders=8, order_seed=137,
                maximum_epochs=100, batch_size=64, feature_batch_size=128,
                hidden_width=64, attention_heads=4, threads=8, device="cuda",
                feature_memory_gib=24, feature_store_device="cpu",
                objectives={"regression": dict(lr=0.001, weight_decay=0.01, patience=8, min_delta=0.001),
                            "ranking": dict(lr=0.001, weight_decay=0.0001, patience=10)},
                shuffle_control=dict(objective="ranking", head="whole_chain_mean", seed=137, shuffle_seed=99))


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_plan(path):
    supplied = json.loads(path.read_text(encoding="utf-8-sig"))
    plan = {**DEFAULTS, **supplied}
    if set(plan["objectives"]) != set(OBJECTIVES):
        raise ValueError("Both prespecified objectives are required")
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Unique initialization seeds required")
    for k in ("orders", "maximum_epochs", "batch_size", "feature_batch_size", "hidden_width", "attention_heads", "threads"):
        if not isinstance(plan[k], int) or plan[k] < 1:
            raise ValueError("Positive integer required: " + k)
    if plan["hidden_width"] % plan["attention_heads"]:
        raise ValueError("Hidden width must divide across attention heads")
    for objective, options in plan["objectives"].items():
        if any(not math.isfinite(options[k]) for k in ("lr", "weight_decay")) or options["lr"] <= 0 or options["weight_decay"] < 0:
            raise ValueError("Invalid optimizer settings")
        if not isinstance(options["patience"], int) or options["patience"] < 1:
            raise ValueError("Invalid patience")
        if objective == "regression":
            EarlyStopping(options["patience"], options["min_delta"])
    if not math.isfinite(plan["feature_memory_gib"]) or plan["feature_memory_gib"] < 0:
        raise ValueError("Invalid memory budget")
    if plan["shuffle_control"] != DEFAULTS["shuffle_control"]:
        raise ValueError("Control is prespecified as ranking/whole-chain seed137/sign-shuffle99")
    if 137 not in plan["seeds"]:
        raise ValueError("Seed137 is required for the corresponding unshuffled control")
    return plan


def annotate_dataset(path, condition="swap"):
    raw, parents, pairs = load_dataset(path)
    regions = []
    for pair in pairs:
        parent = parents[pair["parent_id"]]
        if pair.get("resolved") is not True or pair["target"] == 0:
            raise ValueError("Both objectives require reconciled, resolved, nonzero measured pairs")
        strict_swap = condition == "swap" or pair["split"] != "train"
        if strict_swap and (not pair["is_swap"] or pair.get("pair_kind") != "measured_swap"):
            raise ValueError("Strict measured_swap rows required")
        if strict_swap or (pair["is_swap"] and pair.get("pair_kind") == "measured_swap"):
            changed, region = local_region(parent["coordinates"], pair["reference_sequence"], pair["variant_sequence"])
        else:
            changed = [i for i, (a, b) in enumerate(zip(pair["reference_sequence"], pair["variant_sequence"])) if a != b]
            region = []  # Mixed training is whole-chain only, so no local region is used.
        for key, value in (("swapped_indices", changed), ("region_indices", region)):
            if key in pair and pair[key] != value:
                raise ValueError("Saved geometry indices disagree with backbone: " + key)
            pair[key] = value
        if not parent.get("hssp_family"):
            raise ValueError("HSSP family required for hierarchical evaluation")
        pair.update(d=-pair["target"], family=parent["hssp_family"], component=parent["homology_group"])
        pair["restores_wild_type"] = any(pair["reference_sequence"][i] == parent["reference_sequence"][i] or
                                         pair["variant_sequence"][i] == parent["reference_sequence"][i]
                                         for i in changed)
        regions.append({k: pair[k] for k in ("pair_id", "parent_id", "family", "component", "split", "swapped_indices", "region_indices")})
    partitions = {s: [p for p in pairs if p["split"] == s] for s in ("train", "validation", "test")}
    if any(not rows for rows in partitions.values()):
        raise ValueError("Nonempty corrected-family partitions required")
    # The base loader guards union components; explicitly guard reporting families too.
    families = {}
    for parent in parents.values():
        family, split = parent["hssp_family"], parent["split"]
        if family in families and families[family] != split:
            raise ValueError("HSSP family crosses partitions")
        families[family] = split
    return dict(raw=raw, parents=parents, pairs=pairs, partitions=partitions, regions=regions)


def validate_common_cohorts(datasets):
    swap, mixed = datasets["swap"], datasets["mixed"]
    if set(swap["parents"]) != set(mixed["parents"]):
        raise ValueError("Mixed and swap cohorts must retain identical parents")
    for pid, parent in swap["parents"].items():
        for key in ("reference_sequence", "pdb_sha256", "split", "homology_group", "hssp_family"):
            if parent[key] != mixed["parents"][pid][key]:
                raise ValueError("Parent mapping/family/split differs between cohorts")
    if len(swap["partitions"]["train"]) != len(mixed["partitions"]["train"]):
        raise ValueError("Matched training pair counts required")
    for split in ("validation", "test"):
        if fingerprint(swap["partitions"][split]) != fingerprint(mixed["partitions"][split]):
            raise ValueError("Common resolved swap holdouts differ")
    sequence_splits = {}
    for dataset in datasets.values():
        entries = [(p["reference_sequence"], p["split"]) for p in dataset["parents"].values()]
        entries += [(row[key], split) for split, rows in dataset["partitions"].items()
                    for row in rows for key in ("reference_sequence", "variant_sequence")]
        for sequence, split in entries:
            if sequence in sequence_splits and sequence_splits[sequence] != split:
                raise ValueError("Sequence crosses partitions between cohorts")
            sequence_splits[sequence] = split


class LocalFeatureBank(MemoryFeatureBank):
    def predict(self, head, pairs, indices, head_name):
        if len(pairs) != len(indices) or not pairs:
            raise ValueError("One decoding order per nonempty pair required")
        groups = defaultdict(list)
        for i, (pair, index) in enumerate(zip(pairs, indices)):
            groups[(pair["parent_id"], index)].append(i)
        references, variants = [None] * len(pairs), [None] * len(pairs)
        for (pid, index), positions in groups.items():
            sequences = [pairs[i][key] for i in positions for key in ("reference_sequence", "variant_sequence")]
            values = self.get_many(pid, sequences, index)
            for offset, i in enumerate(positions):
                references[i], variants[i] = values[2 * offset:2 * offset + 2]
        values = references + variants
        if head_name != "whole_chain_mean":
            values = [(vector[pair["region_indices"]], mask[pair["region_indices"]])
                      for (vector, mask), pair in zip(values, list(pairs) + list(pairs))]
        vectors = pad_sequence([v[0] for v in values], batch_first=True).to(self.device)
        masks = pad_sequence([v[1] for v in values], batch_first=True).to(self.device)
        scores = head(vectors, masks)
        return scores[len(pairs):] - scores[:len(pairs)]


def hierarchical_accuracy(rows):
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        point = 0.5 if abs(row["q"]) <= TIE else float(row["q"] * row["d"] > 0)
        families[row["family"]][row["parent_id"]].append(point)
    per_family = {family: statistics.mean(statistics.mean(v) for v in parents.values())
                  for family, parents in families.items()}
    return statistics.mean(per_family.values()), per_family


def summarize_predictions(rows, objective):
    accuracy, by_family = hierarchical_accuracy(rows)
    parent_rows = defaultdict(list)
    for row in rows:
        parent_rows[row["parent_id"]].append(row)
    correlations, exclusions = [], []
    for pid, values in sorted(parent_rows.items()):
        targets, predictions = [r["d"] for r in values], [r["q"] for r in values]
        if len(values) < 20 or len(set(targets)) < 2 or len(set(predictions)) < 2:
            exclusions.append(dict(parent_id=pid, count=len(values), reason="below20" if len(values) < 20 else "constant"))
            continue
        rho = spearman(targets, predictions)
        if rho is not None:
            correlations.append(dict(parent_id=pid, count=len(values), spearman=rho))
    result = dict(count=len(rows), family_macro_accuracy=accuracy, per_family_accuracy=by_family,
                  pair_accuracy=statistics.mean(0.5 if abs(r["q"]) <= TIE else float(r["q"] * r["d"] > 0) for r in rows),
                  ranking_loss=statistics.mean(max(0., min(2., max(0.1, abs(r["d"]))) - math.copysign(1., r["d"]) * r["q"]) for r in rows),
                  median_within_parent_spearman=statistics.median(r["spearman"] for r in correlations) if correlations else None,
                  per_parent_spearman=correlations, spearman_exclusions=exclusions)
    if objective == "regression":
        errors = [r["prediction"] - r["target"] for r in rows]
        result.update(mae=statistics.mean(abs(e) for e in errors), rmse=math.sqrt(statistics.mean(e * e for e in errors)))
    return result


def evaluate_head(head, rows, backend, head_name, objective, orders, batch_size):
    head.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            output = torch.stack([backend.predict(head, batch, [i] * len(batch), head_name)
                                  for i in range(orders)]).mean(0).cpu().tolist()
            for row, value in zip(batch, output):
                if not math.isfinite(value):
                    raise ValueError("Nonfinite held-out prediction")
                record = {k: row[k] for k in ("pair_id", "parent_id", "family", "component", "target", "d",
                          "region_indices", "swapped_indices", "restores_wild_type")}
                record.update(q=value if objective == "ranking" else -value)
                if objective == "regression":
                    record["prediction"] = value
                predictions.append(record)
    return dict(metrics=summarize_predictions(predictions, objective), predictions=predictions)


class RankingStop:
    def __init__(self, patience):
        self.patience, self.stale = patience, 0
        self.best_accuracy, self.best_loss, self.best_epoch = -1., float("inf"), None

    def update(self, value, epoch):
        accuracy, loss = value["family_macro_accuracy"], value["ranking_loss"]
        if not math.isfinite(accuracy) or not math.isfinite(loss):
            raise ValueError("Nonfinite validation endpoint")
        better = accuracy > self.best_accuracy + 1e-12 or (
            abs(accuracy - self.best_accuracy) <= 1e-12 and loss < self.best_loss)
        if better:
            self.best_accuracy, self.best_loss, self.best_epoch, self.stale = accuracy, loss, epoch, 0
        else:
            self.stale += 1
        return better, self.stale >= self.patience


def sample_epoch(rows, objective, rng, order_count):
    if objective == "ranking":
        by_parent = defaultdict(list)
        for row in rows:
            by_parent[row["parent_id"]].append(row)
        parents = sorted(by_parent)
        sampled = [rng.choice(by_parent[rng.choice(parents)]) for _ in rows]
    else:
        sampled = list(rows)
        rng.shuffle(sampled)
    orders = [rng.randrange(order_count) for _ in sampled]
    return sampled, orders


def shuffled_training(rows, seed):
    result = [dict(row) for row in rows]
    by_parent = defaultdict(list)
    for row in result:
        by_parent[row["parent_id"]].append(row)
    rng = random.Random(seed)
    for parent in sorted(by_parent):
        group = by_parent[parent]
        signs = [math.copysign(1., row["d"]) for row in group]
        rng.shuffle(signs)
        for row, sign in zip(group, signs):
            row["d"] = abs(row["d"]) * sign
            row["target"] = -row["d"]
    return result


def fit_one(plan, objective, head_name, seed, dataset, extractor, backend, signature, output,
            resume=False, control=False, epoch_callback=None, condition="swap"):
    if (output / "complete.json").exists():
        verify_complete(output, signature, (condition, objective, head_name, seed, control))
        return
    if output.exists() and (not resume or not (output / "last.pt").exists()):
        raise ValueError("Incomplete run requires --resume and a saved last.pt")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    head = build_head(head_name, extractor.width, plan["hidden_width"], plan["attention_heads"]).to(plan["device"])
    options = plan["objectives"][objective]
    optimizer = torch.optim.AdamW(head.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    stopper = RankingStop(options["patience"]) if objective == "ranking" else EarlyStopping(options["patience"], options["min_delta"])
    before = weight_digest(extractor.model)
    train_rows = dataset["partitions"]["train"]
    if control:
        train_rows = shuffled_training(train_rows, plan["shuffle_control"]["shuffle_seed"])
    config = dict(plan, condition=condition, objective=objective, head=head_name, seed=seed, shuffle_control_run=control,
                  input_width=extractor.width, vocabulary={a: i for i, a in enumerate(extractor.vocabulary)},
                  parameters=sum(p.numel() for p in head.parameters()), orders=backend.orders, order_count=plan["orders"],
                  optimizer="AdamW", optimizer_options=options,
                  loss="parent_balanced_margin_hinge" if objective == "ranking" else "pair_mse",
                  units="dimensionless" if objective == "ranking" else "kcal/mol",
                  sign_convention="positive_stabilizing" if objective == "ranking" else "positive_destabilizing",
                  q_orientation="variant_minus_reference_stability",
                  prediction="variant_score_minus_reference_score", test_used_for_selection=False,
                  checkpoint_sha256=signature["checkpoint_sha256"], dataset_sha256=signature["datasets"][condition],
                  feature_standardization="none", backbone_digest_before=before)
    epoch, history, best_state, best_validation, gradient_seen = 0, [], None, None, False
    if (output / "last.pt").exists():
        state = torch.load(output / "last.pt", map_location=plan["device"], weights_only=True)
        if state["signature"] != signature or (state["condition"], state["objective"], state["head"], state["seed"], state["control"]) != (condition, objective, head_name, seed, control):
            raise ValueError("Resume signature or fit identity differs")
        head.load_state_dict(state["head_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        stopper.__dict__.update(state["stopping"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        epoch, history = state["epoch"], state["history"]
        best_state, best_validation, gradient_seen = state["best_state"], state["best_validation"], state["gradient_seen"]
    else:
        write_json(output / "signature.json", signature)
    assert_frozen(extractor)
    while epoch < plan["maximum_epochs"] and stopper.stale < options["patience"]:
        epoch += 1
        started = time.monotonic()
        head.train()
        training, sampled_orders = sample_epoch(train_rows, objective, rng, plan["orders"])
        total = 0.
        sampling_hash = json_digest([(p["pair_id"], i) for p, i in zip(training, sampled_orders)])
        for start in range(0, len(training), plan["batch_size"]):
            batch = training[start:start + plan["batch_size"]]
            indices = sampled_orders[start:start + len(batch)]
            optimizer.zero_grad(set_to_none=True)
            predictions = backend.predict(head, batch, indices, head_name)
            labels = torch.tensor([p["d" if objective == "ranking" else "target"] for p in batch],
                                  dtype=predictions.dtype, device=plan["device"])
            if objective == "ranking":
                loss = (labels.abs().clamp(0.1, 2.) - labels.sign() * predictions).clamp_min(0).mean()
            else:
                loss = torch.nn.functional.mse_loss(predictions, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            assert_frozen(extractor)
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in grads):
                raise ValueError("Nonfinite head gradients")
            if not gradient_seen:
                gradient_seen = any(bool(torch.count_nonzero(g)) for g in grads)
            optimizer.step()
            total += loss.item() * len(batch)
        validation = evaluate_head(head, dataset["partitions"]["validation"], backend, head_name,
                                   objective, plan["orders"], plan["batch_size"])
        value = validation["metrics"]
        improved, stopped = stopper.update(value if objective == "ranking" else value["mae"], epoch)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_validation = validation
        history.append(dict(epoch=epoch, train_loss=total / len(training), validation=value,
                            stale_epochs=stopper.stale, sampling_sha256=sampling_hash,
                            seconds=time.monotonic() - started))
        state = dict(signature=signature, condition=condition, objective=objective, head=head_name, seed=seed, control=control,
                     epoch=epoch, history=history, head_state_dict=head.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(), stopping=stopper.__dict__,
                     python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     best_state=best_state, best_validation=best_validation, gradient_seen=gradient_seen)
        save_checkpoint(output / "last.pt", state)
        config.update(best_epoch=stopper.best_epoch, best_validation=best_validation["metrics"], epochs_run=epoch, early_stopped=stopped)
        save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
        write_json(output / "history.json", history)
        print(json.dumps(dict(condition=condition, objective=objective, head=head_name, seed=seed, control=control, epoch=epoch,
                              train_loss=total / len(training), validation_mae=value.get("mae"),
                              validation_accuracy=value["family_macro_accuracy"], seconds=history[-1]["seconds"])), flush=True)
        if epoch_callback:
            epoch_callback(epoch)
    after = weight_digest(extractor.model)
    if before != after or not gradient_seen:
        raise RuntimeError("Frozen-weight/head-gradient verification failed")
    config.update(best_epoch=stopper.best_epoch, best_validation=best_validation["metrics"], epochs_run=epoch,
                  early_stopped=stopper.stale >= options["patience"], backbone_digest_after=after,
                  head_nonzero_gradient_verified=gradient_seen)
    save_checkpoint(output / "head.pt", dict(head_state_dict=best_state, config=config))
    write_json(output / "config.json", config)
    write_json(output / "history.json", history)
    write_json(output / "validation_metrics.json", best_validation)
    write_json(output / "complete.json", dict(signature=signature, condition=condition, objective=objective, head=head_name, seed=seed,
               control=control, best_epoch=stopper.best_epoch, validation=best_validation["metrics"], epochs_run=epoch,
               head_sha256=sha256(output / "head.pt"), validation_sha256=sha256(output / "validation_metrics.json")))


def verify_complete(output, signature, expected=None):
    if not (output / "complete.json").exists():
        raise ValueError("All prespecified fits and validation control must complete before selection/test")
    result = json.loads((output / "complete.json").read_text())
    if result["signature"] != signature or result["head_sha256"] != sha256(output / "head.pt") or \
            result["validation_sha256"] != sha256(output / "validation_metrics.json"):
        raise ValueError("Completed fit signature/checkpoint/validation changed")
    if expected is not None and tuple(result[k] for k in ("condition", "objective", "head", "seed", "control")) != expected:
        raise ValueError("Completed fit identity differs from the planned run")
    return result


def planned_runs(plan):
    return [(condition, objective, head, seed) for condition in ("swap", "mixed") for objective in OBJECTIVES
            for head in (HEADS if condition == "swap" else ("whole_chain_mean",)) for seed in plan["seeds"]]


def select_architectures(plan, signature, output):
    runs = {}
    for condition, objective, head, seed in planned_runs(plan):
        relative = f"{condition}/{objective}/{head}/seed-{seed}"
        runs[relative] = verify_complete(output / relative, signature, (condition, objective, head, seed, False))
    control = verify_complete(output / "control/ranking/whole_chain_mean/seed-137", signature,
                              ("swap", "ranking", "whole_chain_mean", 137, True))
    selected, scores = {}, {}
    for objective in OBJECTIVES:
        scores[objective] = {}
        metric = "mae" if objective == "regression" else "family_macro_accuracy"
        for head in HEADS:
            values = [runs[f"swap/{objective}/{head}/seed-{seed}"]["validation"][metric] for seed in plan["seeds"]]
            scores[objective][head] = statistics.mean(values)
        key = lambda h: ((scores[objective][h] if objective == "regression" else -scores[objective][h]), HEADS.index(h))
        selected[objective] = min(HEADS, key=key)
    result = dict(signature=signature, selected=selected, mean_validation=scores, runs=runs, control=control,
                  selection="Regression: lowest mean validation MAE; ranking: highest mean family-macro accuracy; ties whole/local/attention",
                  test_opened=False)
    destination = output / "selection.json"
    if destination.exists():
        if json.loads(destination.read_text()) != result:
            raise ValueError("Selection already frozen with different evidence")
    else:
        write_json(destination, result)
    return result


def signature_for(plan):
    return dict(plan=plan, q_orientation="variant_minus_reference_stability",
                datasets={"swap": sha256(ROOT / plan["data"]), "mixed": sha256(ROOT / plan["mixed_data"])},
                checkpoint_sha256=sha256(ROOT / plan["checkpoint"]),
                source_sha256=sha256(ROOT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                protocol_sha256=sha256(ROOT / "Analysis/local_heads/protocol.json"),
                code={name: sha256(Path(__file__).parent / name) for name in
                      ("train_local_heads.py", "local_heads.py", "train_family_heads.py", "cache.py", "data.py", "predictor.py", "frozen_local_baseline.py", "prepare_local_cohort.py")},
                torch=str(torch.__version__), cuda=torch.version.cuda)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "precache", "train", "select", "evaluate"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--condition", choices=("swap", "mixed"))
    parser.add_argument("--head", choices=HEADS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.config)
    if args.seed is not None and args.seed not in plan["seeds"]:
        raise ValueError("Seed not prespecified")
    datasets = {"swap": annotate_dataset(ROOT / plan["data"]),
                "mixed": annotate_dataset(ROOT / plan["mixed_data"], "mixed")}
    validate_common_cohorts(datasets)
    dataset = datasets["swap"]
    signature = signature_for(plan)
    output = ROOT / plan["output"]
    if args.action == "check":
        print(json.dumps(dict(counts={s: len(r) for s, r in dataset["partitions"].items()},
                              signature=signature, fits=len(planned_runs(plan)), no_training_started=True), indent=2))
        return
    if args.action == "select":
        select_architectures(plan, signature, output)
        print(json.dumps(json.loads((output / "selection.json").read_text())["selected"]))
        return
    if args.action == "evaluate":
        if not (output / "selection.json").exists():
            raise ValueError("Run select after every fit/control completes, before evaluating test")
        selection = select_architectures(plan, signature, output)
        if (output / "test_results.json").exists():
            raise ValueError("Test evaluation already complete")
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(signature=signature, homology=dataset["raw"]["homology"],
                      regions={k: d["regions"] for k, d in datasets.items()},
                      parents=dataset["raw"]["parents"], sign="A=variant B=reference; d=-normalized_ddg; regression q=-prediction")
    if (output / "cohort.json").exists():
        if json.loads((output / "cohort.json").read_text()) != provenance:
            raise ValueError("Cohort/plan provenance differs")
    else:
        write_json(output / "cohort.json", provenance)
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor, _ = load_backbone(ROOT / plan["mpnn_dir"], ROOT / plan["checkpoint"], plan["device"])
    if extractor.width != 149:
        raise ValueError("Main protocol requires 128 decoder + 21 identity channels")
    before = weight_digest(extractor.model)
    orders = {pid: fixed_orders(len(p["reference_sequence"]), plan["orders"], plan["order_seed"], pid)
              for pid, p in dataset["parents"].items()}
    identity = dict(weights=before, checkpoint=signature["checkpoint_sha256"], source=signature["source_sha256"],
                    device=plan["device"], coordinate_noise=0, features="final_decoder_plus_actual_identity_float32")
    cache = FeatureCache(ROOT / plan["cache_dir"], extractor, identity, feature_batch_size=plan["feature_batch_size"], memory_entries=0)
    backend = LocalFeatureBank(cache, dataset["parents"], orders, plan["device"], plan["feature_memory_gib"], plan["feature_store_device"])
    try:
        if args.action == "precache":
            pairs = {p["pair_id"]: p for d in datasets.values() for s in ("train", "validation") for p in d["partitions"][s]}
            precache(cache, dataset["parents"], list(pairs.values()), orders, plan["device"])
        elif args.action == "train":
            if not args.control_only:
                for condition, objective, head_name, seed in planned_runs(plan):
                    if (args.condition and args.condition != condition) or (args.objective and args.objective != objective) or (args.head and args.head != head_name) or (args.seed and args.seed != seed):
                        continue
                    fit_one(plan, objective, head_name, seed, datasets[condition], extractor, backend, signature,
                            output / condition / objective / head_name / f"seed-{seed}", args.resume, condition=condition)
            if args.control_only or not (args.condition or args.objective or args.head or args.seed):
                fit_one(plan, "ranking", "whole_chain_mean", 137, dataset, extractor, backend, signature,
                        output / "control/ranking/whole_chain_mean/seed-137", args.resume, control=True)
        else:
            results = {}
            selection_hash = sha256(output / "selection.json")
            for condition, objective, head_name, seed in planned_runs(plan):
                run = output / condition / objective / head_name / f"seed-{seed}"
                destination = run / "test_metrics.json"
                head_hash = sha256(run / "head.pt")
                if destination.exists():
                    result = json.loads(destination.read_text())
                    if result["signature"] != signature or result["head_sha256"] != head_hash or result["selection_sha256"] != selection_hash:
                        raise ValueError("Existing partial test results differ")
                else:
                    bundle = torch.load(run / "head.pt", map_location=plan["device"], weights_only=True)
                    head = build_head(head_name, extractor.width, plan["hidden_width"], plan["attention_heads"]).to(plan["device"])
                    head.load_state_dict(bundle["head_state_dict"])
                    result = evaluate_head(head, dataset["partitions"]["test"], backend, head_name, objective, plan["orders"], plan["batch_size"])
                    result.update(signature=signature, condition=condition, objective=objective, head=head_name, seed=seed,
                                  head_sha256=head_hash, selection_sha256=selection_hash)
                    write_json(destination, result)
                results[f"{condition}/{objective}/{head_name}/seed-{seed}"] = result["metrics"]
            # Frozen full-chain reference shares inputs/orders and is never used for selection.
            frozen_path = output / "frozen/test_metrics.json"
            if frozen_path.exists():
                frozen = json.loads(frozen_path.read_text())
                if frozen["signature"] != signature or frozen["selection_sha256"] != selection_hash:
                    raise ValueError("Existing frozen test results differ")
            else:
                example = dataset["partitions"]["train"][0]
                pid = example["parent_id"]
                check = verify_projection(extractor, backbone_features(dataset["parents"][pid], plan["device"]),
                                          [example["reference_sequence"], example["variant_sequence"]], orders[pid][0])
                frozen = evaluate_head(FrozenLogLikelihood(extractor.model.W_out), dataset["partitions"]["test"],
                                       backend, "whole_chain_mean", "ranking", plan["orders"], plan["batch_size"])
                frozen.update(signature=signature, selection_sha256=selection_hash, projection_check=check,
                              condition="frozen", objective="frozen", head="whole_chain_mean", seed=None,
                              units="dimensionless", score="mean_log_likelihood_variant_minus_reference")
                frozen_path.parent.mkdir(exist_ok=True)
                write_json(frozen_path, frozen)
            results["frozen"] = frozen["metrics"]
            write_json(output / "test_results.json", dict(signature=signature, selection_sha256=selection_hash,
                       selected=selection["selected"], results=results))
            print(json.dumps({k: {metric: v.get(metric) for metric in ("mae", "family_macro_accuracy")}
                              for k, v in results.items()}, indent=2))
        if weight_digest(extractor.model) != before:
            raise RuntimeError("Frozen backbone changed")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
