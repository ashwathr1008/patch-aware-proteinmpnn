"""Twelve swap-only 173-channel fits using the unchanged local-head protocol.

The original 149-channel cache is reused; output-derived channels are computed
separately for each endpoint and decoding order. All twelve fits and validation
selections must be verified before test inference, including the frozen check.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from baseline.run_baseline import sha256
from scorer import train_local_heads as original
from scorer.cache import FeatureCache, precache
from scorer.data import backbone_features, fixed_orders
from scorer.engineered_features import EngineeredDecoder, EngineeredFeatureBank
from scorer.frozen_local_baseline import FrozenLogLikelihood, verify_projection
from scorer.local_heads import build_head
from scorer.predictor import load_backbone, weight_digest
from scorer.train_family_heads import write_json

ROOT = Path(__file__).resolve().parents[2]
HEADS = ("whole_chain_mean", "local_mean")
OBJECTIVES = original.OBJECTIVES
EXPECTED_COUNTS = {"train": 26408, "validation": 952, "test": 885}
DATA_SHA256 = "dcce1c66391aa0bef7cd36403c7301ee28f5b320d074f4e67f6e192d72db7a2d"


def load_plan(path):
    plan = original.load_plan(path)
    # These are a feature extension of the exact historical fits, not a new
    # search over seeds, cohorts, architectures, or optimizer settings.
    for key in ("seeds", "orders", "order_seed", "maximum_epochs", "batch_size",
                "hidden_width", "attention_heads", "objectives"):
        if plan[key] != original.DEFAULTS[key]:
            raise ValueError("Historical protocol setting must remain fixed: " + key)
    if plan.get("heads", list(HEADS)) != list(HEADS):
        raise ValueError("Exactly whole_chain_mean and local_mean are prespecified")
    if plan.get("input_width", 173) != 173 or plan.get("feature_standardization", "none") != "none":
        raise ValueError("173 inputs with no standardization are required")
    plan.update(heads=list(HEADS), input_width=173, feature_standardization="none")
    return plan


def load_cohort(plan):
    path = ROOT / plan["data"]
    if sha256(path) != DATA_SHA256:
        raise ValueError("Exact historical resolved swap manifest required")
    dataset = original.annotate_dataset(path)
    counts = {split: len(rows) for split, rows in dataset["partitions"].items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError("Historical 26408/952/885 partitions changed")
    return dataset


def planned_runs(plan):
    return [("swap", objective, head, seed) for objective in OBJECTIVES
            for head in HEADS for seed in plan["seeds"]]


def run_id(condition, objective, head, seed):
    return f"{condition}/{objective}/{head}/seed-{seed}"


def signature_for(plan):
    sources = ("scorer/train_swap173.py", "scorer/engineered_features.py", "scorer/train_local_heads.py",
               "scorer/local_heads.py", "scorer/train_family_heads.py", "scorer/cache.py", "scorer/data.py",
               "scorer/predictor.py", "scorer/frozen_local_baseline.py", "scorer/prepare_local_cohort.py",
               "scorer/train.py", "baseline/run_baseline.py", "patches/starter.py", "scoring/score_swaps.py")
    return dict(plan=plan, q_orientation="variant_minus_reference_stability",
                datasets={"swap": sha256(ROOT / plan["data"])},
                checkpoint_sha256=sha256(ROOT / plan["checkpoint"]),
                source_sha256=sha256(ROOT / plan["mpnn_dir"] / "protein_mpnn_utils.py"),
                protocol_sha256=sha256(ROOT / "Analysis/swap173/protocol.json"),
                historical_frozen_sha256=sha256(ROOT / plan["historical_frozen"]),
                code={name: sha256(ROOT / "Code" / name) for name in sources},
                feature_definition="decoder128_identity21_log_probabilities21_placed_logp_entropy_placed_minus_best_margin",
                feature_standardization="none", input_width=173,
                torch=str(torch.__version__), cuda=torch.version.cuda)


def seal_complete(run, signature, expected):
    """Add hashes of the training evidence to the inherited completion record."""
    record = original.verify_complete(run, signature, expected)
    for name in ("config.json", "history.json", "signature.json"):
        key = name.replace(".json", "_sha256")
        actual = sha256(run / name)
        if key in record and record[key] != actual:
            raise ValueError("Completed training evidence changed: " + name)
        record[key] = actual
    write_json(run / "complete.json", record)
    return record


def verify_complete(run, signature, expected):
    record = original.verify_complete(run, signature, expected)
    for name in ("config.json", "history.json", "signature.json"):
        if record.get(name.replace(".json", "_sha256")) != sha256(run / name):
            raise ValueError("Completed training evidence missing or changed: " + name)
    config = json.loads((run / "config.json").read_text())
    if config["input_width"] != 173 or config["feature_standardization"] != "none":
        raise ValueError("Completed head has wrong feature representation")
    if not config.get("head_nonzero_gradient_verified") or config["backbone_digest_before"] != config["backbone_digest_after"]:
        raise ValueError("Completed head lacks frozen-backbone/gradient verification")
    validation = json.loads((run / "validation_metrics.json").read_text())
    history = json.loads((run / "history.json").read_text())
    if record["validation"] != validation["metrics"] or config["best_validation"] != record["validation"]:
        raise ValueError("Completed validation summary disagrees with saved predictions")
    if config["best_epoch"] != record["best_epoch"] or config["epochs_run"] != record["epochs_run"] or len(history) != record["epochs_run"]:
        raise ValueError("Completed training/checkpoint epochs disagree")
    if history[record["best_epoch"] - 1]["validation"] != record["validation"]:
        raise ValueError("Selected checkpoint differs from saved validation history")
    return record


def select_architectures(plan, signature, output):
    runs = {}
    for identity in planned_runs(plan):
        relative = run_id(*identity)
        runs[relative] = verify_complete(output / relative, signature, (*identity, False))
    selected, scores = {}, {}
    for objective in OBJECTIVES:
        metric = "mae" if objective == "regression" else "family_macro_accuracy"
        scores[objective] = {head: statistics.mean(runs[run_id("swap", objective, head, seed)]["validation"][metric]
                                                 for seed in plan["seeds"]) for head in HEADS}
        if not all(math.isfinite(value) for value in scores[objective].values()):
            raise ValueError("Nonfinite validation selection")
        selected[objective] = min(HEADS, key=lambda head: (
            scores[objective][head] if objective == "regression" else -scores[objective][head], HEADS.index(head)))
    result = dict(signature=signature, selected=selected, mean_validation=scores, runs=runs,
                  primary_head="local_mean", primary_objective="ranking",
                  selection="Descriptive validation selection: minimum MAE / maximum family accuracy across seeds; whole-chain breaks ties. Primary local-mean ranking contrast is fixed in advance.",
                  test_opened=False)
    destination = output / "selection.json"
    if destination.exists():
        if json.loads(destination.read_text()) != result:
            raise ValueError("Selection already frozen with different evidence")
    else:
        write_json(destination, result)
    return result


def validate_frozen_parity(recalculated, historical, tolerance=1e-6):
    """Verify identical test identities/targets and score parity before reuse."""
    old = {row["pair_id"]: row for row in historical["predictions"]}
    new = {row["pair_id"]: row for row in recalculated["predictions"]}
    if len(old) != len(historical["predictions"]) or len(new) != len(recalculated["predictions"]) or old.keys() != new.keys():
        raise ValueError("Frozen historical test pair identities differ or duplicate")
    differences = []
    for pair_id, row in new.items():
        prior = old[pair_id]
        for field in ("parent_id", "family", "component", "target", "d", "region_indices", "swapped_indices", "restores_wild_type"):
            if row[field] != prior[field]:
                raise ValueError("Frozen historical test identity/label/mask differs: " + field)
        if not math.isfinite(row["q"]) or not math.isfinite(prior["q"]):
            raise ValueError("Nonfinite frozen reference")
        differences.append(abs(row["q"] - prior["q"]))
        decision = lambda value: 0 if abs(value) <= original.TIE else (1 if value > 0 else -1)
        if decision(row["q"]) != decision(prior["q"]):
            raise ValueError("Frozen historical ranking decisions differ")
    error = max(differences, default=0.)
    if error > tolerance:
        raise ValueError("Frozen historical likelihood scores differ")
    old_metrics = original.summarize_predictions(historical["predictions"], "ranking")
    if old_metrics != historical["metrics"]:
        raise ValueError("Historical frozen metrics do not reproduce")
    return dict(count=len(new), maximum_absolute_score_difference=error, absolute_tolerance=tolerance,
                exact_pair_targets_regions=True, identical_ranking_decisions=True,
                historical_predictions_reused=True)


class FrozenOnAugmented(nn.Module):
    """Keep the old reference calculation while sharing the augmented bank."""
    def __init__(self, projection):
        super().__init__()
        self.frozen = FrozenLogLikelihood(projection)

    def forward(self, vectors, mask):
        return self.frozen(vectors[..., :149], mask)


def after_fit(command, run):
    """Publication failures are recorded for retry without discarding training."""
    if command is None:
        return
    try:
        result = subprocess.run([*command, str(run.resolve())], cwd=ROOT, text=True,
                                capture_output=True, check=False)
        record = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except OSError as error:
        record = dict(returncode=-1, stderr=str(error), stdout="")
    write_json(run / "publication_hook.json", record)
    print(json.dumps(dict(publication_run=str(run), publication_returncode=record["returncode"])), flush=True)


def evaluate_all(plan, signature, dataset, extractor, backend, orders, output, selection):
    results = {}
    selection_hash = sha256(output / "selection.json")
    for identity in planned_runs(plan):
        condition, objective, head_name, seed = identity
        relative = run_id(*identity)
        run = output / relative
        completed = verify_complete(run, signature, (*identity, False))
        destination = run / "test_metrics.json"
        if destination.exists():
            result = json.loads(destination.read_text())
            if result["signature"] != signature or result["head_sha256"] != completed["head_sha256"] or result["selection_sha256"] != selection_hash:
                raise ValueError("Existing partial test results differ")
        else:
            bundle = torch.load(run / "head.pt", map_location=plan["device"], weights_only=True)
            head = build_head(head_name, 173, plan["hidden_width"], plan["attention_heads"]).to(plan["device"])
            head.load_state_dict(bundle["head_state_dict"])
            result = original.evaluate_head(head, dataset["partitions"]["test"], backend, head_name,
                                            objective, plan["orders"], plan["batch_size"])
            result.update(signature=signature, condition=condition, objective=objective, head=head_name, seed=seed,
                          head_sha256=completed["head_sha256"], selection_sha256=selection_hash)
            write_json(destination, result)
        results[relative] = result["metrics"]
    frozen_path = output / "frozen/test_metrics.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["signature"] != signature or frozen["selection_sha256"] != selection_hash:
            raise ValueError("Existing frozen results differ")
    else:
        example = dataset["partitions"]["train"][0]
        pid = example["parent_id"]
        checks = [verify_projection(extractor, backbone_features(dataset["parents"][pid], plan["device"]),
                                    [example["reference_sequence"], example["variant_sequence"]], order)
                  for order in orders[pid]]
        recalculated = original.evaluate_head(FrozenOnAugmented(extractor.model.W_out).to(plan["device"]),
                       dataset["partitions"]["test"], backend, "whole_chain_mean", "ranking", plan["orders"], plan["batch_size"])
        # The historical test file is opened only after the all-fit selection gate.
        historical = json.loads((ROOT / plan["historical_frozen"]).read_text())
        parity = validate_frozen_parity(recalculated, historical)
        frozen = dict(metrics=historical["metrics"], predictions=historical["predictions"],
                      signature=signature, selection_sha256=selection_hash, projection_check=checks,
                      historical_parity=parity, historical_source_sha256=signature["historical_frozen_sha256"],
                      condition="frozen", objective="frozen", head="whole_chain_mean", seed=None,
                      units="dimensionless", score="mean_log_likelihood_variant_minus_reference")
        frozen_path.parent.mkdir(exist_ok=True)
        write_json(frozen_path, frozen)
    results["frozen"] = frozen["metrics"]
    write_json(output / "test_results.json", dict(signature=signature, selection_sha256=selection_hash,
               selected=selection["selected"], primary_head="local_mean", results=results))
    print(json.dumps({name: {key: value.get(key) for key in ("mae", "family_macro_accuracy")}
                      for name, value in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "precache", "train", "select", "evaluate"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--head", choices=HEADS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fit", help="Exact swap/<objective>/<head>/seed-N run ID")
    parser.add_argument("--after-fit-command", help="JSON argv array; each verified fit directory is appended")
    args = parser.parse_args()
    plan = load_plan(args.config)
    runs = planned_runs(plan)
    if args.seed is not None and args.seed not in plan["seeds"]:
        raise ValueError("Seed not prespecified")
    if args.fit and args.fit not in [run_id(*identity) for identity in runs]:
        raise ValueError("Fit not prespecified")
    if args.action != "train" and any((args.fit, args.objective, args.head, args.seed, args.after_fit_command)):
        raise ValueError("Fit filters/publication hook apply only to training")
    command = json.loads(args.after_fit_command) if args.after_fit_command else None
    if command is not None and (not isinstance(command, list) or not command or any(not isinstance(item, str) or not item for item in command)):
        raise ValueError("Publication command must be a nonempty JSON string array")
    selected_runs = [identity for identity in runs if
                     (not args.fit or run_id(*identity) == args.fit) and
                     (not args.objective or identity[1] == args.objective) and
                     (not args.head or identity[2] == args.head) and
                     (args.seed is None or identity[3] == args.seed)]
    if args.action == "train" and not selected_runs:
        raise ValueError("Fit filters select no planned run")
    dataset = load_cohort(plan)
    signature = signature_for(plan)
    output = ROOT / plan["output"]
    if args.action == "check":
        print(json.dumps(dict(counts=EXPECTED_COUNTS, signature=signature, fits=len(runs), no_training_started=True), indent=2))
        return
    if args.action == "select":
        selection = select_architectures(plan, signature, output)
        print(json.dumps(selection["selected"]))
        return
    selection = None
    if args.action == "evaluate":
        if not (output / "selection.json").exists():
            raise ValueError("All twelve fits must be selected before test evaluation")
        selection = select_architectures(plan, signature, output)
        if (output / "test_results.json").exists():
            raise ValueError("Test evaluation already complete")
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(signature=signature, homology=dataset["raw"]["homology"], regions={"swap": dataset["regions"]},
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
        raise ValueError("Raw cache must have 149 channels")
    augmented_extractor = EngineeredDecoder(extractor)
    before = weight_digest(extractor.model)
    orders = {pid: fixed_orders(len(parent["reference_sequence"]), plan["orders"], plan["order_seed"], pid)
              for pid, parent in dataset["parents"].items()}
    identity = dict(weights=before, checkpoint=signature["checkpoint_sha256"], source=signature["source_sha256"],
                    device=plan["device"], coordinate_noise=0, features="final_decoder_plus_actual_identity_float32")
    cache = FeatureCache(ROOT / plan["cache_dir"], extractor, identity,
                         feature_batch_size=plan["feature_batch_size"], memory_entries=0)
    backend = EngineeredFeatureBank(cache, dataset["parents"], orders, plan["device"],
                                   plan["feature_memory_gib"], plan["feature_store_device"], projection=extractor.model.W_out)
    try:
        if args.action == "precache":
            rows = [row for split in ("train", "validation") for row in dataset["partitions"][split]]
            precache(cache, dataset["parents"], rows, orders, plan["device"])
        elif args.action == "train":
            for fit_identity in selected_runs:
                condition, objective, head_name, seed = fit_identity
                run = output / run_id(*fit_identity)
                if (run / "complete.json").exists():
                    verify_complete(run, signature, (*fit_identity, False))
                else:
                    original.fit_one(plan, objective, head_name, seed, dataset, augmented_extractor, backend,
                                     signature, run, resume=args.resume, condition=condition)
                    seal_complete(run, signature, (*fit_identity, False))
                after_fit(command, run)
        else:
            evaluate_all(plan, signature, dataset, extractor, backend, orders, output, selection)
        if weight_digest(extractor.model) != before:
            raise RuntimeError("Frozen backbone changed")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
