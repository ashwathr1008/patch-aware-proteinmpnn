"""Frozen full-chain log likelihood from the exact cached decoder features.

The cached first H channels are the input to ProteinMPNN's W_out projection;
the remaining 21 channels encode the actual residue. No learned head is used.
Sequence scores are mean log probabilities, so larger means more compatible.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FrozenLogLikelihood(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.register_buffer("weight", projection.weight.detach().clone())
        self.register_buffer("bias", projection.bias.detach().clone())

    def forward(self, features, mask):
        width = self.weight.shape[1]
        if features.shape[-1] != width + self.weight.shape[0]:
            raise ValueError("Cache width differs from frozen output projection")
        if bool((mask.sum(1) <= 0).any()):
            raise ValueError("Cannot score an empty chain")
        logits = F.linear(features[..., :width], self.weight, self.bias)
        log_probabilities = F.log_softmax(logits, dim=-1)
        identities = features[..., width:]
        residue_scores = (log_probabilities * identities).sum(-1)
        return (residue_scores * mask).sum(1) / mask.sum(1)


@torch.no_grad()
def verify_projection(extractor, features, sequences, order):
    """Compare cached-state projection with the upstream forward output."""
    observed = []
    hook = extractor.model.register_forward_hook(
        lambda _module, _args, output: observed.append(output.detach().clone()))
    try:
        vectors, mask = extractor(features, sequences, order)
    finally:
        hook.remove()
    if len(observed) != 1:
        raise ValueError("Expected exactly one upstream forward output")
    direct = (observed[0] * vectors[..., extractor.model.W_out.in_features:]).sum(-1)
    direct = (direct * mask).sum(1) / mask.sum(1)
    projected = FrozenLogLikelihood(extractor.model.W_out)(vectors, mask)
    error = float((direct - projected).abs().max())
    if not torch.allclose(direct, projected, rtol=1e-6, atol=1e-6):
        raise ValueError("Frozen log-likelihood projection disagrees with upstream")
    return {"maximum_absolute_error": error, "sequences": len(sequences),
            "verified_against": "upstream ProteinMPNN.forward log probabilities"}


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    from baseline.run_baseline import sha256
    from scorer.cache import FeatureCache
    from scorer.data import backbone_features, fixed_orders
    from scorer.predictor import load_backbone, weight_digest
    from scorer.train_family_heads import MemoryFeatureBank, write_json
    from scorer.train_local_heads import (ROOT, annotate_dataset, load_plan,
                                          select_architectures, signature_for)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    plan = load_plan(args.config)
    signature = signature_for(plan)
    output = ROOT / plan["output"]
    selection_hash = None
    if args.split == "test":
        if not (output / "selection.json").exists():
            raise ValueError("Freeze all validation selections before frozen test scoring")
        select_architectures(plan, signature, output)
        selection_hash = sha256(output / "selection.json")
    destination = output / f"frozen_{args.split}_predictions.csv"
    record_path = output / f"frozen_{args.split}_record.json"
    if destination.exists() or record_path.exists():
        raise ValueError("Frozen result already exists; verify it rather than overwrite")
    dataset = annotate_dataset(ROOT / plan["data"])
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor, _ = load_backbone(ROOT / plan["mpnn_dir"], ROOT / plan["checkpoint"], plan["device"])
    before = weight_digest(extractor.model)
    orders = {pid: fixed_orders(len(parent["reference_sequence"]), plan["orders"], plan["order_seed"], pid)
              for pid, parent in dataset["parents"].items()}
    train_example = dataset["partitions"]["train"][0]
    pid = train_example["parent_id"]
    checks = [verify_projection(extractor, backbone_features(dataset["parents"][pid], plan["device"]),
                                [train_example["reference_sequence"], train_example["variant_sequence"]], order)
              for order in orders[pid]]
    identity = dict(weights=before, checkpoint=signature["checkpoint_sha256"], source=signature["source_sha256"],
                    device=plan["device"], coordinate_noise=0, features="final_decoder_plus_actual_identity_float32")
    cache = FeatureCache(ROOT / plan["cache_dir"], extractor, identity,
                         feature_batch_size=plan["feature_batch_size"], memory_entries=0)
    backend = MemoryFeatureBank(cache, dataset["parents"], orders, plan["device"],
                                plan["feature_memory_gib"], plan["feature_store_device"])
    head = FrozenLogLikelihood(extractor.model.W_out).to(plan["device"]).eval()
    predictions = []
    try:
        with torch.no_grad():
            rows = dataset["partitions"][args.split]
            for start in range(0, len(rows), plan["batch_size"]):
                batch = rows[start:start + plan["batch_size"]]
                # Shared backend returns variant minus reference. Negate ONCE
                # to make canonical q positive when reference is preferred.
                values = -torch.stack([backend.predict(head, batch, [index] * len(batch))
                                       for index in range(plan["orders"])]).mean(0)
                for row, value in zip(batch, values.cpu().tolist()):
                    predictions.append(dict(pair_id=row["pair_id"], parent_id=row["parent_id"],
                                            target=row["target"], q_frozen=value))
        if before != weight_digest(extractor.model):
            raise RuntimeError("Frozen backbone changed")
        output.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("pair_id", "parent_id", "target", "q_frozen"))
            writer.writeheader()
            writer.writerows(predictions)
        write_json(record_path, dict(signature=signature, split=args.split, count=len(predictions),
                                     selection_sha256=selection_hash, predictions_sha256=sha256(destination),
                                     code_sha256=sha256(Path(__file__)), projection_checks=checks,
                                     orientation="logP(reference)-logP(variant); positive prefers reference",
                                     units="mean log probability per residue (nats)",
                                     orders=plan["orders"], backbone_unchanged=True, cache_statistics=cache.stats))
        print(json.dumps(dict(split=args.split, predictions=str(destination), count=len(predictions),
                              maximum_projection_error=max(check["maximum_absolute_error"] for check in checks))))
    finally:
        cache.close()


if __name__ == "__main__":
    main()
