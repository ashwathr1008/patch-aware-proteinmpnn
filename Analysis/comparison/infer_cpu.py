"""Explicitly bounded CPU inference; --all is required for the complete benchmark."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess
import time

import bootstrap
from cpu_adapter import CPUModel, file_hash
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    extent = parser.add_mutually_exclusive_group(required=True)
    extent.add_argument("--limit", type=int, help="Attempt only the first N frozen test pairs")
    extent.add_argument("--all", action="store_true", help="Explicitly attempt every frozen test pair")
    parser.add_argument("--mode", choices=("epistatic", "additive", "both"), default="both")
    parser.add_argument("--members", type=int, nargs="+", default=[1])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repo", type=Path, default=bootstrap.PROJECT / "ThermoMPNN-D")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory within Analysis/comparison")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(bootstrap.HERE) or output.exists():
        parser.error("Use a fresh output directory inside Analysis/comparison")
    if (args.limit is not None and args.limit < 1) or args.batch_size < 1 or args.threads < 1:
        parser.error("Limit, batch size and threads must be positive")
    if not args.members or len(set(args.members)) != len(args.members) or set(args.members) - {1, 2, 3}:
        parser.error("Members must be unique selections from 1 2 3")
    torch.set_num_threads(args.threads)
    torch.manual_seed(137)
    inputs = bootstrap.HERE / "inputs"
    with (inputs / "common_swap_test.csv").open(newline="", encoding="utf-8") as stream:
        all_rows = list(csv.DictReader(stream))
    selected = all_rows if args.all else all_rows[:args.limit]
    if not selected:
        raise ValueError("Empty selected test")
    parents = {p["parent_id"]: p for p in json.loads((inputs / "parents.json").read_text())}
    groups = defaultdict(list)
    for row in selected:
        if row["parent_sequence"] != parents[row["parent_id"]]["reference_sequence"]:
            raise ValueError("Parent sequence mismatch")
        groups[row["parent_id"]].append(row)
    # Hash the upstream working tree, not just HEAD, to verify it remains untouched.
    before_status = subprocess.check_output(["git", "-c", f"safe.directory={args.repo.resolve().as_posix()}", "-C", str(args.repo), "status", "--porcelain"], text=True)
    output.mkdir(parents=True)
    predictions, failures, registry = [], [], []
    started = time.monotonic()
    for mode in (("epistatic", "additive") if args.mode == "both" else (args.mode,)):
        models = [CPUModel(args.repo, mode, member) for member in args.members]
        registry.extend(model.metadata for model in models)
        for pid, group in sorted(groups.items()):
            parent = parents[pid]
            try:
                member_rows = [model.predict_pairs(parent, bootstrap.HERE / parent["pdb_path"], group, args.batch_size) for model in models]
                for i, row in enumerate(group):
                    reference = sum(result[i]["reference_anchor_ddg"] for result in member_rows) / len(models)
                    variant = sum(result[i]["variant_anchor_ddg"] for result in member_rows) / len(models)
                    predictions.append({"pair_id": row["pair_id"], "parent_id": pid, "mode": mode,
                        "members": ":".join(map(str, args.members)), "reference_anchor_ddg": reference,
                        "variant_anchor_ddg": variant, "prediction_ddg_kcal_mol": variant - reference,
                        "experimental_ddg_kcal_mol": row["experimental_ddg_kcal_mol"],
                        "member_predictions": json.dumps([result[i] for result in member_rows])})
            except (ValueError, RuntimeError, KeyError) as error:
                failures.extend({"pair_id": row["pair_id"], "parent_id": pid, "mode": mode, "error": str(error)} for row in group)
            print(json.dumps({"mode": mode, "parent": pid, "completed_rows": len(predictions), "failure_rows": len(failures)}), flush=True)
        for model in models:
            model.verify_unchanged()
        del models
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["pair_id", "parent_id", "mode", "members", "reference_anchor_ddg", "variant_anchor_ddg",
                  "prediction_ddg_kcal_mol", "experimental_ddg_kcal_mol", "member_predictions"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    (output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    after_status = subprocess.check_output(["git", "-c", f"safe.directory={args.repo.resolve().as_posix()}", "-C", str(args.repo), "status", "--porcelain"], text=True)
    if before_status != after_status:
        raise RuntimeError("Upstream checkout changed during inference")
    report = {"status": "complete" if not failures else "complete_with_failures", "limited_smoke_run": not args.all,
              "attempted_pairs_per_mode": len(selected), "prediction_rows": len(predictions), "failure_rows": len(failures),
              "device": "cpu", "threads": args.threads, "batch_size": args.batch_size,
              "elapsed_seconds": time.monotonic() - started, "models": registry,
              "test_input_sha256": file_hash(inputs / "common_swap_test.csv"),
              "native_decoder_masks_preserved": True, "upstream_checkout_unchanged": True, "weights_unchanged": True,
              "output_filters": "none: no stability threshold, distance cutoff or disulfide penalty",
              "single_endpoint_policy": "native Siamese zero-second-embedding path for epistatic; native single model for additive",
              "experimental_labels_used_as_model_inputs": False,
              "overlap_status": "unverified; descriptive predictions only; not an unseen-protein claim"}
    (output / "run_record.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
