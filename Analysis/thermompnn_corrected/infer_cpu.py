"""Bounded CPU-only corrected benchmark using the unchanged native adapter."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from bench_common import HERE, ROOT, csv_bytes, digest, input_state, json_bytes, read_json, relative, save_checked


def predict_model(model, rows, parents, batch_size, progress=None):
    groups, predictions, failures = defaultdict(list), [], []
    for row in rows:
        if row["supported_by_mutation_count"] != "True":
            failures.append(dict(pair_id=row["pair_id"], parent_id=row["parent_id"], mode=model.mode,
                                 reason=row["preflight_failure_reason"]))
        else:
            groups[row["parent_id"]].append(row)
    for pid, group in sorted(groups.items()):
        parent = parents[pid]
        if any(row["parent_sequence"] != parent["reference_sequence"] for row in group):
            raise ValueError("Input parent identity differs")
        # Do not give the adapter experimental targets or uncertainty flags.
        native_rows = [{key: row[key] for key in ("pair_id", "reference_sequence", "variant_sequence")} for row in group]
        try:
            result = model.predict_pairs(parent, HERE / parent["pdb_path"], native_rows, batch_size)
            if len(result) != len(group) or {row["pair_id"] for row in result} != {row["pair_id"] for row in group}:
                raise ValueError("Native adapter coverage differs")
            by_id = {row["pair_id"]: row for row in result}
            for row in group:
                values = by_id[row["pair_id"]]
                predictions.append(dict(pair_id=row["pair_id"], parent_id=pid, mode=model.mode, member=1,
                    reference_anchor_ddg=values["reference_anchor_ddg"], variant_anchor_ddg=values["variant_anchor_ddg"],
                    prediction=values["prediction_ddg_kcal_mol"], target=row["target"]))
        except (ValueError, RuntimeError, KeyError) as error:
            failures.extend(dict(pair_id=row["pair_id"], parent_id=pid, mode=model.mode,
                                 reason=type(error).__name__ + ": " + str(error).replace(str(ROOT), "<repository>")) for row in group)
        if progress:
            progress(dict(mode=model.mode, parent=pid, predicted=len(predictions), failed=len(failures)))
    model.verify_unchanged()
    return predictions, failures


def run(repo, deps, output, limit=None):
    if output.exists() or not output.is_relative_to(HERE):
        raise ValueError("Use a fresh output directory under Analysis/thermompnn_corrected")
    manifest, all_rows, parent_rows = input_state()
    protocol = read_json(HERE / "protocol.json")
    settings = protocol["inference"]
    selected = all_rows if limit is None else all_rows[:limit]
    if not selected:
        raise ValueError("No input pairs selected")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(deps))
    sys.path.insert(0, str(HERE.parent / "comparison"))
    from cpu_adapter import CPUModel
    import torch
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    parents = {row["parent_id"]: row for row in parent_rows}
    git = ["git", "-c", "safe.directory=" + repo.as_posix(), "-C", str(repo)]
    before_status = subprocess.check_output(git + ["status", "--porcelain"], text=True)
    tracked_changes = subprocess.check_output(git + ["diff", "HEAD", "--name-only"], text=True)
    if tracked_changes.strip():
        raise ValueError("Pinned upstream checkout has modified tracked files")
    names = subprocess.check_output(git + ["ls-files", "*.py"], text=True).splitlines()
    source_hashes = {name: digest(repo / name) for name in names}
    models, predictions, failures = [], [], []
    output.mkdir(parents=True)
    started = time.monotonic()
    for mode in protocol["modes"]:
        model = CPUModel(repo, mode=mode, member=1)
        if model.metadata["checkpoint_sha256"] != protocol["expected_checkpoint_sha256"][mode] or model.metadata["base_checkpoint_sha256"] != protocol["base_checkpoint_sha256"]:
            raise ValueError("Released checkpoint differs from prespecified legacy member1")
        models.append(dict(model.metadata, checkpoint=relative(model.checkpoint)))
        values, errors = predict_model(model, selected, parents, settings["batch_size"], lambda row: print(json.dumps(row), flush=True))
        predictions.extend(values)
        failures.extend(errors)
        del model
    if before_status != subprocess.check_output(git + ["status", "--porcelain"], text=True) or any(digest(repo / name) != expected for name, expected in source_hashes.items()):
        raise ValueError("Upstream source changed during inference")
    fields = ["pair_id", "parent_id", "mode", "member", "reference_anchor_ddg", "variant_anchor_ddg", "prediction", "target"]
    save_checked(output / "predictions.csv", csv_bytes(predictions, fields))
    save_checked(output / "failures.json", json_bytes(failures))
    record = dict(status="complete" if not failures else "complete_with_failures", limited_smoke_run=limit is not None,
        attempted_pairs_per_mode=len(selected), prediction_rows=len(predictions), failure_rows=len(failures),
        device="cpu", threads=settings["threads"], batch_size=settings["batch_size"], elapsed_seconds=time.monotonic()-started,
        models=models, upstream_repository=relative(repo), upstream_python_sha256=source_hashes,
        protocol_sha256=digest(HERE / "protocol.json"), input_manifest_sha256=digest(HERE / "inputs/manifest.json"),
        head_results_manifest_sha256=digest(HERE / "inputs/head_results_manifest.json"),
        adapter_sha256=digest(HERE.parent / "comparison/cpu_adapter.py"), runner_sha256=digest(Path(__file__)),
        prediction_sha256=digest(output / "predictions.csv"), failure_sha256=digest(output / "failures.json"),
        native_decoder_masks_preserved=True, upstream_checkout_unchanged=True, weights_unchanged=True,
        experimental_labels_used_as_model_inputs=False, output_filters="none", overlap_status="unknown_pending_separate_checkpoint_audit",
        claim="Descriptive internal benchmark; previously inspected test labels, differing supervised training data, no clean external-validation claim.")
    save_checked(output / "run_record.json", json_bytes(record))
    print(json.dumps(record, indent=2), flush=True)
    return 0 if not failures else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    extent = parser.add_mutually_exclusive_group(required=True)
    extent.add_argument("--all", action="store_true")
    extent.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Positive smoke limit required")
    raise SystemExit(run(args.repo.resolve(), args.deps.resolve(), args.output.resolve(), args.limit))
