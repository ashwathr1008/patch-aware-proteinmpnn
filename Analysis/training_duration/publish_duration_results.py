"""Collect all six completed validation-only continuations into a portable bundle."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scorer import continue_family_heads as training
import torch
from verify_published import derive_report, digest, summary_csv, verify


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def copy_text_lf(source, destination):
    destination.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))


def public_complete(complete):
    return {k: complete[k] for k in ("model", "seed", "epochs_run", "best_epoch", "best_validation_mae",
                                   "tests_scored", "original_prefix_unchanged", "original_updates", "total_updates")}


def public_config(config):
    return {k: config[k] for k in ("model", "seed", "input_width", "hidden_width", "batch_size", "order_seed",
        "order_count", "lr", "weight_decay", "loss", "optimizer", "units", "sign_convention", "prediction",
        "best_epoch", "best_validation_mae", "epochs_run", "maximum_epochs", "early_stopping_enabled",
        "test_used_for_selection", "checkpoint_sha256", "dataset_sha256", "backbone_digest_before", "backbone_digest_after")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "Code/scorer/run_family_continuation.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "published")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a fresh publication directory")
    plan = training.load_plan(args.config)
    _settings, _datasets, _orders, signature = training.prepare(plan)
    run_root = ROOT / plan["output"]
    original = ROOT / plan["source_root"] / plan["source_output"]
    completions = {f"{model}/seed-{seed}": training.verify_complete(run_root / model / f"seed-{seed}", signature)
                   for model, seed in training.REGISTRY}
    tensor_changes = {}
    for key, complete in completions.items():
        path = run_root / key
        last = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        head = torch.load(path / "head.pt", map_location="cpu", weights_only=True)
        if last["signature"] != signature or last["epoch"] != 30 or last["history"] != training.read_json(path / "history.json"):
            raise ValueError("Final optimizer checkpoint epoch/history/signature differs")
        if not training.state_equal(head["head_state_dict"], last["best_state"]) or head["config"] != training.read_json(path / "config.json"):
            raise ValueError("Selected head checkpoint/config differs from saved best state")
        if last["best_validation"] != training.read_json(path / "validation_metrics.json"):
            raise ValueError("Selected validation predictions differ from saved best state")
        if last["stopping"]["best_epoch"] != complete["best_epoch"] or last["stopping"]["best"] != complete["best_validation_mae"]:
            raise ValueError("Selected validation metadata differs")
        if {int(s["step"].item()) for s in last["optimizer_state_dict"]["state"].values()} != {18990}:
            raise ValueError("Final optimizer update counters differ")
        original_head = torch.load(original / key / "head.pt", map_location="cpu", weights_only=True)
        tensor_changes[key] = not training.state_equal(head["head_state_dict"], original_head["head_state_dict"])
        if tensor_changes[key] != (complete["best_epoch"] > 9):
            raise ValueError("Selected epoch and actual learned tensor state change disagree")
    # All-six gate precedes output creation; only whitelisted validation artifacts are read.
    args.output.mkdir(parents=True)
    registry = {}
    for key, complete in completions.items():
        source, previous, destination = run_root / key, original / key, args.output / "runs" / key
        destination.mkdir(parents=True)
        for name in ("history.json", "validation_metrics.json"):
            copy_text_lf(source / name, destination / name)
        for name in ("history.json", "validation_metrics.json"):
            copy_text_lf(previous / name, destination / ("original_" + name))
        metadata = public_complete(complete)
        write(destination / "complete.json", metadata)
        write(destination / "config.json", public_config(training.read_json(source / "config.json")))
        registry[key] = dict(completion=metadata, source_artifact_sha256=signature["source_runs"][key]["files"],
            continuation_artifact_sha256={**complete["artifacts"], "complete.json": digest(source / "complete.json")},
            original_state_validated=True, continuation_optimizer_and_selected_state_validated=True,
            selected_tensor_state_changed=tensor_changes[key],
            public_evidence_sha256={f: digest(destination / f) for f in ("history.json", "validation_metrics.json",
                "original_history.json", "original_validation_metrics.json")})
    shutil.copyfile(ROOT / plan["protocol"], args.output / "protocol.json")
    shutil.copyfile(Path(__file__).with_name("verify_published.py"), args.output / "verify_published.py")
    old = signature["original_signature"]
    write(args.output / "signature.json", dict(schema_version=1, source_epoch=plan["source_epoch"], target_epoch=plan["target_epoch"],
        protocol_sha256=signature["protocol_sha256"], code=signature["code"], original_code=old["code"],
        datasets=old["datasets"], checkpoint_sha256=old["checkpoint_sha256"],
        proteinmpnn_source_sha256=old["proteinmpnn_source_sha256"], torch=old["torch"], cuda=old["cuda"],
        raw_signature_sha256=digest(run_root / "swap/seed-137/signature.json"),
        original_signature_sha256=digest(original / "swap/seed-137/signature.json")))
    report = derive_report(args.output)
    write(args.output / "report.json", report)
    (args.output / "summary.csv").write_bytes(summary_csv(report).encode())
    files = {p.relative_to(args.output).as_posix(): digest(p) for p in sorted(args.output.rglob("*")) if p.is_file()}
    write(args.output / "manifest.json", dict(schema_version=1, validation_only=True, tests_scored=False,
        files=files, source_runs=registry, collector_sha256=digest(Path(__file__)),
        text_normalization="Public evidence preserves source JSON values and normalizes CRLF to LF; raw source and public file hashes are recorded separately.",
        checkpoint_policy="Raw checkpoints and machine-specific provenance remain in ignored Results; source SHA registries and collector state checks are published."))
    verify(args.output)
    print(json.dumps(dict(published=str(args.output), means_by_condition=report["means_by_condition"]), indent=2))


if __name__ == "__main__":
    main()
