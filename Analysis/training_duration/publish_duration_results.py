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
    # All-six gate precedes output creation; only whitelisted validation artifacts are read.
    args.output.mkdir(parents=True)
    for key, complete in completions.items():
        source, previous, destination = run_root / key, original / key, args.output / "runs" / key
        destination.mkdir(parents=True)
        for name in (*complete["artifacts"], "complete.json"):
            shutil.copyfile(source / name, destination / name)
        for name in ("history.json", "validation_metrics.json", "complete.json"):
            shutil.copyfile(previous / name, destination / ("original_" + name))
    shutil.copyfile(ROOT / plan["protocol"], args.output / "protocol.json")
    shutil.copyfile(Path(__file__).with_name("verify_published.py"), args.output / "verify_published.py")
    write(args.output / "signature.json", signature)
    report = derive_report(args.output)
    write(args.output / "report.json", report)
    (args.output / "summary.csv").write_bytes(summary_csv(report).encode())
    files = {p.relative_to(args.output).as_posix(): digest(p) for p in sorted(args.output.rglob("*")) if p.is_file()}
    write(args.output / "manifest.json", dict(schema_version=1, validation_only=True, tests_scored=False,
        files=files, source_runs=completions, collector_sha256=digest(Path(__file__))))
    verify(args.output)
    print(json.dumps(dict(published=str(args.output), means_by_condition=report["means_by_condition"]), indent=2))


if __name__ == "__main__":
    main()
