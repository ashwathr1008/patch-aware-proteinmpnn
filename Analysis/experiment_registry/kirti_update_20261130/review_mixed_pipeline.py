"""Reproduce a bounded CLI smoke check of the pinned mixed-mask source.

No raw dataset, tensors, model, output files, or external code are loaded. The
dataset loader is replaced with a stub so a call before any input read is visible.
This is a source/readiness check, not evidence that a full-mixed run completed.
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def smoke_check(source=HERE / "sources"):
    script = source / "Code/scorer/build_masks.py"
    spec = importlib.util.spec_from_file_location("audited_mixed_masks", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    called = []
    fake_data = types.ModuleType("scorer.data")

    def load_dataset(*args, **kwargs):
        called.append(True)
        raise RuntimeError("Audit stopped at dataset-loader boundary")

    fake_data.load_dataset = load_dataset
    argv = [str(script), "--manifest", "not-opened.json", "--pool", "not-opened-pool.json",
            "--members", "not-opened.csv", "--output", "not-written.json"]
    before_path = list(sys.path)
    try:
        with patch.dict(sys.modules, {"scorer": types.ModuleType("scorer"), "scorer.data": fake_data}), patch.object(sys, "argv", argv):
            try:
                module.main()
            except Exception as error:
                outcome = {"exception_type": type(error).__name__, "message": str(error)}
            else:
                outcome = {"exception_type": None, "message": "Unexpected completion"}
    finally:
        sys.path[:] = before_path
    return {"dataset_loader_called": bool(called), **outcome}


def build():
    observed = smoke_check()
    if observed != {"dataset_loader_called": False, "exception_type": "NameError",
                    "message": "name 'parents' is not defined"}:
        raise ValueError("Pinned-source smoke result changed: " + repr(observed))
    return {
        "source_commit": "3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa",
        "status": "mixed_pipeline_source_added_no_completed_run_artifacts",
        "mask_cli_smoke": observed,
        "findings": [
            {"severity": "blocks_mask_cli", "file": "Code/scorer/build_masks.py",
             "finding": "main imports load_dataset but never calls it; parents and all_pairs are undefined.",
             "suggested_change": "Load the supplied manifest before using parents: _, parents, all_pairs = load_dataset(str(args.manifest))."},
            {"severity": "acceptance_gate_incomplete", "file": "Code/scorer/build_masks.py",
             "finding": "The recorded-mask gate counts missing rows but only rejects mismatches; it does not assert the expected checked-row count. This remains relevant after fixing the earlier CLI failure.",
             "suggested_change": "Reject missing expected rows and require complete expected-mask coverage before publishing a cohort."},
            {"severity": "documented_protocol_difference", "file": "Code/scorer/extract_mixed_features.py",
             "finding": "The new extractor explicitly keeps decoder states from the first fixed decoding order plus order-averaged engineered features, and uses swap_orders_v1. The full-mixed specification requested averaging head predictions across orders; the corrected pilot used stability_orders_v1.",
             "interpretation": "Document and resolve the feature/order protocol before treating a new run as a reproduction of the earlier corrected pilot."},
        ],
        "limits": ["Source smoke check only; no training, inference, or full-pool regeneration performed.",
                   "No claim about unpushed fixes or jobs on Kirti's computer.",
                   "Copied upstream sources are preserved without edits."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(build(), indent=2) + "\n").encode()
    output = HERE / "mixed_pipeline_review.json"
    if args.write:
        output.write_bytes(raw)
    elif output.read_bytes() != raw:
        raise ValueError("Published mixed pipeline review differs")
    print(json.dumps({"verified": not args.write, "mask_cli": "NameError before dataset loader", "new_training": False}))


if __name__ == "__main__":
    main()
