"""Publish existing corrected CPU predictions; never launches inference."""
import argparse
import json
from pathlib import Path

from bench_common import HERE, ROOT, digest, input_state, json_bytes, read_json, relative
from evaluate_thermo import analyze, write_outputs


def publish(run, overlap_summary=None):
    if not run.is_relative_to(HERE) or not (run / "run_record.json").is_file():
        raise ValueError("A completed corrected benchmark run is required")
    record = read_json(run / "run_record.json")
    if record["limited_smoke_run"] or record["status"] not in ("complete", "complete_with_failures"):
        raise ValueError("Cannot publish smoke/incomplete results as full benchmark")
    input_record, _, _ = input_state()
    if overlap_summary is None:
        snapshot = dict(status="checkpoint_specific_overlap_unresolved", unseen_protein_eligible=False,
                        evidence_directory="Analysis/thermompnn_overlap", note="Unknown overlap is not evidence of clean evaluation.")
        audit = None
    else:
        snapshot = read_json(overlap_summary)
        audit = dict(source=relative(overlap_summary), sha256=digest(overlap_summary))
    (HERE / "overlap_snapshot.json").write_bytes(json_bytes(snapshot))
    names = ["protocol.json", "inputs/manifest.json", "inputs/head_results_manifest.json", "overlap_snapshot.json", "native_validation.json"]
    names += [str((run / name).relative_to(HERE)).replace("\\", "/") for name in ("run_record.json", "predictions.csv", "failures.json")]
    publication = dict(schema_version=1, run_directory=str(run.relative_to(HERE)).replace("\\", "/"),
        files={name: digest(HERE / name) for name in names}, overlap_source=audit,
        code_sha256={name: digest(HERE / name) for name in ("bench_common.py", "prepare_inputs.py", "infer_cpu.py", "evaluate_thermo.py", "publish_results.py", "verify_published.py")},
        shared_metric_sha256=digest(HERE.parent / "local_heads/local_metrics.py"),
        preserved_head_results="Analysis/full_local_heads and Analysis/local_heads; all source hashes verified and files unchanged.",
        requirements="Python standard library and committed benchmark/prior result tables only; no checkpoints, Torch, vendor checkout or full dataset required for verification.")
    (HERE / "publication_manifest.json").write_bytes(json_bytes(publication))
    report, parents, families = analyze()
    write_outputs(report, parents, families)
    return dict(status=report["status"], full=report["cohorts"]["full"]["complete_case_pairs"],
                screened=report["cohorts"]["screened"]["complete_case_pairs"], parity=report["legacy_parity"]["tolerance_passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "results/member1_full")
    parser.add_argument("--overlap-summary", type=Path)
    args = parser.parse_args()
    print(json.dumps(publish(args.run.resolve(), args.overlap_summary.resolve() if args.overlap_summary else None), indent=2))
