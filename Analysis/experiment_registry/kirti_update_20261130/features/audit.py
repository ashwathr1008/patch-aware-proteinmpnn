"""Audit newly published run metadata against packaged declared-driver sources.

Standard library only. No model imports, inference, Git, network or local discovery.
The original feature audit remains a dated observation and is never rewritten.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COMMIT = "3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa"
ARMS = ("a149", "b173", "c152", "d25", "d25-stepcoupled", "d50",
        "d50-stepcoupled", "e128", "s3", "s24")
META = Path("Analysis/three_heads_rerun/runs")
EXPECTED = {
    "a149": ("23a7186", 149, 64, 1.0, ""),
    "b173": ("23a7186", 173, 64, 1.0, ""),
    "c152": ("d132e4b", 152, 64, 1.0, "c152"),
    "d25": ("d132e4b", 173, 64, .25, ""),
    "d25-stepcoupled": ("23a7186", 173, 64, .25, ""),
    "d50": ("d132e4b", 173, 64, .5, ""),
    "d50-stepcoupled": ("23a7186", 173, 64, .5, ""),
    "e128": ("23a7186", 173, 128, 1.0, ""),
    "s3": ("62895dc", 3, 64, 1.0, "s3"),
    "s24": ("62895dc", 24, 64, 1.0, "s24"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identity(raw):
    return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                git_blob_sha1=hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest())


def verify_bytes(path, record):
    raw = path.read_bytes()
    require(all(identity(raw)[k] == record[k] for k in ("sha256", "bytes", "git_blob_sha1")),
            "Source bytes differ: " + str(path.name))
    return raw


def constant(node, known):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return known[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [constant(v, known) for v in node.elts]
    if isinstance(node, ast.Dict):
        return {constant(k, known): constant(v, known) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return constant(node.left, known) + constant(node.right, known)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [constant(a, known) for a in node.args]
        if node.func.id == "list":
            return list(*args)
        if node.func.id == "range":
            return range(*args)
    raise ValueError("Unsupported literal channel expression")


def source_semantics(text):
    tree, known = ast.parse(text), {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("STATE_CHANNELS", "IDENTITY_CHANNELS", "NESTING_CHANNEL", "CHANNEL_SETS")):
            known[node.targets[0].id] = constant(node.value, known)
    fit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fit")
    steps = [n.value for n in ast.walk(fit) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "steps" for t in n.targets)]
    require(len(steps) == 1, "Ambiguous source steps rule")
    expression = ast.unparse(steps[0])
    require(expression in ("max(1, min(args.max_steps, len(train_rows) // args.batch_size))",
                           "max(1, args.max_steps)"), "Unrecognized source steps rule")
    return dict(channels=known.get("CHANNEL_SETS", {}), steps_expression=expression,
                steps_coupled_to_train_count="min(" in expression,
                original_index_standardization=any(isinstance(n, ast.FunctionDef) and n.name == "is_continuous" for n in tree.body))


def validate_arm(arm, summary, record, semantics):
    driver, width, hidden, fraction, channels = EXPECTED[arm]
    config = summary["config"]
    require(record["config"] == config and record["runs"] == summary["runs"], "Summary/run-record mismatch: " + arm)
    require(record["driver_commit"] == driver, "Unexpected declared driver: " + arm)
    require(config.get("channels", "") == channels and config["hidden"] == hidden
            and config["train_fraction"] == fraction, "Feature/training config mismatch: " + arm)
    if channels:
        selected = semantics["channels"][channels]
    else:
        selected = list(range(width))
    require(len(selected) == width, "Input width mismatch: " + arm)
    heads = config["heads"].split(",")
    seeds = [int(s) for s in config["seeds"].split(",")]
    require(config["folds"] == 8 and config["fold_seed"] == 7 and seeds == [7, 17, 27], "Fold/seed config mismatch: " + arm)
    require(summary["contrasts"] == record["cohort_contrasts"] == 68273
            and summary["domains"] == 208 and summary["families"] == 84, "Reported cohort differs: " + arm)
    expected_heads = ["whole_chain_mean", "local_mean"] + (["local_attention"] if arm in ("a149", "b173", "c152", "s3", "s24") else [])
    require(heads == expected_heads and set(summary["heads"]) == set(heads), "Head list differs: " + arm)
    expected_grid = set(itertools.product(heads, range(8), seeds))
    runs = summary["runs"]
    grid = [(r["head"], r["fold"], r["seed"]) for r in runs]
    require(len(grid) == len(set(grid)) and set(grid) == expected_grid, "Incomplete/duplicate fit-record grid: " + arm)
    observed_steps, total_updates, selected, epochs = set(), 0, [], []
    test_by_fold, train_by_seed = {}, {}
    for run in runs:
        parameters = width*hidden + hidden*hidden + 3*hidden
        if run["head"] == "local_attention":
            require(hidden == 64, "Unexpected attention width")
            parameters += 12608
        require(run["parameters"] == parameters, "Parameter count disagrees with selected features: " + arm)
        require(1 <= run["selected_epoch"] <= run["epochs_run"] <= config["epochs"], "Invalid epoch record: " + arm)
        require(run["epochs_run"] == config["epochs"] or run["epochs_run"]-run["selected_epoch"] == config["patience"], "Stopping record inconsistent: " + arm)
        require(run["train"] > 0 and run["test"] > 0 and run["train_fraction"] == fraction, "Invalid fit counts: " + arm)
        require(test_by_fold.setdefault(run["fold"], run["test"]) == run["test"], "Per-fold test counts differ: " + arm)
        require(train_by_seed.setdefault((run["fold"],run["seed"]),run["train"]) == run["train"], "Matched heads have different train counts: " + arm)
        for field in ("val_family_macro_accuracy", "test_family_macro_accuracy"):
            require(math.isfinite(run[field]) and 0 <= run[field] <= 1, "Invalid reported accuracy: " + arm)
        steps = max(1, min(config["max_steps"], run["train"]//config["batch_size"])) if semantics["steps_coupled_to_train_count"] else max(1, config["max_steps"])
        require("steps_per_epoch" not in run or run["steps_per_epoch"] == steps, "Recorded/source step count mismatch: " + arm)
        observed_steps.add(steps)
        total_updates += steps*run["epochs_run"]
        selected.append(run["selected_epoch"]); epochs.append(run["epochs_run"])
    require(sum(test_by_fold.values()) == 68273, "Fold test counts do not partition reported cohort: " + arm)
    if fraction == 1:
        require(all(count == 68273-test_by_fold[fold]-test_by_fold[(fold+1)%8]
                    for (fold, seed), count in train_by_seed.items()), "Full train count disagrees with rotating validation: " + arm)
    return dict(declared_driver=driver, source_defined_feature_width=width, original_channel_indices=
                semantics["channels"][channels] if channels else list(range(width)), hidden_width=hidden,
                source_standardization="original channel index; all S3/S24 channels continuous" if semantics["original_index_standardization"] else "state and appended continuous columns; identity unscaled",
                actual_published_config=True, complete_unique_fit_record_grid=True, fit_records=len(runs),
                heads=heads, seeds=seeds, folds=8, train_fraction=fraction,
                reported_parameter_counts={h: sorted({r["parameters"] for r in runs if r["head"] == h}) for h in heads},
                source_derived_steps_per_epoch=sorted(observed_steps), steps_explicitly_recorded=all("steps_per_epoch" in r for r in runs),
                source_derived_total_optimizer_updates=total_updates, optimizer_execution_independently_verified=False,
                selected_epoch_range=[min(selected),max(selected)], epochs_run_range=[min(epochs),max(epochs)],
                declared_input_sha256=record["input_sha256"], input_tensor_bytes_verified=False,
                declared_decoding_orders=record["decoding_orders"], extraction_order_provenance_verified=False,
                reported_fold_assignment_verified=record["fold_assignment_verified"],
                reported_metrics=summary["heads"], frozen_metrics=summary["frozen"])


def derive(sources):
    manifest = load(sources / "manifest.json")
    require(manifest["source_commit"] == COMMIT, "Unexpected publication commit")
    files = {r["path"]:r for r in manifest["files"]}
    extras = load(HERE / "source_extras/manifest.json")
    semantics, source_evidence = {}, []
    for row in extras["files"]:
        text = verify_bytes(ROOT / row["path"], row).decode()
        semantics[row["source_commit"][:7]] = source_semantics(text)
        source_evidence.append(row)
    for row in extras["common_source_identity_checks"]:
        verify_bytes(ROOT / row["snapshot_path"], row)
    results, summaries, records, input_evidence = {}, {}, {}, []
    for arm in ARMS:
        values = []
        for name in ("summary.json", "run_record.json"):
            path = (META / arm / name).as_posix()
            row = files[path]
            values.append(json.loads(verify_bytes(sources / path, row)))
            input_evidence.append(row)
        summary, record = values
        summaries[arm], records[arm] = summary, record
        results[arm] = validate_arm(arm, summary, record, semantics[record["driver_commit"]])
        results[arm]["prediction_file_present"] = (META / arm / "predictions.csv.gz").as_posix() in files
    prediction_path = (META / "s3/predictions.csv.gz").as_posix()
    verify_bytes(sources / prediction_path, files[prediction_path])
    input_evidence.append(files[prediction_path])
    for key in ("lengths", "contrasts", "frozen"):
        require(len({r["input_sha256"][key] for r in records.values()}) == 1, "Declared common input hashes differ: " + key)
    require(len({r["input_sha256"]["states"] for a,r in records.items() if a != "a149"}) == 1, "Declared fullchain2 tensor hashes differ")
    require(records["a149"]["input_sha256"]["states"] != records["b173"]["input_sha256"]["states"], "149/173 declared tensor hash unexpectedly identical")
    require(all(r["fold_assignment"] == records["s3"]["fold_assignment"] for r in records.values()), "Recorded fold assignments differ across arms")
    old_path = ROOT / "Analysis/experiment_registry/sources/kirti/endpoints.json"
    old = load(old_path)
    for arm, endpoint in old["arms"].items():
        require(all(entry["learned"] == summaries[arm]["heads"][head] and entry["frozen"] == summaries[arm]["frozen"]
                    for head,entry in endpoint["heads"].items()), "New summary changes prior reported aggregates: " + arm)
    differences = []
    for fraction in ("d25", "d50"):
        for head in summaries[fraction]["heads"]:
            a = summaries[fraction]["heads"][head]["per_domain_spearman"]["median"]
            b = summaries[fraction+"-stepcoupled"]["heads"][head]["per_domain_spearman"]["median"]
            differences.append(dict(arm=fraction,head=head,matched_step_median_spearman=a,
                step_coupled_median_spearman=b,difference=a-b))
    report = dict(source_commit=COMMIT, scope="Published config/fit-record and declared-source consistency audit; no model execution",
        arms=results, total_fit_records=sum(v["fit_records"] for v in results.values()),
        common_declared_input_hashes=True, common_recorded_fold_assignment=True,
        previous_eight_arm_aggregate_values_unchanged=True,
        prediction_bytes_present=[a for a,v in results.items() if v["prediction_file_present"]],
        prediction_metrics_recomputed_here=False,
        extraction_provenance=dict(tensor_hashes_now_declared=True, tensor_files_or_headers_available=False,
            extraction_run_records_available=False, fitted_normalizers_available=False,
            decoding_orders_source="Retrospective recover_provenance.py command argument, default1; new records declare8",
            driver_identity_source="Retrospective user-supplied --driver-commit argument; exact source snapshot is available, executed commit is not independently certified",
            pinned_extractor="First fixed-order decoder state; extra24 channels averaged across requested orders; placed-minus-best margin, not top-two",
            hash_limit="Declared same tensor hashes support shared-input intent; absent tensor bytes cannot verify their contents, generation version or equality of the A149 block to B173 first149 columns"),
        updated_claims=[
            "The previous audit accurately described the earlier available artifacts; this update adds actual published configs and fit records for all ten arms.",
            "S3 is now a reported and prediction-backed three-input campaign, not merely an implemented mode; per-pair metrics are independently audited separately.",
            "S24 now has published summary/config and72 unique fit records; its pair-level predictions remain unavailable in this commit.",
            "S3 whole-chain reported accuracy .701073970176174 and median per-domain Spearman .5014949611982752 are numerically close to frozen .69733834212463 and .5010062994497679; this is not an equivalence test.",
            "A C152-versus-S3 or B173-versus-S24 contrast removes decoder128 and identity21 together, not decoder state alone.",
            "Existing family_bootstrap fields remain pair-within-family sign-accuracy intervals, not intervals for Spearman or parent-then-family accuracy."],
        step_coupling_summary_differences=differences,
        step_coupling_readme_correction="Published README claims about.001-.009 Spearman; d25 local_mean observed median-rho difference is +.0218277956087621. Preserve source wording as historical evidence; do not repeat that range as covering all heads.",
        still_missing=["Per-pair predictions for the other nine arms, needed for independently matched comparisons",
            "Exact fullchain/fullchain2 tensors or headers and generation run records linking source/checkpoint/order settings to the declared hashes",
            "Exact lengths/contrasts/frozen input bytes matching the declared hashes",
            "Saved fitted preprocessing statistics or identified tensor inputs sufficient to reproduce them",
            "Checkpoint/state and training-log provenance if executed fit/source verification is required"],
        evidence=dict(published_inputs=input_evidence,declared_driver_sources=source_evidence,
            common_source_identity_checks=extras["common_source_identity_checks"],
            previous_endpoints=dict(path=old_path.relative_to(ROOT).as_posix(),**identity(old_path.read_bytes()))),
        model_execution=False)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,default=HERE.parent/"sources")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    report=derive(args.sources)
    raw=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"feature_audit.json"
    if args.write:
        path.write_bytes(raw)
    else:
        require(path.read_bytes()==raw,"Published feature audit differs")
    print(json.dumps(dict(verified=not args.write,arms=len(report["arms"]),fit_records=report["total_fit_records"],
        prediction_bytes_present=report["prediction_bytes_present"],input_tensor_contents_verified=False,model_execution=False)))


if __name__ == "__main__":
    main()
