"""Rebuild a source/artifact audit without importing model code or running inference.

Only this directory is written. Source-defined defaults are explicitly not saved
campaign configurations. Git objects and local filenames are inspected read-only.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKSPACE = ROOT.parent
KIRTI = "93da2aa8f61e6e13d365896d643e68295024d356"
MAIN = "868bde6984a615f945ea54477c7347556f511591"
REPO = "https://github.com/ashwathr1008/patch-aware-proteinmpnn"
ARMS = ("a149", "b173", "c152", "s3", "s24")
ARM_PATH = re.compile(r"(?:^|[/_-])(?:a149|b173|c152|s3|s24|th-cv|fullchain2?|three_heads|rerun|campaign)(?:[/_.-]|$)", re.I)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def source(path, commit=KIRTI):
    value = git("show", f"{commit}:{path}")
    return value.decode(), dict(source_commit=commit, source_path=path,
        git_blob_sha1=git("rev-parse", f"{commit}:{path}").decode().strip(),
        sha256=hashlib.sha256(value).hexdigest(), bytes=len(value), url=f"{REPO}/blob/{commit}/{path}")


def write(name, value):
    (HERE / name).write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def evaluate_constant(node, known):
    """Evaluate only the literal/list/range subset used by named channel constants."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return known[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [evaluate_constant(v, known) for v in node.elts]
    if isinstance(node, ast.Dict):
        return {evaluate_constant(k, known): evaluate_constant(v, known) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return evaluate_constant(node.left, known) + evaluate_constant(node.right, known)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "range") and not node.keywords:
        values = [evaluate_constant(v, known) for v in node.args]
        return list(*values) if node.func.id == "list" else range(*values)
    raise ValueError("Unsupported channel-constant syntax")


def source_defaults(tree):
    result = {}
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or call.func.attr != "add_argument" or not call.args:
            continue
        option = ast.literal_eval(call.args[0])
        for item in call.keywords:
            if item.arg == "default":
                try:
                    result[option] = ast.literal_eval(item.value)
                except (ValueError, TypeError):
                    pass
    return result


def excerpts(text, ranges):
    lines = text.splitlines()
    return [dict(first_line=a, last_line=b, text="\n".join(lines[a-1:b])) for a, b in ranges]


def main():
    inputs = {
        "trainer": ("Code/scorer/train_three_heads.py", KIRTI),
        "extractor": ("Code/scorer/extract_fullchain_features.py", KIRTI),
        "heads": ("Code/scorer/three_heads.py", KIRTI),
        "launcher": ("Code/scorer/run_rerun_campaigns.sh", KIRTI),
        "channel_tests": ("Code/scorer/test_channel_slice.py", KIRTI),
        "publisher": ("Analysis/three_heads_rerun/publish.py", KIRTI),
        "endpoints": ("Analysis/three_heads_rerun/endpoints.json", KIRTI),
        "main_spec": ("Planning/Patch_Scorer_Full_Mixed_Experiment_Spec.md", MAIN),
        "design": ("Planning/Three_Heads_Clean_Rerun_Design.md", KIRTI),
        "plan": ("Planning/Three_Heads_Clean_Rerun_Plan.md", KIRTI),
        "folds": ("Code/scorer/train_patch_head.py", KIRTI),
        "orders": ("Code/scoring/score_swaps_full.py", KIRTI),
        "recovery": ("Code/scorer/recover_provenance.py", KIRTI),
    }
    text, evidence = {}, {}
    for key, (path, commit) in inputs.items():
        text[key], evidence[key] = source(path, commit)
    tree = ast.parse(text["trainer"])
    known = {}
    wanted = {"STATE_CHANNELS", "IDENTITY_CHANNELS", "NESTING_CHANNEL", "CHANNEL_SETS"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
            known[node.targets[0].id] = evaluate_constant(node.value, known)
    selections = {"a149": list(range(149)), "b173": list(range(173)), **known["CHANNEL_SETS"]}
    assert selections["c152"] == list(range(149)) + [170, 171, 172]
    assert selections["s3"] == [170, 171, 172]
    assert selections["s24"] == list(range(149, 173))
    endpoints = json.loads(text["endpoints"])
    dimensions = {}
    for arm in ARMS:
        selected = selections[arm]
        continuous = [i for i, original in enumerate(selected) if not 128 <= original < 149]
        reported = endpoints["arms"].get(arm)
        dimensions[arm] = dict(source_defined_input_width=len(selected), original_channel_indices=selected,
            continuous_positions_after_slice=continuous, one_hot_positions_after_slice=[i for i in range(len(selected)) if i not in continuous],
            derived_pooled_parameters_at_hidden64=64 * len(selected) + 4288,
            derived_attention_parameters_at_hidden64=64 * len(selected) + 4288 + 12608,
            actual_saved_tensor_header_verified=False, actual_campaign_config_obtained=False,
            pair_level_predictions_obtained=False, reported_aggregate_present=reported is not None,
            reported_seeds=reported["seeds"] if reported else None,
            execution_status="Aggregate report available; underlying campaign artifacts unavailable" if reported else "Implemented in source; execution and results unverified")
    settings = dict(status="SOURCE_DEFINED_DEFAULTS_AND_LAUNCHER_INTENT_ONLY_NOT_ACTUAL_SAVED_CONFIGS",
        driver_defaults=source_defaults(tree), extractor_defaults=source_defaults(ast.parse(text["extractor"])),
        launcher_overrides=dict(folds=8, fold_seed=7, seeds=[7,17,27], heads=["whole_chain_mean","local_mean","local_attention"]),
        arm_inputs=dict(a149="fullchain/decoder_states.npy", b173="fullchain2/decoder_states.npy",
                        c152="fullchain2/decoder_states.npy with --channels c152",
                        s3="173-channel tensor with --channels s3; no launch line in pinned launcher",
                        s24="173-channel tensor with --channels s24; no launch line in pinned launcher"),
        common_launcher_inputs=["fullchain/lengths.npy", "fullchain/contrasts.csv", "frozen/frozen_contrasts.csv"],
        launcher_runs_root="Remote $RUNS, default $HOME/work/runs; not an available local directory",
        preprocessing=dict(scope="Per fold and per training subsample/seed; shared across matched heads",
            population="Valid residue positions of selected training arrangement rows",
            arrangement_sampling="sorted used row IDs sliced by stride max(1,len(used)//20000); not a strict 20000-row cap",
            accumulation="float64 moments; float32 mean/scale; scale floor0.001",
            continuous="All original channels except identity128:149; includes log-probabilities and summaries",
            identity="No rescaling: mean0,scale1", cached_dtype="Pinned extractor writes float16; trainer converts to float32",
            actual_fitted_mean_scale_obtained=False),
        pinned_extractor_order_behavior=dict(decoder_state="First fixed decoding order only",
            extra24="Arithmetic mean of each per-order log-probability vector and the three per-order summaries",
            default_orders=8, default_order_seed=137,
            trainer="One fused tensor row per endpoint; no train-time random-order draw and no eight-head-prediction averaging",
            actual_saved_tensor_order_provenance_verified=False),
        source_training=dict(objective="clipped effect-magnitude margin hinge", sampler="Uniform domain then uniform contrast, with replacement",
            epochs_max=60, updates_per_epoch=400, patience=10, optimizer="AdamW", lr=.001, weight_decay=.0001,
            checkpoint="Highest family-macro validation accuracy; lower pair-weighted hinge breaks ties",
            folds="Eight HSSP-family buckets shuffled with seed7; test bucketk, validation bucket(k+1)%8",
            scoring="Published endpoint script averages q across seeds per contrast, then computes metrics"),
        artifacts_written_by_pinned_trainer=["predictions.csv", "summary.json containing config and per-fit runs"],
        not_persisted_by_pinned_trainer=["learned head checkpoint", "fitted normalization arrays", "complete per-epoch histories"],
        evidence={k:evidence[k] for k in ("trainer","extractor","launcher","heads","folds","orders","recovery")})
    reported = {a:endpoints["arms"][a] for a in ARMS if a in endpoints["arms"]}
    contrasts = [r for r in endpoints["cross_arm"] if "c152 - a149" in r["contrast"] or "b173 - c152" in r["contrast"]]
    write("reported_endpoints.json", dict(status="Exact aggregate fields copied from the pinned endpoint artifact; not independently recomputed from predictions",
        metric_warning="family_bootstrap is a ranking-accuracy difference pooling pairs within each family, not a Spearman interval. a_median/b_median/sign_test concern per-domain Spearman. family_macro_accuracy separately averages within domain then family.",
        source=evidence["endpoints"], arms=reported, feature_contrasts=contrasts,
        reported_verification={key:{a:v[a] for a in ARMS if a in v} for key,v in endpoints["verification"].items() if isinstance(v,dict) and any(a in v for a in ARMS)}))
    write("source_defined_settings.json", settings)
    git_paths = {commit:git("ls-tree","-r","--name-only",commit).decode().splitlines() for commit in (KIRTI,MAIN)}
    artifact_names = {"predictions.csv","summary.json","config.json","run_record.json","decoder_states.npy","lengths.npy","contrasts.csv","frozen_contrasts.csv"}
    matching_git = {commit:[p for p in paths if Path(p).name in artifact_names and ARM_PATH.search(p)] for commit,paths in git_paths.items()}
    history = git("rev-list","--objects","--all").decode().splitlines()
    history_matches = sorted({line.split(" ",1)[1] for line in history if " " in line and Path(line.split(" ",1)[1]).name in artifact_names and ARM_PATH.search(line.split(" ",1)[1])})
    roots = sorted(p.name for p in WORKSPACE.glob("Project*") if p.is_dir())
    cmd = ["rg","--files","-uu",*roots]
    for pattern in ("*predictions*","*summary.json","*config.json","*run_record.json","*campaign*","*decoder_states*","*lengths.npy","*contrasts.csv"):
        cmd += ["-g",pattern]
    for pattern in ("!**/.venv/**","!**/node_modules/**","!**/.git/**","!**/report-tools/**"):
        cmd += ["-g",pattern]
    scan = subprocess.run(cmd,cwd=WORKSPACE,capture_output=True,text=True,encoding="utf-8")
    local_matches = sorted(p.replace("\\","/") for p in scan.stdout.splitlines() if ARM_PATH.search(p.replace("\\","/")))
    inventory = dict(audit_date="2026-11-30",git_refs=matching_git,available_git_history_matching_campaign_artifacts=history_matches,
        local_search=dict(roots=roots,excluded=[".venv","node_modules",".git","report-tools"],returncode=scan.returncode,
                          errors=scan.stderr.splitlines(),matching_paths=local_matches),
        remote=json.loads((HERE/"remote_inventory.json").read_text()),
        obtained=["Pinned aggregate endpoints", "Pinned implementation and source-defined settings", "Exact channel slice definitions and formulas"],
        unavailable=["Actual per-arm summary.json including config/runs for A149,B173,C152,S3,S24",
            "Per-arm pair-level predictions.csv for every head/fold/seed",
            "Feature extraction run_record.json and input tensor/header/hash provenance for fullchain/fullchain2",
            "lengths.npy,contrasts.csv,frozen_contrasts.csv and their full SHA256 hashes for the cited campaigns",
            "Actual fitted preprocessing statistics or sufficient identified tensor inputs to reproduce them",
            "Any S3/S24 aggregate endpoint results"],
        private_locations_not_accessible=["$HOME/work/runs/rerun/<arm>","$HOME/work/runs/th-cv", "$HOME/work/runs/th-cv-nested", "$HOME/work/runs/fullchain", "$HOME/work/runs/fullchain2"],
        limitation="Absence in inspected Git refs/history/local experiment folders and queried release/workflow listings does not prove absence on Kirti's private machine. No run artifacts are reconstructed or fabricated.")
    write("artifact_inventory.json",inventory)
    audit = dict(audit_date="2026-11-30",kirti_commit=KIRTI,main_commit=MAIN,scope="Source and artifact inspection only; no model import, inference or training",
        answer="Published C152 retains149 original channels and adds3 summaries, giving152 inputs per residue. S3 is the separate3-input implementation; its results are unavailable.",
        dimensions=dimensions,verified_source_formulas=dict(log_probability_of_placed="gather(log_probs,actual_residue)",
            entropy="-sum(exp(log_probs)*log_probs)", third_summary="logp(placed)-max_amino_acid(logp)",
            top_two_margin=False),
        source_mismatches=[dict(issue="Margin definition",finding="New main spec11/35 says top-two margin. Pinned extractor131–134 uses placed-minus-best. Actual saved-run tensor version is unverified."),
            dict(issue="Order handling",finding="New main spec35 proposes per-order training and head-prediction averaging; pinned extractor127–138 builds first-order state plus order-averaged extra channels. Equal173width does not establish representation parity."),
            dict(issue="Old plan C152 indices",finding="Pinned plan338/385 suggests0-148,149-151, which would keep the first3 log-probabilities, not summaries. Current namedc152 and channel tests correctly use0-148,170-172."),
            dict(issue="Ablation attribution",finding="C152 minus S3 and B173 minus S24 remove decoder128 plus identity21 jointly. Labels claiming decoder-state-only effects would overstate what those contrasts isolate."),
            dict(issue="Main-spec numeric attribution",finding="Main spec13 quotesB173-C152 whole-chain Spearman-0.0026 CI[-0.0091,0.0038], which is not substantiated by the available artifacts. Pinned aggregate family_bootstrap+0.0038526744 CI[-0.0037680772,0.0113177694] measures ranking accuracy, not Spearman; it is not a substitute Spearman estimate. The source of the quoted Spearman interval remains unknown."),
            dict(issue="Order count cannot be inferred from shape",finding="Design150–154 treats one row per arrangement as evidence of one order. A fused row can contain summaries from8orders, as current extractor shows. Actual extraction run records are needed."),
            dict(issue="Extractor explanatory comment",finding="Extractor83–85 says gathering after averaging log-probabilities would differ. For a fixed placed residue, gather is linear and commutes with the average; its implemented formula remains clear. Entropy and max-based margin do not generally commute with averaging.")],
        verified_vs_unverified=dict(verified=["Exact source channel definitions, dimensions and preprocessing logic", "Presence/absence of named arms in pinned aggregate file", "Exact published aggregate values and intended/default settings"],
            unverified=["Actual tensor contents and extractor version used by published campaigns", "Actual saved configs and preprocessing values", "Independent recomputation of metrics from per-pair predictions", "S3/S24 execution or performance"]),
        evidence=evidence,excerpts={
            "channel_definitions":excerpts(text["trainer"],[(34,48),(73,94)]),
            "formulas_and_order_handling":excerpts(text["extractor"],[(68,94),(127,139)]),
            "standardization":excerpts(text["trainer"],[(190,220),(464,470)]),
            "saved_output_contract":excerpts(text["trainer"],[(483,515)]),
            "aggregate_metric_semantics":excerpts(text["folds"],[(179,202),(499,511)]),
            "new_spec_claims":excerpts(text["main_spec"],[(11,13),(35,35)])})
    write("feature_audit.json",audit)
    print(json.dumps(dict(dimensions={a:v["source_defined_input_width"] for a,v in dimensions.items()},
        reported_arms=list(reported),matching_campaign_artifacts=local_matches,model_execution=False)))


if __name__ == "__main__":
    main()
