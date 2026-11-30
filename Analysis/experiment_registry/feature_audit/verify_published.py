"""Verify the dated published feature audit using only packaged bytes and stdlib.

No Git, network, workspace discovery, model import, inference, or file writes occur.
Inventory hashes preserve a dated observation; they do not refresh that search.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path


KIRTI = "93da2aa8f61e6e13d365896d643e68295024d356"
MAIN = "868bde6984a615f945ea54477c7347556f511591"
PREFIX = Path("Analysis/experiment_registry")
ARMS = ("a149", "b173", "c152", "s3", "s24")
EVIDENCE_KEYS = {"trainer", "extractor", "heads", "launcher", "channel_tests",
                 "publisher", "endpoints", "main_spec", "design", "plan", "folds",
                 "orders", "recovery"}
META_KEYS = ("source_commit", "source_path", "git_blob_sha1", "sha256", "bytes", "url")
MISSING_REQUESTS = [
    "Actual per-arm summary.json including config/runs for A149,B173,C152,S3,S24",
    "Per-arm pair-level predictions.csv for every head/fold/seed",
    "Feature extraction run_record.json and input tensor/header/hash provenance for fullchain/fullchain2",
    "lengths.npy,contrasts.csv,frozen_contrasts.csv and their full SHA256 hashes for the cited campaigns",
    "Actual fitted preprocessing statistics or sufficient identified tensor inputs to reproduce them",
    "Any S3/S24 aggregate endpoint results",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_path(root, relative):
    candidate = (root / relative).resolve()
    require(candidate.is_relative_to(root.resolve()), "Evidence path escapes published repository")
    return candidate


def hashes(raw):
    return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                git_blob_sha1=hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest())


def literal(node, known):
    """Interpret only source channel constants, never execute source functions."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return node.value
    if isinstance(node, ast.Name):
        return known[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [literal(item, known) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {literal(k, known): literal(v, known) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left, known) + literal(node.right, known)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        arguments = [literal(arg, known) for arg in node.args]
        if node.func.id == "range":
            return range(*arguments)
        if node.func.id == "list":
            return list(*arguments)
    raise ValueError("Unsupported AST channel expression")


def channel_selections(source):
    wanted = {"STATE_CHANNELS", "IDENTITY_CHANNELS", "NESTING_CHANNEL", "CHANNEL_SETS"}
    known = {}
    for statement in ast.parse(source).body:
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id in wanted):
            known[statement.targets[0].id] = literal(statement.value, known)
    require(set(known) == wanted, "Incomplete source channel constants")
    require((known["STATE_CHANNELS"], known["IDENTITY_CHANNELS"], known["NESTING_CHANNEL"])
            == (128, 21, 170), "Source channel layout changed")
    # A/B use unsliced tensors; these are intended layout widths, not tensor-header checks.
    selections = {"a149": list(range(known["STATE_CHANNELS"] + known["IDENTITY_CHANNELS"])),
                  "b173": list(range(known["NESTING_CHANNEL"] + 3)), **known["CHANNEL_SETS"]}
    require(selections["c152"] == list(range(149)) + [170, 171, 172], "C152 selects wrong summaries")
    require(selections["s3"] == [170, 171, 172], "S3 selects wrong summaries")
    require(selections["s24"] == list(range(149, 173)), "S24 selects wrong output block")
    return selections


def defaults(source):
    result = {}
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args):
            name = ast.literal_eval(node.args[0])
            for keyword in node.keywords:
                if keyword.arg == "default":
                    try:
                        result[name] = ast.literal_eval(keyword.value)
                    except (ValueError, TypeError):
                        pass
    return result


def verify(root):
    root = Path(root).resolve()
    here = root / PREFIX / "feature_audit"
    capture = read_json(here / "verification_manifest.json")
    require(capture["inventory_refreshed"] is False, "Capture must remain a dated inventory")
    expected_capture = {"feature_audit.json", "source_defined_settings.json", "reported_endpoints.json",
                        "artifact_inventory.json", "remote_inventory.json", "build_feature_audit.py"}
    require(set(capture["files"]) == expected_capture, "Incomplete captured audit file registry")
    for name, identity in capture["files"].items():
        actual = hashes(safe_path(here, name).read_bytes())
        require(all(actual[key] == identity[key] for key in ("sha256", "bytes")),
                "Captured audit bytes differ: " + name)

    source_records = []
    for manifest in (root / PREFIX / "sources/kirti/manifest.json", here / "source_extras/manifest.json"):
        source_records.extend(read_json(manifest)["files"])
    sources = {}
    for record in source_records:
        raw = safe_path(root, record["path"]).read_bytes()
        identity = hashes(raw)
        require(all(record[key] == identity[key] for key in identity), "Pinned source hash differs: " + record["path"])
        require(record["source_commit"] == KIRTI, "Unexpected Kirti source revision")
        key = (record["source_commit"], record["source_path"])
        require(key not in sources, "Duplicate packaged source identity")
        sources[key] = (record, raw.decode("utf-8"))
    spec = read_json(root / PREFIX / "sources/final_mixed_spec_provenance.json")
    spec_raw = (root / PREFIX / "sources/final_mixed_spec.md").read_bytes()
    require(spec["source_commit"] == MAIN, "Unexpected main specification revision")
    require(spec["git_blob_sha1"] == hashes(spec_raw)["git_blob_sha1"], "Pinned specification hash differs")
    sources[(MAIN, spec["source_path"])] = ({**spec, **hashes(spec_raw)}, spec_raw.decode("utf-8"))

    audit = read_json(here / "feature_audit.json")
    require((audit["kirti_commit"], audit["main_commit"]) == (KIRTI, MAIN), "Audit revisions differ")
    require(set(audit["evidence"]) == EVIDENCE_KEYS, "Incomplete audit source evidence")
    text = {}
    for key, evidence in audit["evidence"].items():
        record, source = sources[(evidence["source_commit"], evidence["source_path"])]
        require(all(record[field] == evidence[field] for field in META_KEYS), "Source evidence differs: " + key)
        text[key] = source
    excerpt_source = {"channel_definitions": "trainer", "formulas_and_order_handling": "extractor",
                      "standardization": "trainer", "saved_output_contract": "trainer",
                      "aggregate_metric_semantics": "folds", "new_spec_claims": "main_spec"}
    require(set(audit["excerpts"]) == set(excerpt_source), "Unexpected source excerpt groups")
    for group, excerpts in audit["excerpts"].items():
        lines = text[excerpt_source[group]].splitlines()
        for excerpt in excerpts:
            require(excerpt["text"] == "\n".join(lines[excerpt["first_line"]-1:excerpt["last_line"]]),
                    "Pinned excerpt differs: " + group)

    selections = channel_selections(text["trainer"])
    endpoints = json.loads(text["endpoints"])
    require(set(audit["dimensions"]) == set(ARMS), "Unexpected audited arms")
    for arm in ARMS:
        columns, actual = selections[arm], audit["dimensions"][arm]
        continuous = [i for i, original in enumerate(columns) if not 128 <= original < 149]
        require(actual["source_defined_input_width"] == len(columns), "Input width differs: " + arm)
        require(actual["original_channel_indices"] == columns, "Channel selection differs: " + arm)
        require(actual["continuous_positions_after_slice"] == continuous, "Preprocessing positions differ: " + arm)
        require(actual["one_hot_positions_after_slice"] == [i for i in range(len(columns)) if i not in continuous],
                "Identity positions differ: " + arm)
        require(actual["derived_pooled_parameters_at_hidden64"] == 64*len(columns)+4288
                and actual["derived_attention_parameters_at_hidden64"] == 64*len(columns)+4288+12608,
                "Derived parameter counts differ: " + arm)
        for flag in ("actual_saved_tensor_header_verified", "actual_campaign_config_obtained", "pair_level_predictions_obtained"):
            require(actual[flag] is False, "Unavailable actual-run evidence marked obtained: " + arm + "/" + flag)
        present = arm in endpoints["arms"]
        require(actual["reported_aggregate_present"] is present, "Aggregate availability differs: " + arm)
        require(actual["reported_seeds"] == (endpoints["arms"][arm]["seeds"] if present else None), "Reported seeds differ: " + arm)
        status = ("Aggregate report available; underlying campaign artifacts unavailable" if present else
                  "Implemented in source; execution and results unverified")
        require(actual["execution_status"] == status, "Execution status overclaims evidence: " + arm)
    require(all(arm not in endpoints["arms"] for arm in ("s3", "s24")), "S3/S24 availability changed; revise dated audit separately")

    reported = read_json(here / "reported_endpoints.json")
    require(reported["source"] == audit["evidence"]["endpoints"], "Reported endpoint provenance differs")
    require(reported["arms"] == {a: endpoints["arms"][a] for a in ("a149", "b173", "c152")},
            "Selected aggregate endpoint values differ")
    require(reported["feature_contrasts"] == [r for r in endpoints["cross_arm"]
            if "c152 - a149" in r["contrast"] or "b173 - c152" in r["contrast"]], "Selected aggregate contrasts differ")
    require(reported["reported_verification"] == {key: {a: value[a] for a in ARMS if a in value}
            for key, value in endpoints["verification"].items()
            if isinstance(value, dict) and any(a in value for a in ARMS)}, "Reported verification claims differ")
    require("not independently recomputed" in reported["status"], "Reported aggregates mislabeled as independently verified")

    settings = read_json(here / "source_defined_settings.json")
    require(settings["status"] == "SOURCE_DEFINED_DEFAULTS_AND_LAUNCHER_INTENT_ONLY_NOT_ACTUAL_SAVED_CONFIGS",
            "Source settings mislabeled as actual saved configs")
    require(settings["driver_defaults"] == defaults(text["trainer"]), "Driver defaults differ from pinned AST")
    require(settings["extractor_defaults"] == defaults(text["extractor"]), "Extractor defaults differ from pinned AST")
    for key, identity in settings["evidence"].items():
        require(identity == audit["evidence"][key], "Settings source identity differs: " + key)
    require(settings["preprocessing"]["actual_fitted_mean_scale_obtained"] is False, "Missing normalizers marked obtained")
    require(settings["pinned_extractor_order_behavior"]["actual_saved_tensor_order_provenance_verified"] is False,
            "Missing tensor lineage marked verified")
    inventory = read_json(here / "artifact_inventory.json")
    require(inventory["unavailable"] == MISSING_REQUESTS, "Missing-artifact request list differs")
    require(inventory["remote"] == read_json(here / "remote_inventory.json"), "Dated remote observations disagree")
    require(inventory["audit_date"] == capture["audit_date"] == audit["audit_date"], "Capture dates disagree")
    return dict(verified=True, packaged_source_files=len(sources), audited_source_files=len(text),
                dimensions={arm: len(selections[arm]) for arm in ARMS},
                exact_reported_aggregate_arms=list(reported["arms"]),
                inventory_observation_date=inventory["audit_date"], inventory_refreshed=False,
                actual_run_artifacts_verified=False, model_execution=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    print(json.dumps(verify(args.root), sort_keys=True))


if __name__ == "__main__":
    main()
