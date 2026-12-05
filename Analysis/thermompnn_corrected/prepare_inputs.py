"""Freeze corrected full/screened IDs, true labels and original parent backbones."""
from collections import Counter
import json
from pathlib import Path

from bench_common import (HERE, ROOT, csv_bytes, digest, json_bytes, mutations,
                          read_csv, read_json, relative, require_close, save_checked)


def prepare():
    config = read_json(ROOT / "Code/scorer/run_full_local_heads.json")
    source = (ROOT / config["datasets"]["swap"]).resolve()
    full_path = ROOT / "Analysis/full_local_heads/test_pairs.csv"
    screened_path = ROOT / "Analysis/local_heads/heldout_pairs.csv"
    legacy_path = ROOT / "Analysis/comparison/inputs/common_swap_test.csv"
    raw = read_json(source)
    if raw["units"] != "kcal/mol" or raw["sign_convention"] != "positive_destabilizing":
        raise ValueError("Unexpected experimental target convention")
    full = {row["pair_id"]: row for row in read_csv(full_path)}
    screened = {row["pair_id"]: row for row in read_csv(screened_path) if row["split"] == "test"}
    legacy = {row["pair_id"]: row for row in read_csv(legacy_path)}
    if len(full) != 1500 or len(screened) != 885 or not set(screened) <= set(full):
        raise ValueError("Declared test cohorts differ")
    for pid, row in screened.items():
        for key in ("parent_id", "reference_sequence", "variant_sequence", "hssp_family", "component"):
            if row[key] != full[pid][key]:
                raise ValueError("Screened cohort identity differs from full cohort")
        require_close(row["target"], full[pid]["target"], "screened target", tolerance=0.)
    parent_lookup = {row["parent_id"]: row for row in raw["parents"]}
    raw_pairs = {row["pair_id"]: row for row in raw["pairs"] if parent_lookup[row["parent_id"]]["split"] == "test"}
    if set(raw_pairs) != set(full):
        raise ValueError("Original manifest does not match published full test")
    parents, structures = [], {}
    for pid in sorted({row["parent_id"] for row in full.values()}):
        parent = parent_lookup[pid]
        path = (source.parent / parent["pdb_path"]).resolve()
        if digest(path) != parent["pdb_sha256"]:
            raise ValueError("Original parent backbone hash mismatch")
        dest = "inputs/structures/" + parent["pdb_sha256"] + ".pdb"
        save_checked(HERE / dest, path.read_bytes())
        structures[dest] = digest(path)
        view = {key: parent[key] for key in ("parent_id", "reference_sequence", "chain", "pdb_sha256", "structure_source", "structure_type", "residue_mapping", "homology_group", "hssp_family")}
        view["pdb_path"] = dest
        parents.append(view)
    rows, counts, failures = [], Counter(), []
    for pid, published in sorted(full.items()):
        original = raw_pairs[pid]
        parent = parent_lookup[original["parent_id"]]
        for field in ("parent_id", "reference_sequence", "variant_sequence"):
            if original[field] != published[field]:
                raise ValueError("Original pair differs from published truth")
        require_close(original["ddg"], published["target"], "full target", tolerance=0.)
        a, b = original["reference_sequence"], original["variant_sequence"]
        if len(a) != len(b) or len([1 for x, y in zip(a, b) if x != y]) != 2 or Counter(a) != Counter(b):
            raise ValueError("Expected exact two-site composition-preserving swap")
        codes = {name: mutations(parent["reference_sequence"], original[name + "_sequence"]) for name in ("reference", "variant")}
        for value in codes.values():
            counts[len(value)] += 1
        supported = max(map(len, codes.values())) <= 2
        reason = "" if supported else "endpoint_exceeds_two_mutations_from_original_parent"
        if not supported:
            failures.append(dict(pair_id=pid, parent_id=parent["parent_id"], reason=reason))
        if pid in legacy:
            old = legacy[pid]
            if any(old[key] != original[key] for key in ("parent_id", "reference_sequence", "variant_sequence")):
                raise ValueError("Legacy shared ID has different endpoint identity")
            require_close(old["experimental_ddg_kcal_mol"], original["ddg"], "legacy target", tolerance=0.)
        rows.append(dict(pair_id=pid, parent_id=parent["parent_id"], hssp_family=parent["hssp_family"],
            component=parent["homology_group"], parent_sequence=parent["reference_sequence"], reference_sequence=a,
            variant_sequence=b, target=original["ddg"], screened=pid in screened, legacy_shared=pid in legacy,
            wt_to_reference=":".join(codes["reference"]) or "WT", wt_to_variant=":".join(codes["variant"]) or "WT",
            supported_by_mutation_count=supported, preflight_failure_reason=reason))
    exports = dict(structures)
    for name, content in (("inputs/common_test_pairs.csv", csv_bytes(rows, list(rows[0]))), ("inputs/parents.json", json_bytes(parents)),
            ("inputs/mapping_audit.json", json_bytes(dict(full_pairs=len(rows), screened_pairs=len(screened), parents=len(parents),
                endpoint_occurrences_by_mutation_count=dict(counts), unsupported_pairs=failures,
                screened_is_exact_subset=True, legacy_shared_pairs=len(set(full) & set(legacy)),
                structure_hashes_verified=True, experimental_targets_preserved=True, inference_started=False)))):
        save_checked(HERE / name, content)
        exports[name] = digest(HERE / name)
    record = dict(schema_version=1, protocol_sha256=digest(HERE / "protocol.json"),
        exports=exports, sources=[dict(path=relative(p), sha256=digest(p)) for p in (source, full_path, screened_path, legacy_path)],
        full_pairs=1500, screened_pairs=885, full_parents=21, screened_parents=20, corrected_components=8,
        legacy_shared_pairs=len(set(full) & set(legacy)), overlap_status_at_preparation="unknown", inference_started=False)
    save_checked(HERE / "inputs/manifest.json", json_bytes(record))
    head_sources = []
    for directory, names in (("full_local_heads", ("publication_manifest.json", "results_summary.json", "test_pairs.csv", "test_predictions.csv", "checkpoint_registry.json", "validation_selection.json", "training_history.csv")),
            ("local_heads", ("publication_manifest.json", "results_summary.json", "heldout_pairs.csv", "heldout_predictions.csv", "checkpoint_registry.json", "validation_selection.json", "training_history.csv")),
            ("comparison/results/full_cpu_member1", ("predictions.csv", "run_record.json"))):
        for name in names:
            path = ROOT / "Analysis" / directory / name
            head_sources.append(dict(path=relative(path), sha256=digest(path)))
    save_checked(HERE / "inputs/head_results_manifest.json", json_bytes(dict(sources=head_sources,
        policy="Existing head predictions, choices and legacy ThermoMPNN evidence fixed before corrected baseline inference.")))
    return {key: record[key] for key in ("full_pairs", "screened_pairs", "full_parents", "screened_parents", "legacy_shared_pairs")}


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
