"""CPU-only audit of released ThermoMPNN checkpoints and published data.

No model inference, training, or inference-result inspection occurs here.
Published data membership is kept separate from unverified checkpoint membership.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re
import subprocess
import sys
import tarfile
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REVISION = "df9a75aaddb674a7c4c193005031fc0536d325fb"
ARCHIVE_MD5 = "935d9c165f80431d3f5fdacbe01b95da"
CHECKPOINTS = {
    "epistatic": ("ThermoMPNN-D-ens1.ckpt", "b2c1a8f8cfd36c27fbda3758db2998aeec758f4d62acd5f8742860b73ed55804"),
    "additive": ("ThermoMPNN-ens1.ckpt", "38248de157190e1f9efe4378239f8db9ec9d8155a2942bfa4aed2f2042dd2277"),
}


def digest(path, kind="sha256"):
    result = hashlib.new(kind)
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v for k, v in row.items()})


class DataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        if (module, name) not in allowed:
            raise ValueError("Unexpected pickle constructor")
        return allowed[(module, name)]


def restore_parent(sequence, mutation):
    result = list(sequence)
    for item in mutation.split(":"):
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", item)
        if not match:
            raise ValueError("Unsupported mutation syntax: " + item)
        wild, position, mutant = match.groups()
        position = int(position) - 1
        if not 0 <= position < len(result) or result[position] != mutant:
            raise ValueError("Mutation does not match supplied endpoint sequence")
        result[position] = wild
    return "".join(result)


def mutation_kind(mutation):
    if "ins" in mutation or "del" in mutation or "wt" in mutation:
        return None
    if ":" not in mutation:
        return "single"
    if mutation.count(":") != 1:
        return None
    first, second = mutation.split(":")
    # Reproduce the pinned loader's Python-list `or`: only the first list is used.
    if first[0] == first[-1]:
        return None
    return "double"


def alignment_stats(alignment, query, target):
    matches, paired = 0, 0
    for (q0, q1), (t0, t1) in zip(*alignment.aligned):
        left, right = query[q0:q1], target[t0:t1]
        if len(left) != len(right):
            raise ValueError("Aligned block lengths differ")
        paired += len(left)
        matches += sum(a == b for a, b in zip(left, right))
    return dict(score=float(alignment.score), matched_residues=matches, paired_residues=paired,
                identity=matches / paired if paired else 0., query_coverage=paired / len(query),
                target_coverage=paired / len(target))


def checkpoint_metadata(repo):
    result = {}
    for mode, (name, expected) in CHECKPOINTS.items():
        path = repo / "model_weights" / name
        actual = digest(path)
        if actual != expected:
            raise ValueError("Released checkpoint hash differs")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        callback = next(iter(checkpoint["callbacks"].values()))
        loop = checkpoint["loops"]["fit_loop"]
        result[mode] = dict(file=name, sha256=actual, member=1, epoch_index=checkpoint["epoch"],
            global_step=checkpoint["global_step"], lightning_version=checkpoint["pytorch-lightning_version"],
            checkpoint_keys=sorted(checkpoint), hyper_parameters_present="hyper_parameters" in checkpoint,
            original_checkpoint_path=callback["best_model_path"], selection_metric=callback["monitor"],
            saved_best_score=float(callback["best_model_score"]),
            training_batches_current_epoch=loop["epoch_loop.batch_progress"]["current"]["completed"],
            validation_batches_current_epoch=loop["epoch_loop.val_loop.batch_progress"]["current"]["completed"],
            checkpoint_training_manifest="not embedded", augmentation_draws_or_seed="not embedded",
            checkpoint_specific_membership_status="unverified")
    return result


def run(args):
    cache, output, repo = ROOT / args.cache, ROOT / args.output, ROOT / args.repo
    output.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Unexpected official source revision")
    archive = cache / "Megascale.tar.gz"
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Author archive checksum mismatch")
    pair_path = ROOT / "Analysis/thermompnn_corrected/inputs/common_test_pairs.csv"
    parent_path = ROOT / "Analysis/thermompnn_corrected/inputs/parents.json"
    pairs = list(csv.DictReader(pair_path.open(encoding="utf-8")))
    parents = {p["parent_id"]: p for p in json.loads(parent_path.read_text())}
    if len(pairs) != 1500 or sum(p["screened"] == "True" for p in pairs) != 885 or len(parents) != 21:
        raise ValueError("Expected frozen corrected full/screened cohorts")
    endpoints = {(p["parent_id"], p[k]) for p in pairs for k in ("reference_sequence", "variant_sequence")}
    query_sequences = {seq for _, seq in endpoints}
    endpoint_records = defaultdict(lambda: defaultdict(list))
    parent_sequences, published_counts, members = {}, {}, []
    with tarfile.open(archive) as tar:
        splits_raw = tar.extractfile("Megascale/splits.pkl").read()
        splits = {k: [str(x) for x in v] for k, v in DataUnpickler(io.BytesIO(splits_raw)).load().items()}
        for name in ("Megascale/NOTE.txt", "Megascale/compile.py", "Megascale/splits.pkl"):
            content = tar.extractfile(name).read()
            members.append(dict(name=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
        for name in ("Megascale-S-full", "Megascale-D-train", "Megascale-D-val", "Megascale-D-test"):
            member = "Megascale/csv/" + name + ".csv"
            content = tar.extractfile(member).read()
            members.append(dict(name=member, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
            counts = Counter()
            for number, row in enumerate(csv.DictReader(io.StringIO(content.decode())), 2):
                pid, seq = row["WT_name"], row["aa_seq"]
                counts[pid] += 1
                if name == "Megascale-S-full":
                    wild = restore_parent(seq, row["mut_type"])
                    if pid in parent_sequences and parent_sequences[pid] != wild:
                        raise ValueError("Inconsistent published parent sequence: " + pid)
                    parent_sequences[pid] = wild
                if seq in query_sequences:
                    endpoint_records[(pid, seq)][name].append(number)
            published_counts[name] = dict(rows=sum(counts.values()), parents=len(counts),
                split_rows={s: sum(n for p, n in counts.items() if p in splits[s]) for s in ("train", "train_ptmul", "val", "test")})
    split_sets = {s: set(splits[s]) for s in ("train", "train_ptmul", "val", "test")}
    raw_counts = {s: Counter() for s in split_sets}
    seen = {s: set() for s in split_sets}
    raw_endpoint_records = defaultdict(lambda: defaultdict(list))
    raw_zip = ROOT / args.raw_zip
    with zipfile.ZipFile(raw_zip) as archive_raw:
        member_name = next(n for n in archive_raw.namelist() if n.endswith("Tsuboyama2023_Dataset2_Dataset3_20230416.csv"))
        raw_member = archive_raw.getinfo(member_name)
        for number, row in enumerate(csv.DictReader(io.TextIOWrapper(archive_raw.open(member_name))), 2):
            if row["ddG_ML"] == "-":
                continue
            kind = mutation_kind(row["mut_type"])
            if kind is None:
                continue
            pid, seq = row["WT_name"], row["aa_seq"]
            for split, ids in split_sets.items():
                if pid not in ids:
                    continue
                raw_counts[split][kind + "_before_dedup"] += 1
                if kind == "double":
                    key = (pid, row["mut_type"])
                    if key not in seen[split]:
                        raw_counts[split]["double_pinned_after_dedup"] += 1
                        if all(m[0] != m[-1] for m in row["mut_type"].split(":")):
                            raw_counts[split]["double_both_sites_changed_after_dedup"] += 1
                    seen[split].add(key)
            if seq in query_sequences:
                raw_endpoint_records[(pid, seq)][kind].append(number)
    for counts in raw_counts.values():
        single = counts["single_before_dedup"]
        counts.update(additive_batches_256=math.ceil(single / 256),
            epistatic_pinned_rows=single + counts["double_pinned_after_dedup"],
            epistatic_pinned_batches_256=math.ceil((single + counts["double_pinned_after_dedup"]) / 256),
            epistatic_no_dedup_rows=single + counts["double_before_dedup"],
            epistatic_no_dedup_batches_256=math.ceil((single + counts["double_before_dedup"]) / 256))
    # All-versus-all small-sequence comparison; no heuristic candidate prefilter.
    if args.biopython_path:
        sys.path.append(str((ROOT / args.biopython_path).resolve()))
    import Bio
    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner = PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -11, -1
    hits = []
    for pid, parent in sorted(parents.items()):
        query = parent["reference_sequence"]
        if parent_sequences.get(pid) != query:
            raise ValueError("Published parent does not exactly match corrected reference: " + pid)
        for target_id, target in sorted(parent_sequences.items()):
            split = "train_ptmul" if target_id in split_sets["train_ptmul"] else "val" if target_id in split_sets["val"] else "other"
            if split == "other":
                continue
            stats = alignment_stats(aligner.align(query, target)[0], query, target)
            if stats["query_coverage"] >= .8 and stats["target_coverage"] >= .8 and stats["identity"] >= .25:
                hits.append(dict(query_parent=pid, published_parent=target_id, published_split=split,
                    exact_sequence=query == target, same_parent_identifier=pid == target_id,
                    passes_primary_30pct_identity=stats["identity"] >= .30,
                    passes_sensitive_25pct_identity=True, **stats))
    parent_rows = []
    endpoint_rows = []
    for pid, seq in sorted(endpoints):
        native = raw_endpoint_records[(pid, seq)]
        published = endpoint_records[(pid, seq)]
        partition = "train_ptmul" if pid in split_sets["train_ptmul"] else "val" if pid in split_sets["val"] else "other"
        endpoint_rows.append(dict(parent_id=pid, sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
            substitutions_from_parent=sum(a != b for a, b in zip(seq, parents[pid]["reference_sequence"])),
            parent_anchor=seq == parents[pid]["reference_sequence"], published_parent_split=partition,
            published_single_rows=published.get("Megascale-S-full", []),
            published_double_train_rows=published.get("Megascale-D-train", []),
            published_double_val_rows=published.get("Megascale-D-val", []),
            published_double_test_rows=published.get("Megascale-D-test", []),
            raw_eligible_single_rows=native.get("single", []), raw_eligible_double_rows=native.get("double", []),
            checkpoint_exact_endpoint_membership="unknown", augmentation_draw_membership="unknown"))
    endpoint_map = {(r["parent_id"], r["sequence_sha256"]): r for r in endpoint_rows}
    pair_rows = []
    for pair in pairs:
        pid = pair["parent_id"]
        a, b = [endpoint_map[(pid, hashlib.sha256(pair[k].encode()).hexdigest())] for k in ("reference_sequence", "variant_sequence")]
        published_a = bool(a["published_single_rows"] or a["published_double_train_rows"] or a["published_double_val_rows"])
        published_b = bool(b["published_single_rows"] or b["published_double_train_rows"] or b["published_double_val_rows"])
        pair_rows.append(dict(pair_id=pair["pair_id"], parent_id=pid, screened=pair["screened"] == "True",
            hssp_family=pair["hssp_family"], component=pair["component"],
            published_parent_split=a["published_parent_split"], reference_published_mutant_endpoint=published_a,
            variant_published_mutant_endpoint=published_b, both_published_mutant_endpoints=published_a and published_b,
            reference_is_parent_anchor=a["parent_anchor"], variant_is_parent_anchor=b["parent_anchor"],
            reference_raw_single_endpoint=bool(a["raw_eligible_single_rows"]), variant_raw_single_endpoint=bool(b["raw_eligible_single_rows"]),
            reference_raw_native_double_endpoint=bool(a["raw_eligible_double_rows"]), variant_raw_native_double_endpoint=bool(b["raw_eligible_double_rows"]),
            either_raw_single_endpoint=bool(a["raw_eligible_single_rows"] or b["raw_eligible_single_rows"]),
            either_raw_double_endpoint=bool(a["raw_eligible_double_rows"] or b["raw_eligible_double_rows"]),
            checkpoint_exact_pair_membership="unknown", certified_unseen_eligible=False))
    for pid in sorted(parents):
        subset = [p for p in pair_rows if p["parent_id"] == pid]
        matching_hits = [h for h in hits if h["query_parent"] == pid]
        parent_rows.append(dict(parent_id=pid, full_pairs=len(subset), screened_pairs=sum(p["screened"] for p in subset),
            hssp_family=subset[0]["hssp_family"], component=subset[0]["component"],
            published_parent_name_member=pid in split_sets["train_ptmul"] or pid in split_sets["val"],
            corrected_parent_sequence_sha256=hashlib.sha256(parents[pid]["reference_sequence"].encode()).hexdigest(),
            published_parent_sequence_sha256=hashlib.sha256(parent_sequences[pid].encode()).hexdigest(),
            published_exact_parent_sequence=True, published_parent_split=subset[0]["published_parent_split"],
            published_train_membership=pid in split_sets["train_ptmul"], published_validation_membership=pid in split_sets["val"],
            published_train_primary_similarity_hits=sum(h["published_split"] == "train_ptmul" and h["passes_primary_30pct_identity"] for h in matching_hits),
            published_val_primary_similarity_hits=sum(h["published_split"] == "val" and h["passes_primary_30pct_identity"] for h in matching_hits),
            checkpoint_supervised_train_overlap="unverified", checkpoint_supervised_validation_overlap="unverified",
            certified_unseen_eligible=False))
    checkpoints = checkpoint_metadata(repo)
    sources = [pair_path, parent_path, raw_zip, archive]
    source_files = ("README.md", "examples/configs/train_single.yaml", "examples/configs/train_epistatic.yaml",
        "examples/configs/local.yaml", "thermompnn/train_thermompnn.py", "thermompnn/datasets/v2_datasets.py", "thermompnn/parsers.py")
    sources += [repo / name for name in source_files]
    sources += [Path(__file__)]
    source_records = [dict(path=p.relative_to(ROOT).as_posix(), sha256=digest(p), bytes=p.stat().st_size) for p in sources]
    summary = dict(schema_version=1, audit_date="2026-11-29", status="complete_with_checkpoint_provenance_gap",
        official_source_revision=revision, checkpoint_specific_membership="unverified",
        unseen_protein_claim_supported=False, inference_or_training_performed=False,
        published_archive=dict(url="https://zenodo.org/records/13345274/files/Megascale.tar.gz?download=1", md5=ARCHIVE_MD5, members=members),
        source_artifacts=source_records, checkpoint_metadata="checkpoint_metadata.json",
        source_raw_csv=dict(member=member_name, uncompressed_bytes=raw_member.file_size, crc32=f"{raw_member.CRC:08x}"),
        endpoint_match_definition="Exact full amino-acid sequence and parent identifier; mutant records and wild-type parent anchors are counted separately. No predicted values enter this audit.",
        conditional_recipe_exposure="Raw single records are candidates for additive direct supervision and epistatic augmentation anchors; raw native-double records are candidates for epistatic direct supervision. Hidden-single encodings can make these categories overlap. Candidate availability is not checkpoint-certified membership.",
        published_split_parent_counts={k: len(v) for k, v in splits.items()}, published_table_counts=published_counts,
        raw_recipe_counts=raw_counts,
        checkpoint_recipe_evidence=dict(
            additive="729 train and 107 validation batches match train_ptmul single rows at example batch size256; this is supporting evidence, not a checkpoint-bound manifest.",
            epistatic="1088 train and150 validation batches match train_ptmul/val with one augmented double per eligible single anchor plus native-eligible direct doubles before deduplication. Current pinned code deduplicates and predicts1081/150; exact training filter version is unresolved.",
            example_configs="Both examples request train/val. Published compile.py uses train_ptmul/val/test for double tables. These cannot be assumed interchangeable.",
            augmentation="Pinned code pairs each single-mutant anchor with one different-position single mutant within the same parent, using exponent3 effect weighting when configured. Released checkpoint does not save seed or sampled pairs; exact augmentation membership cannot be recovered.",
            hidden_single_filter="Pinned loader uses Python list `or`, so only first mutation identity is checked; published compile.py checks both. The audit preserves this distinction rather than silently correcting source behavior."),
        homology_screen=dict(method=aligner.algorithm, implementation="Biopython " + Bio.__version__, matrix="BLOSUM62",
            gap_open=-11, gap_extend=-1, terminal_gaps="same penalties", identity_denominator="paired nongap residues",
            coverage="paired nongap residues divided separately by full query and target lengths", primary_identity=.30,
            sensitivity_identity=.25, minimum_both_coverages=.80, candidate_screen="none; all21 query parents against241 published train_ptmul/val parents",
            alignments_computed=len(parents) * (len(split_sets["train_ptmul"]) + len(split_sets["val"])),
            limitation="Declared sequence-similarity screens, not the authors' unspecified similarity calculation or proof of absence of remote homology."),
        cohorts={}, limitations=[
            "Checkpoint weights lack saved runtime config, source-data/split hashes and augmentation draws. Filename and batch-count agreement do not certify exact training membership.",
            "All corrected test parents are exact sequence matches in author-published train_ptmul or validation data. This rules out calling them unseen under that supported recipe scenario, but checkpoint-specific membership remains formally unverified.",
            "Published endpoint matches denote source measurement availability, not proof of the exact pairwise contrast being a supervised training example.",
            "No novelty guarantee follows from inherited generic clean labels; this audit uses pinned checkpoint metadata, author data and explicit alignment thresholds.",
            "ProteinMPNN backbone pretraining overlap is outside this supervised-head audit."])
    for name, selected in (("full", pair_rows), ("screened", [p for p in pair_rows if p["screened"]])):
        selected_parents = {p["parent_id"] for p in selected}
        selected_ids = {p["pair_id"] for p in selected}
        endpoint_keys = {(p["parent_id"], hashlib.sha256(p[k].encode()).hexdigest())
                         for p in pairs if p["pair_id"] in selected_ids for k in ("reference_sequence", "variant_sequence")}
        partition_evidence = {}
        for partition in ("train_ptmul", "val"):
            relevant_endpoints = [endpoint_map[k] for k in endpoint_keys if endpoint_map[k]["published_parent_split"] == partition]
            relevant_pairs = [p for p in selected if p["published_parent_split"] == partition]
            partition_evidence[partition] = dict(unique_query_endpoints=len(relevant_endpoints),
                exact_published_mutant_endpoints=sum(bool(e["published_single_rows"] or e["published_double_train_rows"] or e["published_double_val_rows"]) for e in relevant_endpoints),
                parent_anchor_endpoints=sum(e["parent_anchor"] for e in relevant_endpoints),
                raw_eligible_single_endpoints=sum(bool(e["raw_eligible_single_rows"]) for e in relevant_endpoints),
                raw_eligible_double_endpoints=sum(bool(e["raw_eligible_double_rows"]) for e in relevant_endpoints),
                raw_eligible_mutant_endpoints=sum(bool(e["raw_eligible_single_rows"] or e["raw_eligible_double_rows"]) for e in relevant_endpoints),
                pairs=len(relevant_pairs), both_published_mutant_endpoints=sum(p["both_published_mutant_endpoints"] for p in relevant_pairs),
                pairs_either_additive_single_candidate=sum(p["reference_raw_single_endpoint"] or p["variant_raw_single_endpoint"] for p in relevant_pairs),
                pairs_both_additive_single_candidates=sum(p["reference_raw_single_endpoint"] and p["variant_raw_single_endpoint"] for p in relevant_pairs),
                pairs_either_epistatic_direct_candidate=sum(p["reference_raw_native_double_endpoint"] or p["variant_raw_native_double_endpoint"] for p in relevant_pairs),
                pairs_both_epistatic_direct_candidates=sum(p["reference_raw_native_double_endpoint"] and p["variant_raw_native_double_endpoint"] for p in relevant_pairs),
                either_published_mutant_endpoint=sum(p["reference_published_mutant_endpoint"] or p["variant_published_mutant_endpoint"] for p in relevant_pairs))
        summary["cohorts"][name] = dict(pairs=len(selected), parents=len(selected_parents),
            exact_published_parent_sequences=len(selected_parents), published_partition_evidence=partition_evidence,
            parent_published_split_counts=dict(Counter(p["published_parent_split"] for p in parent_rows if p["parent_id"] in selected_parents)),
            pair_published_split_counts=dict(Counter(p["published_parent_split"] for p in selected)),
            both_published_mutant_endpoints=sum(p["both_published_mutant_endpoints"] for p in selected),
            either_published_mutant_endpoint=sum(p["reference_published_mutant_endpoint"] or p["variant_published_mutant_endpoint"] for p in selected),
            parent_anchor_pairs=sum(p["reference_is_parent_anchor"] or p["variant_is_parent_anchor"] for p in selected),
            certified_unseen_pairs=0)
    write_json(output / "checkpoint_metadata.json", checkpoints)
    write_csv(output / "parent_overlap.csv", parent_rows)
    write_csv(output / "endpoint_overlap.csv", endpoint_rows)
    write_csv(output / "pair_overlap.csv", pair_rows)
    write_csv(output / "homology_hits.csv", hits)
    summary["output_files"] = [dict(path=name, sha256=digest(output / name), bytes=(output / name).stat().st_size) for name in (
        "checkpoint_metadata.json", "parent_overlap.csv", "endpoint_overlap.csv", "pair_overlap.csv", "homology_hits.csv")]
    write_json(output / "summary.json", summary)
    print(json.dumps(dict(cohorts=summary["cohorts"], similarity_hits=len(hits), unique_endpoints=len(endpoint_rows)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Runs/vendor/ThermoMPNN-D")
    parser.add_argument("--cache", default="Runs/thermompnn-overlap-20261129")
    parser.add_argument("--output", default="Analysis/thermompnn_overlap")
    parser.add_argument("--raw-zip", default="Data/raw/megascale/Processed_K50_dG_datasets.zip")
    parser.add_argument("--biopython-path")
    run(parser.parse_args())
