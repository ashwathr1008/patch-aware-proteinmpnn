# Kirti eight-fold independence audit

**Result: zero known constraint crossings in a conditional replay; actual runs remain unverified.**
This audit does not establish that Kirti's saved checkpoints used independent folds. Her
prepared cohort, per-fit predictions and campaign run records are not available in the three
local worktrees searched, including ignored files. The published endpoint aggregates report
68,273 contrasts and 84 families, but do not contain their per-fold identities or input hashes.

The replay uses all 84 families in the pinned 208-domain HSSP mapping, eight folds and seed 7.
It matches the exact `partition` function from commit
`93da2aa8f61e6e13d365896d643e68295024d356`: sort families, shuffle once, distribute by stride;
bucket *i* is test for fold *i*, the next bucket is validation, and six buckets are training.
The saved driver filters unresolved, zero-effect and frozen-reference-missing contrasts
**before** constructing this family list. The aggregate count alone cannot prove the actual
filtered family identities, and dropping a family can change the shuffle.

## What was checked

- The replay covers 208 HSSP domains. **144 have inherited V2 group metadata; 64 do not.**
  The 144 intersect 66 recorded full-source components. The corrected eligible subset is
  140 parents in 63 components, as in the corrected experiments.
- All 337 V2 source parents and their recorded links are unioned before restricting to the
  replay. Excluded parents therefore remain possible bridges.
- The recorded audit contains 195 inherited-group edges, 77 HSSP-family edges and 14 exact
  source-sequence edges. Respectively 59, 77 and 12 have both endpoints among the replayed
  domains. None crosses replay buckets, and no transitive connected component crosses them.
- The known corrected component joining HSSP families **2LC2 and 5UP5** stays together in
  **bucket 7**. Different family labels alone therefore do not demonstrate leakage here.
- The 14 exact-sequence edges are recorded comparisons across the full V2 source. They are
  **not an exhaustive comparison of Kirti's actual contrast endpoint sequences**. That check
  remains unavailable for the 68,273-row fitted cohort, including the 64 domains outside V2.

The HSSP grouping itself uses a heuristic candidate screen. Neither this replay nor the
original mapping establishes the absence of all remote homology. This audit tests declared
constraints; it does not redefine biological families or change any folds.

## Evidence and limits

[summary.json](summary.json) records counts, limitations, input hashes and output hashes.
[reconstructed_assignments.json](reconstructed_assignments.json) gives all 208 domain names,
family labels, test buckets, validation folds and available corrected-component/group mappings.
The code uses the committed [corrected split audit](../../family_retraining/split_audit.json)
and [HSSP mapping](../../homology_domains/hssp/domain_clusters.json); the 340 MB V2 manifest
is not required to replay this audit. These are checks of previously recorded constraints,
not fresh extraction of all V2 sequences.

Pinned source snapshots are in [../sources/kirti](../sources/kirti/manifest.json), with exact
Git blob and SHA256 identities. In that snapshot, `train_patch_head.py:339` defines partitioning;
`train_three_heads.py:153` starts cohort loading. The original
`Planning/Dataset_Expansion.md:11` at the same commit identifies the older
`dG_for_double_mutants_Fig4.csv` source. The hydrated final-release Dataset2/3 ZIP is a different
source: no labels, filters or endpoint rows were silently substituted from it.

To verify the actual campaign, obtain its `contrasts.csv`, `frozen_contrasts.csv`,
`summary.json`/configuration, `run_record.json` with input SHA256 values, and per-fit
`predictions.csv`. Exact endpoint sequences, or hash-matched parent structures plus prepared
position mappings and `lengths.npy`, are needed for the complete sequence check. Checkpoint
hashes tied to individual fits are needed for checkpoint-level provenance. Public summary
booleans are retained as published claims, not independently reproduced verification.

## Reproduce

From the repository root, using Python 3.10 or later and only the standard library:

```powershell
python Analysis/experiment_registry/fold_audit/audit.py
python -m unittest discover -s Analysis/experiment_registry/fold_audit -p test_audit.py
```

The 13 tests cover excluded-parent bridging, same-bucket family merges, cross-bucket exact
sequence identity including reversed arrangements, exact driver filtering, pinned-source
partition parity, missing sequence evidence, wrong input hashes, an unrecorded frozen-reference
filter, incomplete predictions and wrong observed folds. No training or model inference occurs.

The same tool can audit later-supplied campaign artifacts in a separate output directory:

```powershell
python Analysis/experiment_registry/fold_audit/audit.py --cohort path/to/contrasts.csv --frozen path/to/frozen_contrasts.csv --run-record path/to/run_record.json --predictions path/to/predictions.csv --endpoint-sequences path/to/endpoints.json --output path/to/new_audit
```

`endpoints.json` maps each prepared `contrast_id` to its two full sequence strings. Alternatively,
the prepared cohort may contain `sequence_a` and `sequence_b`. Missing sequences remain
explicitly incomplete. The tool checks input hashes and complete test predictions for every
configured head and seed; even a passing saved-prediction check does not inspect checkpoints
or independently prove the execution of the recorded training configuration. Keep subsequent
artifact-backed audits separate from this dated conditional replay.
