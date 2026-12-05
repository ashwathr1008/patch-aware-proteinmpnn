# Stability-head implementation and reproduction

The final report's main experiment uses **149 features per residue**, frozen
ProteinMPNN, and whole-chain mean, local mean, or local attention. All 24 primary
ranking/regression fits are complete. Validation selected local attention for
ranking and whole-chain mean for regression. Start with the [final report and
evidence guide](../../Documentation/Final_Report/README.md), [main
results](../../Analysis/local_heads/README.md), and [matched-head reproduction
section](#matched-local-heads-with-ranking-and-regression).

The [173-feature extension](../../Analysis/swap173/README.md) is an exploratory
ablation in the final report. It has its own protocol and 12 completed fits. The
[central registry](../../Analysis/experiment_registry/README.md) retains the other
studies and provenance checks. The workflows below preserve their original
cohorts and configurations and are not one interchangeable benchmark.

## Separate expanded mixed-pool workflow

The [mixed-pool mask command](build_masks.py) now loads the validated dataset and
requires complete pool/recorded-mask coverage before writing output. Its default
acceptance count is 30,082; another audited cohort must explicitly set
`--expected-recorded-masks`. The neighborhood rule is unchanged. Run the 34
geometry and real command-line regression tests with:
`python -S -B -m unittest discover -s Code/scorer -p "test_build_masks*.py"`.
See the [separate mixed-study conclusions](../../Analysis/experiment_registry/kirti_latest_20261130/README.md)
for the completed larger mixed-pool experiment and its remaining provenance limits.

## Historical whole-chain regression interface

The following describes the original `train.py` interface and preparation steps.
For the main report's corrected cohort, ranking objective, and local readouts,
use the [matched-head section](#matched-local-heads-with-ranking-and-regression).

This predictor is separate from `features.py` (conditional log probabilities) and
from frozen-model likelihood scoring. It captures the final decoder hidden state
at `W_out` using a temporary pre-hook, preserving the pinned upstream forward,
autoregressive masks and checkpoint weights. It concatenates the checkpoint's
21-symbol identity one-hot, applies a nonlinear residue MLP, masked mean pooling
over the complete chain and a shared scalar projection. Predictions are variant
minus reference scores, in **kcal/mol, positive = destabilizing**. Absolute scores
are not calibrated folding free energies. Only differences are supervised.

ProteinMPNN is frozen, always evaluated with coordinate noise zero, and run under
`torch.no_grad()`. Sequences are teacher-forced: no amino acids are sampled.
Training uses MSE and one fixed-set decoding order per pair per update; validation
and test average predicted differences over the entire shared fixed order set.
Best validation MAE selects the head; test is evaluated only after selection.
Metrics include MAE, RMSE and within-parent Spearman, both overall and for measured
composition-preserving pairs. Constant/undersized ranking groups return null.

## Historical V2 preparation and input schema

Stages 1–3 are implemented by `prepare_training.py`. Install
`requirements-preparation.txt`, then run `python Code/scorer/prepare_training.py`
from the repository root. The prepared dataset is
`Data/processed/vani_training_v2/stability_pairs.json`; summaries, a measurement
SQLite database with row provenance, checked PDBs, mapping exclusions and split
definitions are saved beside it. The output directory must be new. ProteinMPNN
is available at `Runs/vendor/ProteinMPNN`, at the pinned
revision, with `vanilla_model_weights/v_48_020.pt`; the real-checkpoint integration
test passes. Source verification normalizes Windows CRLF line endings to LF.
These preparation steps predate the corrected main experiment. Preparation alone
does not train a model. Existing raw `deltaG` swap extraction is not automatically
an eligible training cohort.
Preparation uses numeric `dG_ML` and `ddG_ML`, excludes censored/filtered values,
checks canonical sequences and mutation names (including dmutv and hnet scans),
and averages repeated measured `dG_ML` for each parent/sequence. Targets are
reference minus variant `dG_ML`, making positive values destabilizing. All source
rows and label/interval values are retained in `measurements.sqlite`. Never label
arbitrary swapper outputs or use ProteinMPNN likelihood as ground truth.

Preparation checks every mapped reference pair using global Levenshtein similarity
(`1 - edit_distance/max_length`), linking at >=0.40 by connected components. It
also merges parents sharing any identical accepted measured sequence, then assigns
entire groups approximately 70/15/15 with seed 7 **before** generating pairs. This
is a conservative sequence-similarity leakage guard, not proof that remote homology
is absent. The complete link audit and actual split sizes are saved in
`stage2_splits.json`. Custom manifests still require documented group provenance.

The input JSON schema is illustrated below (one parent/pair shown; actual training
requires nonempty train, validation and test partitions):

```json
{
  "schema_version": 1,
  "label_source": "dataset DOI/release and measured table",
  "quality_policy": "versioned filtering, replicate and censoring rules",
  "units": "kcal/mol",
  "sign_convention": "positive_stabilizing",
  "homology": {
    "method": "externally audited clustering method",
    "parameters": {"identity_threshold": 0.3, "coverage": 0.8},
    "audit_source": "path or identifier of clustering audit"
  },
  "parents": [{
    "parent_id": "parent1", "homology_group": "family1", "split": "train",
    "reference_sequence": "ACDE", "pdb_path": "parent1.pdb",
    "pdb_sha256": "REPLACE_WITH_SHA256", "chain": "A"
  }],
  "pairs": [{
    "pair_id": "measured1", "parent_id": "parent1",
    "reference_sequence": "ACDE", "variant_sequence": "CADE",
    "label_kind": "experimental_ddg", "measurement_id": "source row IDs",
    "ddg": 0.5
  }]
}
```

Here `ddg` is always the measured variant-minus-reference effect under the declared
source sign convention; positive-stabilizing input is negated. kJ/mol is divided
by 4.184. Parent sequence must exactly equal the selected complete canonical PDB
chain, with no omitted/unresolved residues. Indels and incomplete mappings fail.
Pairs can compare two experimentally measured reverse arrangements on the original
parent backbone: `pair_kind: measured_swap` requires measured row IDs for both
sequences. Such a pair need not have a mutant-specific structure. The full sequences
remain aligned to the verified parent chain. Homologous/identical parents must
stay together. Parent PDB paths are relative to
the manifest. Residue mappings, structure hashes and split assignments are saved.

## Historical whole-chain regression commands

For swap-only training, use
`--data Data/processed/vani_training_v3/stability_pairs.json` and a separate output
such as `Results/stability-head-swaps-v3`. Generate this subset reproducibly with
`python Code/scorer/prepare_swaps_only.py`. It retains all 51,898 actual
composition-preserving comparisons, including WT-to-swap pairs classified as
`reference_variant`; filtering only `pair_kind == measured_swap` would miss these.
Experimental labels and original v2 parent/homology splits are unchanged. Only
parents represented by retained pairs are included. The v2 mixed dataset remains
available for a separate comparison run.

Use a Python environment with the project's compatible PyTorch and NumPy builds:

```powershell
python Code/scorer/train.py --data Data/processed/vani_training_v2/stability_pairs.json --mpnn-dir Runs/vendor/ProteinMPNN --checkpoint Runs/vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt --output Results/stability-head --device cpu --orders 8
python -m unittest discover -s Code/scorer -p "test_*.py"
```

Contract tests use a tiny causal decoder and exercise one training/save/restore
cycle. To additionally verify capture against the real pretrained forward, set
`PROTEINMPNN_DIR` and `PROTEINMPNN_CHECKPOINT` before running tests. That integration
test otherwise explicitly skips. Identical-sequence differences can have numerical
roundoff at roughly floating-point precision; they should be zero within tolerance.

Use a fresh output directory. `head.pt` saves only head weights and configuration;
`config.json` records vocabulary mapping, checkpoint hash, fixed orders, dimensions,
seed, optimization settings and frozen-weight/head-gradient verification.
`splits.json`, `dataset.json`, `history.json` and `test_metrics.json` retain split,
source, mapping, selection and per-pair evaluation provenance. Backbone dimensions
and layer counts are inferred from the checkpoint; the upstream source must match
the repository pin. Only the standard full-backbone, 21-symbol checkpoint family
is supported; tensor shapes cannot establish a different vocabulary's semantics.

## Cached CPU training and batching

The prepared 10,000-pair run uses 7,000 training, 1,500 validation and 1,500 test
pairs from `Data/processed/vani_training_v3_10k/stability_pairs.json`. Pairs were
sampled separately inside the existing v3 partitions (seed 137): no parent or
homology group changes partition. Selecting some pairs from a protein does not
require keeping every other pair, provided all retained pairs preserve that
protein's original partition. Labels and pair IDs are unchanged. Reproduce the
selection with `python Code/scorer/prepare_10k.py` into a fresh output directory.

Run from the repository root:

```powershell
py -3.12 Code/scorer/run_v3_10k.py --dry-run
py -3.12 Code/scorer/run_v3_10k.py
```

The second command starts the complete run: build/resume the fixed eight-order
cache, then train the head and evaluate. Settings are recorded in
`Code/scorer/run_v3_10k.json`: CPU, 12 threads, 30 epochs, 64 pairs per head batch,
eight sequences per extraction batch. Output is `Results/stability-head-swaps-v3-10k/`.
`--precache-only` builds just the cache. Re-running resumes cache construction;
it does not resume interrupted head epochs or overwrite a completed run. The
launcher uses an active PyTorch installation, or the local matching-Python package
cache at `Data/cache/scorer_test_packages/` when available; that fallback is local
and ignored by Git. On another machine, install compatible PyTorch and NumPy first.

Training now uses a persistent SQLite feature cache by default. Only frozen decoder
features and masks are cached; experimental labels, head outputs and gradients are
never cached. Unique missing sequences on the same backbone and decoding order are
extracted together (`--feature-batch-size`, default 8). The head uses padded,
masked batches of labelled pairs (`--batch-size`, default 64). Each training pair
still draws one shared reference/variant order from its fixed set. Evaluation
averages scalar predictions over every shared order, not averaged feature vectors.

Start v3 CPU training with automatic, on-demand caching:

```powershell
python Code/scorer/train.py --data Data/processed/vani_training_v3/stability_pairs.json --mpnn-dir Runs/vendor/ProteinMPNN --checkpoint Runs/vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt --output Results/stability-head-swaps-v3 --device cpu --orders 8 --batch-size 64 --feature-batch-size 8 --cache-dir Data/cache/stability_features
```

To build/resume the complete feature cache separately, run that command with
`--precache-only` appended. It extracts every required sequence/order combination,
prints per-parent progress, and does not train or create the output run directory.
Then run the command without that flag. The first extraction is still expensive;
on-demand training may encounter new orders in later epochs. Once an entry exists,
subsequent epochs/runs reuse it without ProteinMPNN inference. Head training is not
resumable from interrupted epochs; only completed feature-cache batches resume.

Cache entries depend on the checkpoint weights/hash, upstream source, vocabulary,
PyTorch version, device, all backbone/mask/index tensors, full sequence and explicit
decoding order. Float32 values are saved without quantization. Checksums detect
damaged entries. A 256-entry RAM LRU bounds resident cache memory; remaining entries
stay on disk. The complete eight-order v3 cache can require tens of GB, so choose a
cache directory with sufficient free space. Smaller extraction batches reduce peak
ProteinMPNN memory without changing the selected pairs/orders. Use one writer per
cache directory at a time. `history.json` and `config.json` record cache hits/misses,
extraction calls and batch settings. Mini-batching changes the optimization schedule
from the old one-pair updates; numerical equivalence tests compare predictions and
gradients at fixed weights, not identical learning curves.

## Corrected family split and matched retraining

The November 28 correction is specified in
[`Analysis/family_retraining/protocol.json`](../../Analysis/family_retraining/protocol.json).
The original v3 splits cross some of the declared HSSP groups. Use the new
preparer for the corrected comparison; increasing epochs on the old partitions
does not repair that problem.

`prepare_family_split.py` joins the full v2 parents by HSSP membership,
inherited similarity groups, and identical measured sequences before excluding
parents without HSSP coverage or composition-preserving pairs. Excluded parents
still contribute transitive links. Whole connected components receive one
deterministic split, independently of experimental effect values and predictions.
The audit records exclusions, source hashes, split transitions, and overlap checks.
This is an internal resplit of previously used data. The heuristic grouping does
not certify that every remote homologue has been found.

From the repository root, with the full v2 Git LFS manifest and structures present:

```powershell
python -B Code/scorer/prepare_family_split.py
python -B Code/scorer/train_family_heads.py check --config Code/scorer/run_family_heads.json
python -B Code/scorer/train_family_heads.py precache --config Code/scorer/run_family_heads.json
python -B Code/scorer/train_family_heads.py train --config Code/scorer/run_family_heads.json
python -B Code/scorer/train_family_heads.py evaluate --config Code/scorer/run_family_heads.json
python -B Analysis/family_retraining/summarize.py
```

Set the backbone, cache, output, and device paths in the run configuration for
the local machine before starting. The committed configuration refers to the
existing RTX 4090 workstation's sibling ProteinMPNN checkout. Preparation refuses
to overwrite an existing dataset. Training supports epoch-boundary optimizer/RNG
recovery with `train --resume`; completed unchanged fits are skipped. A changed
plan, dataset, code signature, or checkpoint is rejected.

For a different checkout, copy `run_family_heads.example.json` to a new local
configuration and set the backbone paths and available device/memory. This
portable example uses `Runs/vendor/ProteinMPNN`; the original run configuration
is retained unchanged as evidence of the completed experiment.

The matched runs use the same whole-chain MSE head and the same number of training
pairs. Only training composition differs. Both select checkpoints on the exact
same swap-validation set, unlike the earlier mixed experiment's overall mixed
validation criterion. Three initialization seeds are fixed in advance; no best
seed is selected using test performance. Test inference is a separate command
that requires all six fits to complete. `head.pt`, resumable `last.pt`, histories,
validation predictions, split definitions, provenance, and final test predictions
are saved under the configured output directory. The independent summarizer
rechecks predictions against the manifests and reports three-seed variability
and uncertainty from resampling the corrected components.

The prepared cohort has 140 parents in 63 components. Each head has 40,492
training pairs and the same 1,500 validation and 1,500 test swaps; the sampled test
contains 21 parents in eight components. These counts are verified in
[`split_summary.json`](../../Analysis/family_retraining/split_summary.json).
The earlier 10k benchmark used different examples and partitions. A historical
numerical comparison is useful, but it is not a controlled before/after estimate
of the effect of fixing leakage. The expanded local-head experiment below keeps
these all-measured results as a separate baseline. The separate
[corrected ThermoMPNN-D benchmark](../../Analysis/thermompnn_corrected/README.md)
now includes a [checkpoint and overlap audit](../../Analysis/thermompnn_overlap/README.md).
All 21 corrected test-parent sequences occur in the authors' published training
or validation partitions. Exact released-checkpoint membership remains
unverified, so those baseline results are descriptive rather than clean
external validation.

The six November 28 fits and held-out evaluations are complete. All runs selected
epoch 1 and stopped at epoch 9. Independently recomputed test MAE (mean plus/minus
sample SD across three seeds) is 0.5486 +/- 0.0031 kcal/mol for swap-only training
and 0.6095 +/- 0.0130 for mixed training. The paired corrected-component bootstrap
interval for swap minus mixed MAE is [-0.0972, -0.0253] kcal/mol, conditional on
these three seeds and eight test components. See the
[`result summary`](../../Analysis/family_retraining/summary.json),
[`comparison table`](../../Analysis/family_retraining/metrics_summary.csv), and
[`verification record`](../../Analysis/family_retraining/verification.json).
Checkpoints and full prediction records are local under
`Results/family-retrain-20261128/{swap,mixed}/seed-{137,271,409}/`.

Compact predictions for all six fits, the common test pairs, and all training
histories are published under `Analysis/family_retraining/`. Verify their metrics
and checkpoint-selection records without PyTorch, checkpoints, or the feature
cache:

```powershell
python -B Analysis/family_retraining/verify_published.py
```

The publication manifest records hashes of these tables and their local source
artifacts. Published report paths are relative to the repository. Original local
run records remain unchanged. Model checkpoints, full prepared manifests, and
the feature cache are excluded from Git under the repository's storage policy.

The separate [thirty-epoch duration check](../../Analysis/training_duration/README.md)
resumes these six trajectories from their original epoch-nine optimizer/RNG
states and runs through epoch 30 with early stopping disabled. It keeps the
original data and optimizer settings, selects on the same validation set, and
does not score the test set. The linked report contains all curves, checkpoint
choices, source hashes, and reproduction commands; raw continuation checkpoints
remain under `Results/family-duration-20261129/`.
All six continuations completed epoch 30 and retained epoch 1. Mean validation
MAE at epoch 30 was 0.5759 for swap-only and 0.6096 for mixed training, compared
with retained bests of 0.5311 and 0.5620. No new test inference was performed.

## Matched local heads with ranking and regression

The extension in [`Analysis/local_heads`](../../Analysis/local_heads/) preserves
the six all-measured baseline fits above. It keeps the corrected family split and
applies Kirti's replicate/uncertainty rule to reconciled original assay records.
The resulting cohort has 26,408 training pairs per condition, 952 shared validation
swaps and 885 shared test swaps. All three readouts use the same frozen 149-channel
features. Swap-only whole-chain, local-mean and local-attention heads are each
trained for ranking and regression; a mixed-data whole-chain head is trained for
both objectives as well. Three seeds give 24 primary fits plus one validation-only
shuffled-label control. Ranking scores are dimensionless; MAE is reported only
for regression outputs in kcal/mol.

The strict `measured_swap` filter applies to swap-only training and common
holdouts. Mixed training intentionally includes ordinary resolved mutations;
6,347 of its 26,408 training pairs are composition-preserving swaps.

Reproduce in a checkout with the full V2 manifest, V3 measurements SQLite, raw
MegaScale archive, checked backbones and pinned ProteinMPNN checkout available:

```powershell
git lfs pull --include="Data/processed/vani_training_v2/stability_pairs.json,Data/processed/vani_training_v3/measurements.sqlite,Data/raw/megascale/Processed_K50_dG_datasets.zip" --exclude=""
python -B Code/scorer/prepare_family_split.py
python -B Code/scorer/prepare_local_cohort.py --source Data/processed/family_retrain_20261128/swap_only/stability_pairs.json --mixed-source Data/processed/vani_training_v2/stability_pairs.json
python -B Code/scorer/train_local_heads.py check --config Code/scorer/run_local_heads.example.json
python -B Code/scorer/train_local_heads.py precache --config Code/scorer/run_local_heads.example.json
python -B Code/scorer/train_local_heads.py train --config Code/scorer/run_local_heads.example.json
python -B Code/scorer/train_local_heads.py select --config Code/scorer/run_local_heads.example.json
python -B Code/scorer/train_local_heads.py evaluate --config Code/scorer/run_local_heads.example.json
```

Copy the example configuration and set paths/device/memory for the machine before
starting. The actual `run_local_heads.json` preserves this run's workstation paths.
Preparation refuses to replace an existing cohort. Training supports
epoch-boundary recovery with `train --resume`; test evaluation requires every fit
and the control to finish, followed by frozen validation selections. Both objectives
use identical swap holdouts; no test-based architecture, seed or epoch selection
is permitted. Full datasets, feature caches and checkpoints remain local.
The `evaluate` action also scores the frozen full-chain ProteinMPNN reference,
after verifying its cached-state projection against the upstream forward output.

After evaluation, export the compact result bundle and verify its metrics using
only the published tables. Use the output directory from the chosen configuration:

```powershell
python -B Analysis/local_heads/publish_cohort.py
python -B Analysis/local_heads/publish_results.py --run Results/local-heads-repeat
python -B Analysis/local_heads/verify_published.py
```

The cohort publisher archives full audits locally before writing compact views.
The result publisher checks all completed checkpoints, validation selections and
test predictions before exporting. The standalone verifier recomputes metrics,
paired intervals, derived tables and checkpoint choices without model weights.

## All-measured local regression extension

[`Analysis/full_local_heads`](../../Analysis/full_local_heads/) keeps the original
40,492 training pairs and 1,500/1,500 shared validation/test swaps. It reuses the
six original whole-chain checkpoints and adds three local-mean and three
local-attention fits, all with the original MSE protocol. No uncertainty filter
is applied. Valid two-site swaps labeled `reference_variant` remain included.

The original six checkpoint/run folders are required for reuse. If they are not
available, reproduce the original family-head experiment above first. Copy
`run_full_local_heads.example.json` and point its `reuse_root`, datasets, backbone
and cache to that completed run. Then run:

```powershell
python -B Code/scorer/train_full_local_heads.py check --config Code/scorer/run_full_local_heads.example.json
python -B Code/scorer/train_full_local_heads.py reuse --config Code/scorer/run_full_local_heads.example.json
python -B Code/scorer/train_full_local_heads.py train --config Code/scorer/run_full_local_heads.example.json
python -B Code/scorer/train_full_local_heads.py select --config Code/scorer/run_full_local_heads.example.json
python -B Code/scorer/train_full_local_heads.py evaluate --config Code/scorer/run_full_local_heads.example.json
python -B Analysis/full_local_heads/publish_full_results.py --run Results/full-local-heads-repeat
python -B Analysis/full_local_heads/verify_full_published.py
```

Reuse verifies source hashes/settings and reproduces validation predictions
before copying checkpoint bytes. Existing test predictions are imported only
after all six new fits finish and validation architecture selection is frozen.
The resulting twelve-fit report verifies the original six predictions and MAEs
against the preserved all-measured result bundle. Local inference gathers the
same ten-position region for both arrangements before applying the head.

## Mixed-data 10k comparison

The mixed subset is `Data/processed/vani_training_v2_mixed_10k/stability_pairs.json`:
7,000 train, 1,500 validation and 1,500 test pairs, including 1,130 swaps overall
(737/198/195 respectively). Labels and source parent/group partitions are preserved.
It is a natural sample of the mixed data, not a swap-balanced dataset. Reproduce
it into a fresh directory with:

```powershell
py -3.12 Code/scorer/prepare_10k.py --mixed --source Data/processed/vani_training_v2 --output Data/processed/vani_training_v2_mixed_10k --report Analysis/scorer_training_data/mixed_10k_summary.json
```

Run the shared launcher with the separate mixed configuration:

```powershell
py -3.12 Code/scorer/run_v3_10k.py --config Code/scorer/run_mixed_10k.json --dry-run
py -3.12 Code/scorer/run_v3_10k.py --config Code/scorer/run_mixed_10k.json
```

Output is `Results/stability-head-mixed-v2-10k/`; the swap-only output is preserved.
The main checkpoint is selected on overall mixed validation MAE. After training,
an additional `shared_v3_swap_test_metrics.json` evaluates the mixed head on the
same 1,500 held-out swaps used for the previous swap-only run. Family and exact
sequence overlap with mixed training/validation are checked before launch and
evaluation. This extra test does not select or update the head. Compare that file
against the swap-only run's `test_metrics.json`; the two main test manifests differ.
The launcher's sibling `.status.json` records cache/training/shared-test phases
or failure. A background launch also has sibling `.stdout.log`, `.stderr.log`, and
`.process.json` files under `Results/`; do not launch a second writer concurrently.

## Score existing swapper candidates

The helper below is for whole-chain regression checkpoints. Local readouts need
the region-aware inference used in `train_local_heads.py` or
`train_full_local_heads.py`; applying a whole-chain mask to a local-mean checkpoint
changes its prediction. Ranking checkpoints produce dimensionless preferences,
not calibrated energy differences in kcal/mol.

From Python with `Code/` on `sys.path`:

```python
from scorer.train import load_predictor
from scorer.data import load_dataset, backbone_features, fixed_orders
from scorer.predictor import score_swapper_candidates

extractor, head, config = load_predictor("Results/stability-head/head.pt", mpnn_dir, checkpoint)
_, parents, _ = load_dataset("Data/processed/vani_training_v2/stability_pairs.json")
parent = parents[parent_id]  # already sequence/backbone verified
orders = config["orders"].get(parent_id) or fixed_orders(
    len(parent["reference_sequence"]), config["order_count"], config["seed"], parent_id)
predictions = score_swapper_candidates(
    extractor, head, backbone_features(parent, "cpu"),
    parent["reference_sequence"], swapper_pair_records, orders)
```

Candidates use the existing `original_sequence`, `permuted_sequence`, `pair_id`
and one-based `patch_indices` fields. Lower predicted ΔΔG is preferable under the
normalized convention; this is a prediction, not experimental validation.
Extraction batches the reference and candidates and is intended for sequential,
single-process use (temporary hooks must not share a model across concurrent calls).
