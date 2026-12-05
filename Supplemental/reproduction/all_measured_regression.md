# Supplemental all-measured regression reproduction

Historical or separate workflow. Its cohort, checkpoints, schedules, and validation claims do not describe the final report's main 149-feature experiment. Commands assume execution from the repository root with the stated inputs restored. Dated deadlines, paths, allocations, and software availability are historical records.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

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


## All-measured local regression extension

[`Analysis/full_local_heads`](../../Analysis/full_local_heads) keeps the original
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
