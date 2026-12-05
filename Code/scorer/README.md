# Stability-head implementation and reproduction

This guide covers the final report's **149-feature main experiment**. Whole-chain mean, local mean, and local attention use the same frozen ProteinMPNN representation. Both ranking and regression were fitted at seeds 137, 271, and 409, giving 24 primary fits. Validation selected local attention for ranking and whole-chain mean for regression.

Start with the [final report evidence guide](../../Documentation/Final_Report/README.md), [main protocol](../../Analysis/local_heads/protocol.json), and [published results](../../Analysis/local_heads/README.md). The [173-feature experiment](../../Analysis/swap173/README.md) is an exploratory extension with 12 additional fits.

## Verify the published numerical evidence

Run from the repository root:

```powershell
python -S -B Analysis/local_heads/verify_published.py
python -S -B Analysis/experiment_registry/build_registry.py --check
```

These commands recompute or verify saved evidence without training, model inference, or a GPU. The [complete baseline audit](../../Analysis/final_report_audit/README.md) documents paired accuracy, signed-Spearman, and zero-reference comparisons. This is distinct from rerunning the full extraction and training pipeline.

## Repeat inference from selected checkpoints

The [main 149-feature inference replay](../../Analysis/final_report_reproducibility/) uses bundled held-out inputs and 24 selected head checkpoints, with the pinned upstream ProteinMPNN model supplied separately. It re-extracts features without reusing the old feature cache, evaluates all 885 test pairs, and compares preferences, predictions, and metrics against published records. This verifies saved-checkpoint inference, not new training or checkpoint selection. Consult the bundle for its recorded environment, tolerances, and outcome.

## Implementation

[predictor.py](predictor.py) captures the 128-dimensional decoder state immediately before the frozen output projection and appends 21 residue-identity indicators. [local_heads.py](local_heads.py) applies a shared 149→64→64 residue MLP, followed by whole-chain mean, ten-residue local mean, or four-head local attention. Attention has 16 channels per head, a residual connection, layer normalization, local mean pooling, and a bias-free scalar projection.

Both endpoints share a parent backbone and decoding order. Training samples one order per pair. Evaluation averages head predictions over eight orders. The measured target is reference minus variant stability, positive for destabilization. Native implementation score orientation and exported reporting orientation are documented in the saved prediction analysis. Ranking scores are dimensionless. Regression differences are in kcal/mol.

## Matched local heads with ranking and regression

The main study in [`Analysis/local_heads`](../../Analysis/local_heads/) uses the
corrected family split and applies the replicate/uncertainty rule to reconciled
original assay records. The all-measured regression cohort is a separate study.
The resulting cohort has 26,408 training pairs per condition, 952 shared validation
swaps and 885 shared test swaps. All three readouts use the same frozen 149-channel
features. Swap-only whole-chain, local-mean and local-attention heads are each
trained for ranking and regression. A mixed-data whole-chain head is trained for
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
is permitted. Full training inputs and feature caches require local restoration
or preparation. The 24 selected main-study checkpoints and test inputs are
published in the [inference replay bundle](../../Analysis/final_report_reproducibility/),
which records the repeat's outcome and any unmet tolerance checks.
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

## Exploratory 173-feature reproduction

The [173-feature protocol and result bundle](../../Analysis/swap173/README.md) preserve the exact feature construction, partitions, fits, checkpoint records, and verification commands. Implementation is in [train_swap173.py](train_swap173.py), with the recorded workstation configuration in [run_swap173.json](run_swap173.json). Adapt restored input and output paths before use. These additional features change the first layer's size and do not constitute a controlled comparison of information content alone.

## Separate and historical workflows

Their executable code remains at its original paths. Reproduction instructions are archived with their own cohorts and assumptions:

- [All-measured corrected-family regression and local-head extension](../../Supplemental/reproduction/all_measured_regression.md): 1,500 test swaps without the main uncertainty screen.
- [V2/V3 preparation, 10k CPU training, caching, and candidate scoring](../../Supplemental/reproduction/legacy_stability_heads.md): earlier datasets and partitions.
- [Expanded mixed-pool workflow](../../Supplemental/reproduction/expanded_mixed_pool.md): separate mask and protocol conventions.
- [Local generation and compatibility pilot](../../Supplemental/reproduction/local_pilot.md): frozen-model engineering and compatibility checks.

These records are not evidence of reproducibility for the final experiment. The [supplemental index](../../Supplemental/README.md) distinguishes historical material from current findings.
