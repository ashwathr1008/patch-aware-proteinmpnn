# Larger swap-only training and validation tuning

All new code, generated data, cache writes and experiment outputs are under `Analysis/comparison/`. Existing scorer code and source datasets are reused without edits. Long training has not been launched.

## Data

The expanded manifest is `data/expanded_swaps/stability_pairs.json`: **29,631 training + 1,500 validation + 1,500 test = 32,631 experimentally labelled composition-preserving pairs**. Only the original V3 training partition expands. Validation/test examples, labels, parent assignments and homology groups match `Data/processed/vani_training_v3_10k/` exactly. Structure paths point to existing V3 PDB files; keep those files available.

The preparation script verifies source hashes, alignment and split isolation using the existing dataset loader. `data_summary.json` records hashes and held-out fingerprints. Targets are experimental reference dG minus variant dG, in kcal/mol; positive means destabilizing. No labels are invented for swaps.

## Prespecified experiments

`plan.json` defines these six trials. All use the same validation set, decoding orders and initialization seed 137.

| Trial | Training pairs | Learning rate | AdamW weight decay | Hidden width |
| --- | ---: | ---: | ---: | ---: |
| small_control | 7,000 | 0.001 | 0.01 | 64 |
| large_control | 29,631 | 0.001 | 0.01 | 64 |
| large_lower_lr | 29,631 | 0.0003 | 0.01 | 64 |
| large_stronger_decay | 29,631 | 0.001 | 0.1 | 64 |
| large_smaller_head | 29,631 | 0.001 | 0.01 | 32 |
| large_combined | 29,631 | 0.0003 | 0.1 | 32 |

The two controls estimate the effect of adding training data under the same new early-stopping protocol. Maximum 100 epochs, patience 8, minimum meaningful validation MAE improvement 0.001 kcal/mol. Every strictly better validation checkpoint is retained, including improvements smaller than the patience threshold. Batch size 64; CPU threads 12. Change thread count before starting if necessary.

The initial screen uses one seed. For a more reliable comparison, prespecify additional seeds (for example `[137, 271, 409]`) before launching any trials. The winner is selected by mean best validation MAE across those seeds; inference uses the first prespecified seed rather than choosing a seed using test performance. Plan/data/code hashes prevent silently mixing incompatible completed trials.

## Commands

Run from the repository root, using the existing Python 3.12 environment:

```powershell
py -3.12 -B Analysis/comparison/prepare_training_experiments.py
py -3.12 -B Analysis/comparison/train_experiments.py check
```

Optionally build/resume all training and validation features first:

```powershell
py -3.12 -B Analysis/comparison/train_experiments.py precache
```

Start the six training trials:

```powershell
py -3.12 -B Analysis/comparison/train_experiments.py train
```

`precache` is optional: training generates missing features automatically. Frozen ProteinMPNN runs in evaluation mode with zero coordinate noise and no gradients. Sequence pairs share reference structure and decoding order. Evaluation averages eight fixed shared orders. Existing compatible features in `Data/cache/stability_features/` are read only; new features go to `training_experiments/cache/` and are reused across trials. Cache building can dominate CPU runtime and consume substantial disk space. No new runtime estimate has been measured for this expanded dataset.

Completed trials are skipped when unchanged. An interrupted trial retains its checkpoint/history for inspection, but does not resume optimizer state: move that trial's incomplete `seed-137` folder elsewhere under this experiment directory before restarting. The feature cache survives interruption and resumes missing entries.

After all trials finish, `selection.json` records the validation-selected trial. Then run the separate test command:

```powershell
py -3.12 -B Analysis/comparison/train_experiments.py test
```

This evaluates only the selected head and writes `final_test_metrics.json`, including MAE, RMSE, within-protein Spearman ranking and individual predictions. It refuses to overwrite a completed test evaluation. Do not tune parameters based on this file. This existing test set has already been inspected in earlier comparisons; it is not a new blind external test. ThermoMPNN training overlap remains unresolved, so improved scores alone do not establish superiority on unseen proteins.

## Files and outputs

Training implementation: `Analysis/comparison/train_experiments.py`; early stopping/cache overlay: `experiment_support.py`; preparation: `prepare_training_experiments.py`; regression tests: `test_training_experiments.py`.

Each `training_experiments/runs/<trial>/seed-137/` contains `head.pt`, `config.json`, `splits.json`, `signature.json`, `history.json`, `validation_metrics.json` and `complete.json`. The checkpoint includes the head state, inferred input dimension, vocabulary mapping, backbone checkpoint hash, orders and target conventions. Configuration records unchanged backbone digests and verified head gradients. These artifacts can be loaded by `scorer.train.load_predictor`, then scored through `scorer.predictor.score_swapper_candidates` using the saved order settings.

Generated manifests, caches and run folders are ignored by Git; scripts, the plan, summary and documentation remain reviewable. No test predictions are generated during tuning or precaching.
