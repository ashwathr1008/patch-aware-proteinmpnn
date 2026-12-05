# Full-cohort regression extension

**Status: all twelve fits are complete and the published results are independently
verified.** Six unchanged original whole-chain fits are joined by six newly
trained local fits. Validation selection and separate test evaluation passed;
the bundle contains all 18,000 test predictions. This report preserves the
[original six-fit bundle](../family_retraining/summary.json) and remains separate
from the [resolved-only experiment](../local_heads/README.md).

The comparison has four configurations, each with seeds 137, 271, and 409:

| Configuration | Fits | Training cohort |
| --- | --- | --- |
| Whole-chain mean on swaps | Reuse the three original checkpoints and predictions | Original 40,492 swaps |
| Whole-chain mean on mixed data | Reuse the three original checkpoints and predictions | Original 40,492 mixed comparisons |
| Local mean on swaps | Three new regression fits | Original 40,492 swaps |
| Local attention on swaps | Three new regression fits | Original 40,492 swaps |

All configurations share the exact original 1,500 validation and 1,500 test
swaps. There is no uncertainty filtering in this extension. The test set has
21 parents in eight corrected components. The local region and architecture
match the separate resolved experiment, but these six local heads are trained
on the full swap cohort with the original regression protocol.

Here, “full” or “all-measured” refers to the original corrected 40,492-pair
training cohort before uncertainty screening. It does not mean using every
row in the raw MegaScale release; the mixed arm remains matched in training
count to the swap arm.

The six original whole-chain checkpoint bytes, selected epochs, and prediction
values must remain identical. Reuse requires source dataset/configuration/hash
checks and training/validation inference parity before selection. All six new
local fits must finish before the validation-based architecture selection is frozen
and new test inference begins. Existing whole-chain test predictions are then
imported unchanged. Because these test outcomes were already inspected, the
extension is a retrospective internal comparison.

## Observed results

Validation selected **whole-chain mean**, whose mean validation MAE was
0.53114 kcal/mol, versus 0.55634 for local mean and 0.55294 for local attention.
The test table reports mean ± sample SD across all three seeds. The six reused
whole-chain checkpoints and all their original prediction values match exactly.

| Configuration | Test MAE (kcal/mol) | Test RMSE (kcal/mol) | Ranking accuracy (%) | Median parent Spearman |
| --- | ---: | ---: | ---: | ---: |
| Swaps / whole-chain mean, reused | 0.54856 ± 0.00308 | 0.71861 ± 0.00363 | 66.54 ± 0.78 | 0.343 ± 0.050 |
| Swaps / local mean, new | 0.54176 ± 0.00822 | 0.71867 ± 0.01243 | 67.73 ± 1.28 | 0.427 ± 0.054 |
| Swaps / local attention, new | 0.55888 ± 0.02317 | 0.73315 ± 0.02681 | 65.85 ± 0.85 | 0.353 ± 0.057 |
| Mixed / whole-chain mean, reused | 0.60948 ± 0.01303 | 0.80838 ± 0.01340 | 65.61 ± 0.65 | 0.369 ± 0.007 |
| Zero ΔΔG, no fit | 0.59580 | 0.78665 | 50.00 | Undefined: constant prediction |

Local mean had the lowest descriptive test MAE, but its paired difference from
whole-chain was **−0.00681 kcal/mol, pointwise 95% interval [−0.04495, +0.02162]**.
The interval does not establish an improvement, and the validation-selected
architecture remains whole-chain mean. Local attention minus local mean was
+0.01712 kcal/mol [−0.01120, +0.05290]. The corresponding ranking-accuracy
intervals also included zero.

Swap-trained whole-chain had lower MAE than mixed-trained whole-chain by
0.06091 kcal/mol; the signed swap-minus-mixed difference was
**−0.06091 [−0.09709, −0.02482]**. Their ranking-accuracy difference was
+0.93 percentage points [−1.56, +3.44]. The mixed model's MAE also descriptively
exceeded the zero predictor on this common swap test set, despite its higher
ranking accuracy. Exact values and all paired comparisons are in
[metrics_summary.csv](metrics_summary.csv) and [contrasts.csv](contrasts.csv).

The Spearman statistic uses 13 eligible parents per seed, with the remaining
eight excluded by the stated rule. It is the median across eligible parents
within a seed, followed by the mean and SD across seeds.

The six new fits ran 76 epochs in total, or 48,108 optimizer updates. Their
recorded training-plus-validation epoch durations sum to 1,977.16 seconds
(32.95 minutes). This excludes reuse/parity checks, test inference, process
setup, and all historical whole-chain timings; it is not end-to-end wall time.
The [compute profile](compute_profile.json) separates new and reused fits and
replays every saved patience counter.

| New head | Seed | Saved checkpoint epoch | Last meaningful patience reset | Epochs run |
| --- | ---: | ---: | ---: | ---: |
| Local mean | 137 | 1 | 1 | 9 |
| Local mean | 271 | 1 | 1 | 9 |
| Local mean | 409 | 2 | 2 | 10 |
| Local attention | 137 | 8 | 3 | 11 |
| Local attention | 271 | 19 | 19 | 27 |
| Local attention | 409 | 2 | 2 | 10 |

Architecture selection compares mean validation MAE across the three seeds for
each swap-trained readout. It does not select a seed; mixed-data whole-chain
training remains a prespecified comparison.

The primary metric is pair-weighted MAE in kcal/mol; RMSE is also reported.
Means and sample standard deviations use all three prespecified seeds, without
choosing a test seed. Ranking accuracy and within-parent Spearman are diagnostic
metrics for the same regression predictions. Accuracy weights pairs within
parents, parents within HSSP families, and families equally. Prediction ties
within `1e-8` receive half credit; exactly zero measured contrasts are excluded
from accuracy and explicitly counted. Spearman requires at least 20 contrasts
and nonconstant vectors, with exclusions retained.

Every strictly lower validation MAE becomes the saved checkpoint. Patience
resets only when MAE improves by more than 0.001 kcal/mol over the separate
patience reference. A smaller improvement can therefore update the saved
checkpoint without resetting patience. The run stops after eight epochs
without a meaningful reset, so its stopping epoch is not necessarily the saved
checkpoint epoch plus eight. Reported selected and stopping epochs come from
the completion records and histories.

The reported paired contrasts are local mean minus whole-chain, local attention
minus local mean, and swap-trained minus mixed-trained whole-chain. Negative
MAE differences favor the left-hand model; positive accuracy differences favor
it. Each interval uses 10,000 bootstrap draws with seed 137, resampling intact
corrected components while retaining every seed and nested HSSP family. These
are pointwise 95% intervals with no multiple-comparison adjustment, conditional
on these fits and the eight held-out components. Attention also adds parameters,
so a gain alone would not demonstrate a physical interaction mechanism.

`metrics_summary.csv`, `contrasts.csv`, and
`results_summary.json` provide the comparisons. `test_pairs.csv` and
`test_predictions.csv` expose the common truth and all 18,000 predictions,
including measured/predicted preferred endpoints and ranking credit.
`training_history.csv`, `checkpoint_registry.json`, and
`validation_selection.json` preserve the fitted and reused selection evidence.
The manifest hashes the source evidence and exported inputs, including the
original published bundle.

Verification uses the published tables, the preserved original bundle, and
Python's standard library. It does not require Torch, checkpoints, full
datasets, or GPU access:

```console
python -B Analysis/full_local_heads/verify_full_published.py
python -B -m unittest discover -s Analysis/full_local_heads -p "test_*.py" -v
```

The verifier recomputes every metric, paired interval, checkpoint/architecture
selection, and derived CSV. It also checks that the original test IDs, targets,
sequences, checkpoint hashes, and all reused prediction values match exactly.
The resolved-only comparison changes the eligible cohort; its MAEs should not
be used as a controlled before/after comparison with this full-cohort report.
