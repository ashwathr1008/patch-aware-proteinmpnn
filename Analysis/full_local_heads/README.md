# Full-cohort regression extension

**Status: preparation in progress; new local fits are not yet complete.** This
separate report adds local heads to the original corrected all-measured Vani
comparison. It does not replace the [original six fits](../family_retraining/summary.json)
or the [resolved-only experiment](../local_heads/README.md).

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

The six original whole-chain checkpoint bytes, selected epochs, and prediction
values must remain identical. Reuse requires source dataset/configuration/hash
checks and training/validation inference parity before selection. All six new
local fits must finish before the validation-based architecture selection is frozen
and new test inference begins. Existing whole-chain test predictions are then
imported unchanged. Because these test outcomes were already inspected, the
extension is a retrospective internal comparison.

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

The reported paired contrasts are local mean minus whole-chain, local attention
minus local mean, and swap-trained minus mixed-trained whole-chain. Negative
MAE differences favor the left-hand model; positive accuracy differences favor
it. Each interval uses 10,000 bootstrap draws with seed 137, resampling intact
corrected components while retaining every seed and nested HSSP family. These
are pointwise 95% intervals with no multiple-comparison adjustment, conditional
on these fits and the eight held-out components. Attention also adds parameters,
so a gain alone would not demonstrate a physical interaction mechanism.

When complete, `metrics_summary.csv`, `contrasts.csv`, and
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
