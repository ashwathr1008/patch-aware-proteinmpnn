# Corrected swap-only 173-feature rerun

All twelve fits completed and their checkpoint, validation, prediction and metric checks passed.

The run uses **26,408 training swaps, 952 validation swaps and 885 test swaps**. These are the existing corrected, reconciled, uncertainty-screened partitions. Kirti's **68,273** contrasts belong to a broader, separately prepared family-CV cohort; that total is not the training count on this fixed split. The separate 68,171 two-site mixed-pool changes are not all composition-preserving swaps.

The fit matrix is whole-chain mean and patch-local mean, each under ranking and regression, with seeds 137/271/409. The primary comparison is the prespecified patch-local ranking head versus the existing frozen ProteinMPNN reference. Local versus whole-chain estimates the contribution of locality. Validation chooses checkpoints; its descriptive architecture choice does not replace the fixed primary head.

The 173 residue inputs are 128 decoder states, 21 identity indicators, 21 ProteinMPNN log probabilities (including X), and three summaries: placed-residue log probability, entropy and placed-minus-best margin. The implemented margin is not the best-minus-second-best gap. Features are unstandardized, matching the historical pipeline. The extra channels are reconstructed per decoding order from the frozen output projection. Training samples one order per pair; evaluation averages eight head predictions. A fused feature-average tensor is not used.

## Test results

Mean ± sample SD across all three seeds; energy errors are in kcal/mol. Accuracy averages within parent, then family, and then across families.

| Inputs | Objective | Head | Accuracy (%) | MAE | RMSE | Median parent Spearman |
|---|---|---|---:|---:|---:|---:|
| 173 | regression | whole_chain_mean | 75.2045 ± 1.7048 | 0.6714 ± 0.0159 | 0.8559 ± 0.0218 | 0.5988 ± 0.0570 |
| 173 | regression | local_mean | 73.2948 ± 0.7969 | 0.6612 ± 0.0080 | 0.8562 ± 0.0109 | 0.6009 ± 0.0497 |
| 173 | ranking | whole_chain_mean | 73.9964 ± 1.6634 | — | — | 0.6060 ± 0.0020 |
| 173 | ranking | local_mean | 73.7275 ± 1.5051 | — | — | 0.6381 ± 0.0216 |
| 149 | regression | whole_chain_mean | 75.1334 ± 1.9339 | 0.6684 ± 0.0040 | 0.8428 ± 0.0072 | 0.5411 ± 0.0453 |
| 149 | regression | local_mean | 74.1889 ± 0.6824 | 0.6505 ± 0.0115 | 0.8396 ± 0.0147 | 0.6262 ± 0.0253 |
| 149 | ranking | whole_chain_mean | 75.0570 ± 4.2140 | — | — | 0.6041 ± 0.0289 |
| 149 | ranking | local_mean | 75.6362 ± 0.4843 | — | — | 0.5671 ± 0.0190 |

Frozen ranking accuracy: **74.6110%**. Zero-predictor MAE: **0.8248**, RMSE: **0.9570**. Frozen scores and all pairwise ranking decisions agree with the historical reference within the recorded tolerance.

## Paired comparisons

All differences are left minus right. Positive accuracy differences favor the left; negative MAE differences favor the left. Intervals resample intact corrected components and retain all nested families and seeds.

| Comparison | Difference | Pointwise 95% interval |
|---|---:|---:|
| primary_173_patch_ranking_minus_frozen | -0.8835 pp | [-5.4070, +4.2188] |
| 173_regression_local_minus_whole_accuracy | -1.9097 pp | [-8.2832, +4.1252] |
| 173_regression_whole_chain_mean_minus_frozen_accuracy | +0.5935 pp | [-4.2578, +4.7381] |
| regression_whole_chain_mean_173_minus_149_accuracy | +0.0710 pp | [-4.0085, +4.1004] |
| 173_whole_chain_mean_regression_minus_zero_mae | -0.1534 kcal/mol | [-0.2020, -0.0985] |
| whole_chain_mean_173_minus_149_mae | +0.0029 kcal/mol | [-0.0176, +0.0226] |
| 173_regression_local_mean_minus_frozen_accuracy | -1.3161 pp | [-6.4360, +4.2109] |
| regression_local_mean_173_minus_149_accuracy | -0.8941 pp | [-5.3337, +3.2612] |
| 173_local_mean_regression_minus_zero_mae | -0.1636 kcal/mol | [-0.2396, -0.0541] |
| local_mean_173_minus_149_mae | +0.0107 kcal/mol | [-0.0325, +0.0684] |
| 173_regression_local_minus_whole_mae | -0.0102 kcal/mol | [-0.0531, +0.0505] |
| 173_ranking_local_minus_whole_accuracy | -0.2689 pp | [-4.3756, +4.9677] |
| 173_ranking_whole_chain_mean_minus_frozen_accuracy | -0.6146 pp | [-4.2673, +3.0080] |
| ranking_whole_chain_mean_173_minus_149_accuracy | -1.0606 pp | [-4.9958, +3.3742] |
| ranking_local_mean_173_minus_149_accuracy | -1.9087 pp | [-3.7500, -0.1003] |

The primary interval includes zero; superiority over frozen ProteinMPNN is unresolved.

## Evidence and limits

The 173-versus-149 comparisons are paired observational comparisons using identical held-out pair IDs, targets and seeds; the 149 checkpoints and predictions are historical, verified outputs. Both representations use the corrected per-order pipeline, the same eight decoding orders and no channel standardization. The added dimensions also increase first-layer capacity. The held-out test was inspected in prior work, so this is a retrospective internal comparison, not new external validation.

There are only eight held-out corrected components. Intervals are conditional on these fitted seeds and are pointwise, with no multiplicity correction for the secondary comparisons. MAE applies to regression outputs and the zero baseline; uncalibrated ranking and likelihood scores have no kcal/mol MAE.

Recorded training plus validation durations total **18.03 minutes** over **213 epochs**. This excludes feature preparation, process startup, test evaluation, analysis and uploads; it is not end-to-end wall time.

[Full results](results_summary.json), [metrics](metrics_summary.csv), [paired contrasts](contrasts.csv), [per-family results](per_family.csv), [per-parent results](per_parent.csv), [checkpoint registry](checkpoint_registry.json), [training histories](training_history.csv), and [all held-out predictions](heldout_predictions.csv) retain the supporting evidence.

Recompute after restoring the run artifacts and the existing local-head publication:

```powershell
python -S -B Analysis/swap173/analyze.py --run Results/swap173-20261201
```
