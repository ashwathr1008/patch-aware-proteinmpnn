# Central stability results

Generated from pinned published artifacts by `build_registry.py`. Values retain their source definitions. **These sections are not one leaderboard.** Blank metrics are unavailable or inapplicable, not zero.

The CSV retains source keys, feature/order conventions, seed aggregation, SDs and evidence status. Confidence intervals are deliberately kept with their matched contrasts and metric definitions in the original bundles and [metric audit](metric_audit/README.md).

## corrected_full_1500

1,500 all-measured swaps; 21 parents; 8 components. Mean seed metrics. Thermo comparison has published-source overlap.

| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |
| --- | --- | ---: | ---: | ---: |
| ours_full/mixed/regression/whole_chain_mean | test | 0.6095 | 65.61% | 0.3691 |
| ours_full/swap/regression/whole_chain_mean | test | 0.5486 | 66.54% | 0.3427 |
| ours_full/swap/regression/local_attention | test | 0.5589 | 65.85% | 0.3531 |
| ours_full/swap/regression/local_mean | test | 0.5418 | 67.73% | 0.4267 |
| zero_ddg | test | 0.5958 | 50.00% | — |
| thermompnn_additive_m1 | test | 0.6320 | 72.28% | 0.5305 |
| thermompnn_d_epistatic_m1 | test | 0.4997 | 72.78% | 0.5900 |

## corrected_screened_885

885 resolved swaps; 20 parents; 8 components. Mean seed metrics. Not a controlled filtering comparison with the full cohort.

| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |
| --- | --- | ---: | ---: | ---: |
| frozen_ProteinMPNN | test | — | 74.61% | 0.5428 |
| ours_screened/mixed/ranking/whole_chain_mean | test | — | 76.68% | 0.5492 |
| ours_screened/mixed/regression/whole_chain_mean | test | 0.6678 | 74.39% | 0.5369 |
| ours_screened/swap/ranking/local_attention | test | — | 72.43% | 0.5248 |
| ours_screened/swap/ranking/local_mean | test | — | 75.64% | 0.5671 |
| ours_screened/swap/ranking/whole_chain_mean | test | — | 75.06% | 0.6041 |
| ours_screened/swap/regression/local_attention | test | 0.6942 | 70.95% | 0.5081 |
| ours_screened/swap/regression/local_mean | test | 0.6505 | 74.19% | 0.6262 |
| ours_screened/swap/regression/whole_chain_mean | test | 0.6684 | 75.13% | 0.5411 |
| zero_ddg | test | 0.8248 | 50.00% | — |
| thermompnn_additive_m1 | test | 0.6747 | 76.78% | 0.6839 |
| thermompnn_d_epistatic_m1 | test | 0.5696 | 77.95% | 0.7189 |

## legacy_1500

1,500 different legacy swaps; 23 parents; 19 inherited groups. Historical only; pair-weighted accuracy.

| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |
| --- | --- | ---: | ---: | ---: |
| ours_mixed_10k | test | 0.5745 | 63.80% | 0.4488 |
| ours_swap_10k | test | 0.5368 | 65.73% | 0.5070 |
| thermompnn_d_additive | test | 0.6612 | 65.73% | 0.5082 |
| thermompnn_d_epistatic | test | 0.5226 | 68.33% | 0.5441 |
| zero_ddg | test | 0.6145 | 50.00% | — |

## kirti_cv84_pooled_predictions

68,273 CV swaps; 208 domains; 84 HSSP families. Seed-ensemble scores, not mean seed metrics. S3 predictions recomputed; other nine arms have summaries/configs/fit records only. Tensor/checkpoint lineage remains incomplete.

| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |
| --- | --- | ---: | ---: | ---: |
| a149/local_attention | out_of_fold_test | — | 63.04% | 0.3344 |
| a149/local_mean | out_of_fold_test | — | 63.44% | 0.3380 |
| a149/whole_chain_mean | out_of_fold_test | — | 64.12% | 0.3477 |
| b173/local_attention | out_of_fold_test | — | 67.65% | 0.4736 |
| b173/local_mean | out_of_fold_test | — | 68.88% | 0.4756 |
| b173/whole_chain_mean | out_of_fold_test | — | 70.27% | 0.4915 |
| c152/local_attention | out_of_fold_test | — | 68.32% | 0.4731 |
| c152/local_mean | out_of_fold_test | — | 69.27% | 0.4792 |
| c152/whole_chain_mean | out_of_fold_test | — | 69.94% | 0.5012 |
| d25/local_mean | out_of_fold_test | — | 67.84% | 0.4872 |
| d25/whole_chain_mean | out_of_fold_test | — | 70.30% | 0.5027 |
| d25-stepcoupled/local_mean | out_of_fold_test | — | 68.73% | 0.4654 |
| d25-stepcoupled/whole_chain_mean | out_of_fold_test | — | 70.25% | 0.4989 |
| d50/local_mean | out_of_fold_test | — | 68.68% | 0.4734 |
| d50/whole_chain_mean | out_of_fold_test | — | 70.16% | 0.4820 |
| d50-stepcoupled/local_mean | out_of_fold_test | — | 68.69% | 0.4781 |
| d50-stepcoupled/whole_chain_mean | out_of_fold_test | — | 70.19% | 0.4795 |
| e128/local_mean | out_of_fold_test | — | 67.41% | 0.4803 |
| e128/whole_chain_mean | out_of_fold_test | — | 69.70% | 0.4831 |
| frozen_ProteinMPNN | out_of_fold_test | — | 69.73% | 0.5010 |
| s24/local_attention | out_of_fold_test | — | 68.77% | 0.4660 |
| s24/local_mean | out_of_fold_test | — | 69.31% | 0.4954 |
| s24/whole_chain_mean | out_of_fold_test | — | 69.84% | 0.5017 |
| s3/local_attention | out_of_fold_test | — | 69.75% | 0.4837 |
| s3/local_mean | out_of_fold_test | — | 69.94% | 0.4847 |
| s3/whole_chain_mean | out_of_fold_test | — | 70.11% | 0.5015 |

## duration_validation_1500

Validation-only continuation on 1,500 swaps. Not new test performance or six new independent fits.

| Model | Phase | MAE (kcal/mol) | Accuracy | Median Spearman |
| --- | --- | ---: | ---: | ---: |
| mixed/seed-137 | validation_only | 0.5585 | — | — |
| mixed/seed-271 | validation_only | 0.5643 | — | — |
| mixed/seed-409 | validation_only | 0.5633 | — | — |
| swap/seed-137 | validation_only | 0.5324 | — | — |
| swap/seed-271 | validation_only | 0.5329 | — | — |
| swap/seed-409 | validation_only | 0.5281 | — | — |

## native_compatibility_85

85 native-versus-permuted pairs on seven source domains, with overlapping patches. Compatibility control only; no experimental stability labels.

| Checkpoint | Pair-weighted native preference (95% CI) | Equal-domain native preference (95% CI) |
| --- | ---: | ---: |
| soluble | 98.82% [95.38%, 100.00%] | 97.14% [91.43%, 100.00%] |
| vanilla | 98.82% [95.38%, 100.00%] | 97.14% [91.43%, 100.00%] |

For duration rows, MAE is the **selected validation MAE**, not test MAE. Every selected epoch remains 1; epoch 30 MAEs are separately available in results.csv.

The [Kirti follow-up audit](kirti_update_20261130/README.md) adds S3/S24 results and correctly defined S3 uncertainty. The 24-fit full-mixed173-channel study has preparation code but no completed results in the inspected push. Earlier audit snapshots are retained as dated evidence.
