# Results and analysis

Start with the [final report and evidence guide](../Documentation/Final_Report/README.md). The main study uses **149 features per residue** and compares whole-chain mean, local mean, and local attention under ranking and regression. The 173-feature study is an exploratory extension.

## Main report evidence

| Evidence | Where to find it |
| --- | --- |
| Main 149-feature experiment: 24 fits, 26,408 training swaps, 952 validation swaps, 885 test swaps | [Study overview](local_heads/README.md), [protocol](local_heads/protocol.json), [results](local_heads/results_summary.json), [predictions](local_heads/heldout_predictions.csv) |
| Final-report inference replay, checkpoints, and input hashes | [Current reproducibility guide](final_report_reproducibility/README.md) |
| Validation-selected architectures | [Selection record](local_heads/validation_selection.json): local attention for ranking, whole-chain mean for regression |
| Complete paired accuracy and signed-Spearman comparisons with frozen ProteinMPNN | [Final report audit](final_report_audit/README.md) |
| Exploratory 173-feature extension: 12 fits on the same partitions | [Study overview](swap173/README.md), [paired contrasts](swap173/contrasts.csv), [predictions](swap173/heldout_predictions.csv) |
| Complementary AlphaFold2 geometry analysis on the same 885 swaps | [Completed run](af2_swap_run/README.md), [report geometry summary](af2_swap_run/results/report_geometry_summary.json), [per-pair structural metrics](af2_swap_run/results/analysis_corrected.json), [sensitivity analyses](af2_swap_run/results/sensitivity.json) |
| Matched shared versus variant-specific backbone scoring | [Study and verification](paired_backbone/README.md), [saved verification](paired_backbone/results/saved_verification.json) |
| Side-chain clashes on similar predicted backbones | [Study and limits](sidechain_fit/README.md), [saved verification](sidechain_fit/results/saved_verification.json) |
| Report-to-evidence mapping and document hashes | [Evidence guide](../Documentation/Final_Report/README.md), [report manifest](../Documentation/Final_Report/report_manifest.json) |

The validation-selected attention ranking head reached 72.43% accuracy, compared with 74.61% for frozen ProteinMPNN. Its paired difference was −2.18 percentage points, with a 95% interval of [−10.06, +5.45]. No learned configuration established an accuracy or signed-Spearman improvement over frozen on this cohort. Regression errors answer a different question because the ranking and frozen scores are not calibrated in kcal/mol.

Accuracy averages pairs within parents, parents within HSSP families, and families equally. Learned-model summaries average separately calculated metrics over three fitted seeds. The eight held-out components support paired bootstrap intervals conditional on those fits. Prior test-set inspection makes this a retrospective internal evaluation.

The AlphaFold2 analysis characterizes predicted local geometry for these same experimentally measured swaps. Small modeled changes coexist with stability differences, but do not establish unchanged experimental backbones. Parent-relative displacement is a geometric diagnostic. The separate paired-backbone study scores all 885 pairs with frozen ProteinMPNN and finds a variant-minus-shared difference of −0.59 percentage points [−5.45, +4.85]. Its three AlphaFold2 seed scores are averaged before computing preferences. The side-chain study reports 50.00% clash-based agreement [42.78, 57.73] on 556 pairs selected by a distinct direct-RMSD criterion. No AlphaFold-feature stability head was trained.

## Separate cohorts and supporting analyses

| Study | Scope |
| --- | --- |
| [All-measured local heads](full_local_heads/README.md) | Regression on 1,500 test swaps without the main study's uncertainty screen. Includes the original whole-chain fits from [family retraining](family_retraining/summary.json). |
| [ThermoMPNN comparison](thermompnn_corrected/README.md) and [overlap audit](thermompnn_overlap/README.md) | Descriptive pretrained-model comparisons. Test proteins overlap the authors' published supervision data. |
| [Family cross-validation and expanded mixed training](experiment_registry/kirti_latest_20261130/README.md) | Separate feature, cohort, and seed-aggregation conventions. Retain each study's own frozen comparator. |
| [Training diagnostics](training_diagnostics/README.md) and [duration check](training_duration/README.md) | Checks on the original whole-chain regression trajectories. Duration continuations are not additional independent fits. |
| [Central experiment registry](experiment_registry/README.md) | Detailed inventory, [full-precision results](experiment_registry/results.csv), source snapshots, and unresolved provenance. Its dated study priorities do not replace the final report's main/ablation distinction. |

Do not combine result rows across these studies as though they were one controlled comparison. Current scientific inputs and hash-pinned dependencies remain at their recorded paths. Independent historical outputs have moved to the [supplemental archive](../Supplemental/README.md), with an explicit path and checksum map.

## Verify published results

Run from the repository root:

```powershell
python -S -B Analysis/local_heads/verify_published.py
python -S -B Analysis/experiment_registry/build_registry.py --check
python -S -B Analysis/final_report_reproducibility/verify.py
python -S -B Analysis/af2_swap_run/scripts/summarize_report_geometry.py --check
python -S -B Analysis/paired_backbone/scripts/verify_saved.py --check
python -S -B Analysis/sidechain_fit/scripts/verify_published.py --check
```

These commands verify saved numerical evidence without training or model inference. The [final report audit](final_report_audit/README.md) gives the additional paired-comparison command. Full retraining has separate data and model requirements described in [Code/scorer](../Code/scorer/README.md#matched-local-heads-with-ranking-and-regression).

The [superseded 10k runs](../Supplemental/historical_results/legacy_10k/README.md) used earlier splits with known HSSP families shared between training and test. Their saved histories support the early-stopping audit.

## Historical compatibility and preparation studies

The November pilot used frozen model scores, not measured stability outcomes. It generated 48 sequences and compared 85 original/permuted pairs from 17 patches across seven source structures. Original-input preference is a compatibility control and does not establish improved folding stability or solubility.

- [Archived generation pilot](../Supplemental/historical_results/baseline_pilot/) and [initial patch illustration](../Supplemental/historical_results/handoff_20261104/)
- [Archived first controlled pair](../Supplemental/historical_results/paired_first/) and [85-pair expansion](paired_expanded/)
- [Score decomposition](decomposition/) and [later domain-bootstrap audit](experiment_registry/native_patch_audit/README.md)
- [Historical methods and results](../Supplemental/README.md#midreport-evidence-and-writing)
- [Frozen scoring commands](../Code/scoring/README.md) and [patch construction](../Code/patches/DATASET.md)
- [Archived eSOL candidate audit](../Supplemental/historical_results/esol_cohort/) and [structure filter](../Supplemental/historical_results/structure_filter/), retained as a separate solubility-data investigation

The decomposition separates model-score terms. Its contextual residual is not a measured physical interaction energy. The later audit documents the historical six-group/seven-source discrepancy and resamples intact source domains.
