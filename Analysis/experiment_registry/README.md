# Dated experiment registry and reporting audit

**Scope:** this registry records the November 30–December 1 reporting audit. For the completed paper, start with the [final-report guide](../../Documentation/Final_Report/README.md) and [current reproducibility bundle](../final_report_reproducibility/README.md). The final report prioritizes the 149-feature study and treats 173 features as exploratory.

This is the detailed historical inventory of the stability/readout experiments. It records what was actually published, which numerical comparisons share a cohort, and which claims still require run artifacts. It does not replace the original experiment bundles or declare one branch's method universally correct.

Start with the [results table](RESULTS.md), its [full-precision CSV](results.csv), and the [machine-readable registry](registry.json). Results are grouped by cohort and seed-aggregation convention, not ranked across incompatible studies. Proposed runs and implemented code modes have statuses but no invented result rows. The six original whole-chain fits reused in the full-local report and continued in the duration check are not counted as newly trained models.

**Latest December 1 update:** the [completed corrected 173-feature comparison](../swap173/README.md), pinned at `1d996b5c357eabf17cbed37d222ffdf3122f2ac9`, adds 12 fits: whole-chain/local mean, ranking/regression, three seeds. All use 26,408 training swaps, 952 validation swaps and 885 test swaps. The table now has **72 entries**, adding four mean-seed summaries while retaining the previous 68 entries unchanged. Historical 149-feature heads and frozen/zero references are reused without duplicate rows. Checkpoints, MAE/RMSE, ranking metrics and paired uncertainty are published. This corrected comparison does not establish a benefit from the added features or patch locality; the primary local ranking comparison also does not beat frozen convincingly.

The [standardization coverage and remaining handoff](STANDARDIZATION.md) distinguish completed matched tests from separate historical protocols and portable reproduction gaps. No additional training is necessary for the agreed core comparison. This registry is a common reporting schema, not a claim that every historical experiment used one pipeline.

**Previous November 30 update:** commit `a846b4c` supplied all ten CV prediction tables and the completed 24-fit mixed-pool experiment. Its [dated conclusions](kirti_latest_20261130/README.md) establish a feature benefit within Kirti's CV pipeline, without a consistent patch-local or learned-ranking advantage over its frozen reference. That feature benefit must not be generalized to the December 1 corrected-pipeline result. The [earlier S3 follow-up](kirti_update_20261130/README.md) and original audits remain dated snapshots; their missing-artifact/run statements are superseded where later pushes supply evidence.

## What the audits establish

| Audit | Established from available evidence | Still unresolved |
| --- | --- | --- |
| [Corrected 149/173 comparison](../swap173/README.md) | All 12 new fits, 24 selected/resume checkpoint files, held-out predictions, exact historical cohort/order/code identities, common-epoch sampling and frozen parity are verified. Regression includes MAE/RMSE; contrasts resample the eight corrected test components. | Retrospective internal test, eight components, and changed first-layer capacity/initialization limit interpretation. This does not establish the same feature effect in different pipelines. |
| [Metrics and uncertainty](metric_audit/README.md), [all-ten-arm audit](kirti_latest_20261130/cv/README.md), [mixed audit](kirti_latest_20261130/mixed/README.md) | All ten CV prediction tables and all 24 mixed-run test predictions now reproduce. Correctly weighted paired uncertainty is available; the older differently weighted accuracy intervals retain their original labels. | Pointwise exploratory intervals are not global multiplicity-adjusted claims. Missing tensors/weights limit full run lineage. |
| [Fold independence](fold_audit/README.md), [saved-fold follow-up](kirti_update_20261130/folds/README.md), [actual mixed cohort](kirti_latest_20261130/cohort/README.md) | All ten CV tables share the audited test assignments. The actual 113,737-row mixed cohort matches corrected partitions with zero crossings of known groups/components or exact endpoint sequences. | CV inherited metadata covers 144/208 domains; complete CV endpoint/input records remain missing. The separate small mixed-training manifest and checkpoint execution remain unverified. |
| [Features and artifacts](feature_audit/README.md), [record follow-up](kirti_update_20261130/features/README.md) | Ten CV configurations and 600 fit records plus all predictions are available. S3 uses three inputs, C152 uses 149+3, and S24 uses 21+3. | Actual tensor contents and extraction lineage remain unavailable; margin/order conventions and campaign differences must remain explicit. |
| [Original native-patch uncertainty](native_patch_audit/README.md) | Resampling seven intact source chains retains overlapping patches and gives a 95% interval of [95.38%, 100%] for the 84/85 pair-weighted original-input preference. All decomposition zero checks pass. | Seven convenience-sampled sources limit inference; this compatibility result does not measure experimental stability. The historical six-group metadata discrepancy remains documented. |

The two source cohorts have different lineage: Kirti's reported swap cohort derives from the older double-mutant Figure 4 source, while the corrected cohorts reconcile final-release measured labels. Their source values and eligibility rules must not be silently substituted when constructing a common comparison.

The shared source snapshots preserve exact Git objects at Kirti commits `93da2aa8f61e6e13d365896d643e68295024d356`, `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa`, and latest `a846b4c5b0c6c111878afd35f88524e9a0a34a4a`. The original full-mixed specification is pinned at main commit `868bde6984a615f945ea54477c7347556f511591`. Corrected published results are pinned at `277227e353db9a7a2d570b10cf8ae2b6dd607e27`. Source hashes and original paths are recorded; source-defined defaults are distinguished from actual published configurations and retrospective provenance declarations.

## Why the interval issue matters

Ranking accuracy asks whether the model chose the experimentally more stable endpoint. Spearman asks whether the ordering of predicted differences tracks the ordering of measured differences across contrasts. A two-percentage-point accuracy difference is not a Spearman change of 0.02; an interval for one cannot be attached to the other.

Weighting is a second, separate issue. Suppose one domain has 100 correct comparisons and another has 10 incorrect comparisons, within one family. Pooling all pairs gives 100/110 = 90.9%; averaging the two domain accuracies gives 50%. The reported point statistic and the bootstrap must use the same weighting. Also, averaging predictions across seeds before scoring evaluates an ensemble, whereas averaging three separately computed metrics estimates mean fitted-seed performance.

In the original B173 whole-chain versus frozen artifact, the displayed accuracy difference is about +0.535 percentage points; its bootstrap estimated a differently weighted +0.573 percentage points with interval about [-0.374, +1.511]. That artifact did not supply a matching median-Spearman interval. The [latest CV audit](kirti_latest_20261130/cv/README.md) now supplies correctly defined paired accuracy and Spearman intervals from all raw tables. The original metric audit preserves the historical49 intervals with their actual labels. This correction required saved-prediction analysis, not model retraining.

## Reporting and reproduction

Use `comparison_group`, `phase`, `accuracy_definition`, `spearman_definition`, `seed_aggregation`, and `evidence_status` when importing the CSV into a report. Accuracy is stored as a fraction; Markdown displays percent. MAE/RMSE are kcal/mol and are absent for dimensionless ranking heads and frozen likelihoods. Validation-only duration results are in their own section. A null result means a benefit was not established under the tested conditions; it does not establish equivalence or impossibility.

ThermoMPNN numerical comparisons retain their [published-source overlap limitation](../thermompnn_overlap/README.md). Native-versus-permuted preference remains a compatibility control, not an independent experimental stability label. The [midreport feedback checklist](FEEDBACK.md) distinguishes completed training, interpretation changes, and the original patch benchmark's uncertainty analysis.

Verify the registry without Torch, external model downloads, private run directories, or a GPU. The registry hashes the 24 new checkpoint files already tracked in this branch; it does not load them as models:

```powershell
python -S -B Analysis/experiment_registry/build_registry.py --check
python -S -B -m unittest discover -s Analysis/experiment_registry -p test_registry.py
python -S -B Analysis/experiment_registry/metric_audit/audit.py
python -S -B Analysis/experiment_registry/feature_audit/verify_published.py
python -S -B Analysis/experiment_registry/native_patch_audit/analyze.py --check
```

The audit folders contain their own tests and reproduction commands. The fold reconstruction can be replayed with `python -S -B Analysis/experiment_registry/fold_audit/audit.py --output Runs/fold-audit-replay`; compare its two JSON outputs with the published fold-audit files. Source retrieval and machine-specific artifact searches are separate from portable numerical/source verification. Rebuilding the registry uses existing outputs; it performs no model inference or training.

Initial audit verification on November 30: all 39 audit/registry tests passed in an isolated copy of the staged Git files with site packages disabled. The registry, metric, feature and native-patch verifiers passed; the fold replay reproduced both published JSON files byte for byte. No private run folders, weights, network requests or GPU were used for these checks. The later [Kirti follow-up](kirti_update_20261130/README.md) records its separate 51-test and saved-prediction replay verification.

December 1 registry verification: all 13 registry tests and `build_registry.py --check` passed both locally and in an isolated copy of 233 staged Git files with site packages disabled. The checks preserve the original 68 CSV rows exactly, validate the four new settings and reject changed evidence/cohort labels. No private inputs, external weights, network or GPU were used; tracked new checkpoint bytes were hashed. The repository infrastructure check passed nine tests, with the Windows symlink-privilege test skipped.

## Remaining artifact handoff

[ARTIFACT_REQUEST.md](ARTIFACT_REQUEST.md) now lists only the evidence still needed after the latest upload: historical CV prepared inputs/endpoints, the separate small mixed-training manifest, tensor-generation provenance and any required checkpoint evidence. All ten prediction tables and the large-run test results have arrived; do not request them again. Missing provenance may still exist on her machine.

The December 1 artifact inventory in [STANDARDIZATION.md](STANDARDIZATION.md) records the handoff status at that time. For subsequently published 149-feature checkpoints, test inputs, and inference-replay evidence, use the [current reproducibility bundle](../final_report_reproducibility/README.md). Numerical reproduction, inference replay, and full retraining have different input requirements.

This registry's scientific source snapshots and hash-pinned dependencies remain at their recorded paths. Other historical material is indexed in the [supplemental archive](../../Supplemental/README.md). Numerical results and frozen source protocols remain unchanged.
