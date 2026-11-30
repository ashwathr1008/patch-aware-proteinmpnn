# Central experiment registry and reporting audit

This is the current entry point for the stability/readout experiments. It records what was actually published, which numerical comparisons share a cohort, and which claims still require run artifacts. It does not replace the original experiment bundles or declare one branch's method universally correct.

Start with the [results table](RESULTS.md), its [full-precision CSV](results.csv), and the [machine-readable registry](registry.json). Results are grouped by cohort and seed-aggregation convention, not ranked across incompatible studies. Proposed runs and implemented code modes have statuses but no invented result rows. The six original whole-chain fits reused in the full-local report and continued in the duration check are not counted as newly trained models.

**Latest November 30 update:** Kirti subsequently published ten campaign records/summaries and complete S3 predictions at `3c9c862`. The [follow-up audit](kirti_update_20261130/README.md) verifies the three-input S3 result, recomputes its correctly defined accuracy/Spearman intervals, and checks its actual saved test folds. The table now has 58 entries including S3/S24. The original audit folders below remain dated snapshots; their earlier missing-artifact statements are superseded where the follow-up supplies evidence.

## What the audits establish

| Audit | Established from available evidence | Still unresolved |
| --- | --- | --- |
| [Metrics and uncertainty](metric_audit/README.md), [S3 follow-up](kirti_update_20261130/metrics/README.md) | The original 49 intervals are accuracy-based with weighting different from the displayed domain-then-family statistic. Complete S3 predictions now reproduce its points and support matching accuracy and Spearman intervals, including known-component sensitivity. | The other nine arms still need per-pair predictions for matching uncertainty and paired cross-arm comparisons. |
| [Fold independence](fold_audit/README.md), [saved-fold follow-up](kirti_update_20261130/folds/README.md) | S3's saved predictions verify its actual test assignments. All ten record assignments agree with the source rule; known component/sequence links have zero crossings. | Other arms lack prediction tables. Inherited-group metadata covers 144/208 domains; full endpoint overlap, prepared-input bytes and checkpoint execution remain unverified. |
| [Features and artifacts](feature_audit/README.md), [record follow-up](kirti_update_20261130/features/README.md) | Ten configurations and 600 fit records are now available. S3 uses three inputs, C152 uses 149+3, and S24 uses 21+3. Only S3 has shared predictions. | Actual tensor contents and extraction lineage remain unavailable; the committed margin/order conventions differ from some descriptions and the newer proposal. |
| [Original native-patch uncertainty](native_patch_audit/README.md) | Resampling seven intact source chains retains overlapping patches and gives a 95% interval of [95.38%, 100%] for the 84/85 pair-weighted original-input preference. All decomposition zero checks pass. | Seven convenience-sampled sources limit inference; this compatibility result does not measure experimental stability. The historical six-group metadata discrepancy remains documented. |

The two source cohorts have different lineage: Kirti's reported swap cohort derives from the older double-mutant Figure 4 source, while the corrected cohorts reconcile final-release measured labels. Their source values and eligibility rules must not be silently substituted when constructing a common comparison.

The shared source snapshots preserve exact Git objects at Kirti commits `93da2aa8f61e6e13d365896d643e68295024d356` and follow-up `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa`. The current full-mixed proposal is pinned at main commit `868bde6984a615f945ea54477c7347556f511591`. Corrected published results are pinned at `277227e353db9a7a2d570b10cf8ae2b6dd607e27`. Source hashes and original paths are recorded; source-defined defaults are distinguished from actual published configurations and retrospective provenance declarations.

## Why the interval issue matters

Ranking accuracy asks whether the model chose the experimentally more stable endpoint. Spearman asks whether the ordering of predicted differences tracks the ordering of measured differences across contrasts. A two-percentage-point accuracy difference is not a Spearman change of 0.02; an interval for one cannot be attached to the other.

Weighting is a second, separate issue. Suppose one domain has 100 correct comparisons and another has 10 incorrect comparisons, within one family. Pooling all pairs gives 100/110 = 90.9%; averaging the two domain accuracies gives 50%. The reported point statistic and the bootstrap must use the same weighting. Also, averaging predictions across seeds before scoring evaluates an ensemble, whereas averaging three separately computed metrics estimates mean fitted-seed performance.

For the published B173 whole-chain versus frozen comparison, the displayed accuracy difference is about +0.535 percentage points; the existing bootstrap estimates a differently weighted +0.573 percentage points with interval about [-0.374, +1.511]. The median Spearman difference is a separate number without a matching bootstrap interval in the inspected artifact. See the metric audit for exact values and all 49 contrasts. These discrepancies need corrected analysis, not model retraining.

## Reporting and reproduction

Use `comparison_group`, `phase`, `accuracy_definition`, `spearman_definition`, `seed_aggregation`, and `evidence_status` when importing the CSV into a report. Accuracy is stored as a fraction; Markdown displays percent. MAE/RMSE are kcal/mol and are absent for dimensionless ranking heads and frozen likelihoods. Validation-only duration results are in their own section. A null result means a benefit was not established under the tested conditions; it does not establish equivalence or impossibility.

ThermoMPNN numerical comparisons retain their [published-source overlap limitation](../thermompnn_overlap/README.md). Native-versus-permuted preference remains a compatibility control, not an independent experimental stability label. The [midreport feedback checklist](FEEDBACK.md) distinguishes completed training, interpretation changes, and the original patch benchmark's uncertainty analysis.

Verify the registry without Torch, model weights, private run directories, or a GPU:

```powershell
python -S -B Analysis/experiment_registry/build_registry.py --check
python -S -B -m unittest discover -s Analysis/experiment_registry -p test_registry.py
python -S -B Analysis/experiment_registry/metric_audit/audit.py
python -S -B Analysis/experiment_registry/feature_audit/verify_published.py
python -S -B Analysis/experiment_registry/native_patch_audit/analyze.py --check
```

The audit folders contain their own tests and reproduction commands. The fold reconstruction can be replayed with `python -S -B Analysis/experiment_registry/fold_audit/audit.py --output Runs/fold-audit-replay`; compare its two JSON outputs with the published fold-audit files. Source retrieval and machine-specific artifact searches are separate from portable numerical/source verification. Rebuilding the registry uses existing outputs; it performs no model inference or training.

Initial audit verification on November 30: all 39 audit/registry tests passed in an isolated copy of the staged Git files with site packages disabled. The registry, metric, feature and native-patch verifiers passed; the fold replay reproduced both published JSON files byte for byte. No private run folders, weights, network requests or GPU were used for these checks. The later [Kirti follow-up](kirti_update_20261130/README.md) records its separate 51-test and saved-prediction replay verification.

## Remaining artifact handoff

[ARTIFACT_REQUEST.md](ARTIFACT_REQUEST.md) now lists only the evidence still needed after Kirti's upload: the other nine prediction tables, prepared input/endpoint records, tensor-generation provenance and any required checkpoint evidence. The S3 prediction-based claim no longer needs a missing-results caveat. Missing public artifacts may still exist on her machine.

Repository organization should proceed through this index, explicit historical labels and stable source links. Moving or deleting original outputs is unnecessary for this audit and could break hashes or reproduction commands. Numerical results and frozen source protocols remain unchanged.
