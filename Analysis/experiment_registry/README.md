# Central experiment registry and reporting audit

This is the current entry point for the stability/readout experiments. It records what was actually published, which numerical comparisons share a cohort, and which claims still require run artifacts. It does not replace the original experiment bundles or declare one branch's method universally correct.

Start with the [results table](RESULTS.md), its [full-precision CSV](results.csv), and the [machine-readable registry](registry.json). Results are grouped by cohort and seed-aggregation convention, not ranked across incompatible studies. Proposed runs and implemented code modes have statuses but no invented result rows. The six original whole-chain fits reused in the full-local report and continued in the duration check are not counted as newly trained models.

## What the audits establish

| Audit | Established from available evidence | Still unresolved |
| --- | --- | --- |
| [Metrics and uncertainty](metric_audit/README.md) | All 49 published Kirti bootstrap intervals are sign-accuracy intervals with pair weighting within each family. They are not Spearman intervals, and their point statistic differs from the displayed parent-then-family accuracy. Existing values are preserved with explicit labels. | Matching Spearman and parent-then-family accuracy intervals require complete per-pair predictions. |
| [Fold independence](fold_audit/README.md) | Replaying the published rule assigns 84 families across eight fold buckets, with no crossings of known corrected components or recorded inherited/exact-sequence links. The linked 2LC2 and 5UP5 families stay together. | This is a conditional reconstruction, not verification of saved run assignments. Inherited-group metadata covers 144 of 208 domains; 64 remain uncovered. Full actual endpoint overlap remains unaudited. |
| [Features and artifacts](feature_audit/README.md) | C152 retains 149 original features and adds three summaries. S3 is a separately implemented three-input mode. The committed extractor's margin and order fusion differ from descriptions in the newer proposal. | No corresponding S3/S24 results, complete campaign predictions/configs, or matching tensor-generation records were found in inspected sources. Implementation alone does not prove execution. |
| [Original native-patch uncertainty](native_patch_audit/README.md) | Resampling seven intact source chains retains overlapping patches and gives a 95% interval of [95.38%, 100%] for the 84/85 pair-weighted original-input preference. All decomposition zero checks pass. | Seven convenience-sampled sources limit inference; this compatibility result does not measure experimental stability. The historical six-group metadata discrepancy remains documented. |

The two source cohorts have different lineage: Kirti's reported swap cohort derives from the older double-mutant Figure 4 source, while the corrected cohorts reconcile final-release measured labels. Their source values and eligibility rules must not be silently substituted when constructing a common comparison.

The shared source snapshots preserve exact Git objects at Kirti commit `93da2aa8f61e6e13d365896d643e68295024d356`. The current full-mixed proposal is pinned at main commit `868bde6984a615f945ea54477c7347556f511591`. Corrected published results are pinned at `277227e353db9a7a2d570b10cf8ae2b6dd607e27`. Source hashes and original paths are recorded; source-defined defaults are distinguished from actual saved run configurations.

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

Verification on November 30: all 39 new audit/registry tests passed in an isolated copy of the staged Git files with site packages disabled. The registry, metric, feature and native-patch verifiers passed; the fold replay reproduced both published JSON files byte for byte. No private run folders, weights, network requests or GPU were used for these checks.

## Remaining artifact handoff

The user is asking Kirti for the missing files. [ARTIFACT_REQUEST.md](ARTIFACT_REQUEST.md) lists the minimum bundle needed to verify actual folds, reproduce the appropriate confidence intervals, and resolve the summary-only feature claim. The absence of those artifacts in the inspected repository/workspace is not proof they do not exist on her machine.

Repository organization should proceed through this index, explicit historical labels and stable source links. Moving or deleting original outputs is unnecessary for this audit and could break hashes or reproduction commands. Numerical results and frozen source protocols remain unchanged.
