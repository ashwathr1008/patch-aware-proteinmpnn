# S3 metrics recomputed from published predictions

Kirti's new commit `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa` supplies the
complete S3 prediction table. This analysis independently reproduces its
reported accuracy and Spearman point estimates and computes intervals that
match those endpoints. **None of the tested S3-versus-frozen or local-versus-
whole-chain differences establishes an improvement under these intervals.**
This is an uncertainty statement, not proof of equivalence or zero effect.

All **614,457 rows** are accounted for: 68,273 contrasts × three heads × three
seeds. They cover 208 domains, 84 source families and eight outer folds. Labels,
frozen scores, domain/family/fold IDs and restoration flags agree for every
contrast across all heads and seeds; no duplicates, missing predictions,
nonfinite values or zero labels were accepted. There are 14,481 WT-restoring
contrasts and 53,792 other contrasts. Fold assignment is checked against the
published run record; the broader known-link audit is in [folds](../folds/).

Primary point estimates use Kirti's convention: average each contrast's three
scores first, then evaluate that ensemble. Accuracy averages pairs within each
domain, then domains within family, then families equally. Spearman is the
median within-domain rank correlation among 199 eligible domains; nine domains
have fewer than 20 contrasts. Predictions and labels follow the committed
`q = score(A) - score(B)` convention, with positive q preferring A and the same
sign of experimental d. The prediction table alone cannot repeat raw assay
reconciliation because it does not contain the endpoint measurements.

| Ensemble / reference | Domain-then-family accuracy | Median domain Spearman |
| --- | ---: | ---: |
| S3 whole-chain mean | 70.1074% | 0.501495 |
| S3 local mean | 69.9444% | 0.484695 |
| S3 local attention | 69.7526% | 0.483701 |
| Frozen ProteinMPNN | 69.7338% | 0.501006 |

Correctly matched paired intervals, using 10,000 draws of the 84 source
families with seed 137, are:

| Contrast (left minus right) | Accuracy difference [95% interval], percentage points | Difference of Spearman medians [95% interval] |
| --- | ---: | ---: |
| Whole-chain − frozen | +0.374 [−0.137, +0.879] | +0.00049 [−0.02057, +0.02181] |
| Local mean − frozen | +0.211 [−0.532, +0.945] | −0.01631 [−0.04111, +0.01825] |
| Local attention − frozen | +0.019 [−0.927, +0.953] | −0.01731 [−0.04462, +0.02166] |
| Local mean − whole-chain | −0.163 [−0.799, +0.439] | −0.01680 [−0.04376, +0.02141] |
| Local attention − whole-chain | −0.355 [−1.123, +0.401] | −0.01779 [−0.04743, +0.02154] |

The 84 source families are not all independent under the known corrected
links: `2LC2` and `5UP5` belong together. A sensitivity analysis therefore
resamples **83 known blocks**, retaining all nested source families and domains
and preserving the same source-family-weighted point estimand. Whole-chain
minus frozen accuracy remains +0.374 percentage points, with interval
**[−0.151, +0.911]**; its difference of Spearman medians has interval
**[−0.01988, +0.02246]**. All ten sensitivity intervals also span zero.
The mapping includes excluded-parent bridges. It remains incomplete evidence:
64 domains lack inherited V2 group coverage, and singleton fallback families
are not certified free of unknown links. See the hashed
[mapping](../folds/known_family_components.json).

The Spearman interval resamples intact groups and **recomputes both medians in
each draw** on common eligible domains. It estimates a difference of medians,
not a median of paired differences. For whole-chain minus frozen those two
point statistics are +0.000489 and +0.007161, respectively. The latter is
reported separately in JSON and is not assigned the former's interval.

The old reported intervals also reproduce, but they describe a different
accuracy weighting. For whole-chain minus frozen the old interval is
[−0.0161, +1.0165] percentage points around +0.5017 points: pairs are weighted
equally directly within each family. Its central value differs from the
domain-then-family difference of +0.3736 points. The old calculation uses
seed 7 and floor-index percentiles; the corrected analysis uses seed 137 and
linear percentiles. [summary.json](summary.json) separates this legacy parity
check from the matching intervals; the earlier [metric audit](../../metric_audit/)
is preserved as a dated record of what was available before this upload.

[metric_summary.csv](metric_summary.csv) also lists each individual seed's
metrics. Their means and sample standard deviations are separate fields in
JSON. They are not interchangeable with accuracy or Spearman of the ensemble.
[per_domain.csv](per_domain.csv) identifies every excluded domain;
[per_family.csv](per_family.csv) provides both hierarchical and legacy accuracy
values, and [contrasts.csv](contrasts.csv) contains full-precision intervals.

Intervals are pointwise exploratory estimates with no multiple-comparison
adjustment. They are conditional on the fixed learned heads, features and
reported folds and do not quantify uncertainty from retraining. The domain
sign-test p-value in the old report answers a different question and does not
replace these cluster intervals. No new head was fitted or inferred.

Only S3 has a complete prediction table in this upload. **No paired S3-versus-
B173, C152 or S24 contrast is computed here.** Agreement of frozen aggregate
points across other summaries does not independently verify those other arms'
missing pair-level frozen scores. Feature-definition and training-provenance
findings are reported separately in [features](../features/).

Reproduce from the exact published sources, with Python's standard library:

```powershell
python -S -B Analysis/experiment_registry/kirti_update_20261130/metrics/analyze_s3.py --check
python -S -B -m unittest discover -s Analysis/experiment_registry/kirti_update_20261130/metrics -p "test_*.py" -v
```

`--sources` accepts another root containing the original paths;
`--component-map` accepts the accompanying known-family mapping. `--write`
explicitly regenerates this directory's derived files. The input gzip is
streamed directly; no second prediction copy, Torch, model weights or GPU is
needed. Source hashes and the analysis script hash are recorded in the report.
