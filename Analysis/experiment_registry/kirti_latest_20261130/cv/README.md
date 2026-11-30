# Ten CV campaigns: paired evidence from all saved predictions

**The results do not support “nothing made a difference.”** On Kirti's reported CV cohort, the output-feature representations B173, C152 and S3 outperform A149 in all nine matched-head comparisons, with positive pointwise 95% intervals for both ranking accuracy and median domain Spearman. They do not establish an improvement over the matching frozen ProteinMPNN reference. Some local heads perform worse than whole-chain heads.

This is an exploratory analysis of already fitted models, not a new training experiment or a multiplicity-adjusted confirmatory analysis. We report all 67 selected comparisons rather than only those whose intervals exclude zero. The [protocol](protocol.json) records the selection and uncertainty conventions; full results are in [contrasts.csv](contrasts.csv).

## What was independently reproduced

The ten hydrated prediction tables match their Git LFS SHA-256 identities at commit `a846b4c5b0c6c111878afd35f88524e9a0a34a4a`. All have the same 68,273 contrast IDs, targets, frozen scores, domain/family assignments and outer-test folds. They cover 208 domains, 84 source families and seeds 7/17/27. Every published aggregate point and every one of the 600 fit-record outer-test accuracies is reproduced from raw predictions. Fit records remain distinct from independently inspected checkpoints or training logs.

The unchanged configs and summaries are reused from the earlier pinned `3c9c862` snapshot; their exact hashes and the new prediction-payload identities are recorded in [summary.json](summary.json). No previous audit or source file is rewritten. The first-pass audit correctly described what was unavailable then; the new LFS tables now close the raw-prediction comparison gap for all ten arms.

Primary metrics preserve the original **seed ensemble**: average predictions over three seeds before scoring. Accuracy averages pairs within domain, domains within family, then families equally. Spearman is the median within-domain correlation among eligible domains with at least 20 contrasts and nonconstant target/prediction. Each comparison uses the same eligible domains for both sides. Individual-seed metrics and their mean/SD are separately reported in [metrics.csv](metrics.csv); they are not substituted for ensemble metrics.

## Representation comparisons

Whole-chain comparisons against A149 are:

| Representation minus A149 | Accuracy difference, percentage points [95% interval] | Difference in median Spearman [95% interval] |
| --- | ---: | ---: |
| B173 | +6.144 [4.908, 7.471] | +0.14386 [0.09899, 0.18816] |
| C152 | +5.818 [4.518, 7.160] | +0.15347 [0.09369, 0.19951] |
| S3 | +5.983 [4.296, 7.717] | +0.15380 [0.09113, 0.20612] |

The corresponding local-mean and local-attention comparisons also have positive intervals for both endpoints. All nine conclusions retain their direction under the separately reported 83-known-component sensitivity analysis.

These are comparisons of the declared representations, not an isolated causal estimate for a single feature. B173 adds 24 output-derived channels to the intended 149-column layout; C152 adds three; S3 replaces that layout with the three summaries alone. Actual tensor bytes remain unavailable, so equivalence of A149 to B173's first 149 columns is not independently certified. C152 versus S3 and B173 versus S24 remove decoder-state and identity channels jointly.

Among richer representations, most paired intervals include zero. One exploratory accuracy difference excludes zero: B173 local attention minus S3 local attention is −2.100 percentage points [−3.603, −0.601]. Its Spearman interval includes zero. This is not a general proof that three inputs are equivalent to or better than all richer representations.

## Locality and frozen-reference comparisons

None of the 25 learned settings has a positive interval excluding zero against frozen for either accuracy or median Spearman. Several are worse: all three A149 heads are worse on both endpoints; additional local-head accuracy differences are negative. An interval including zero does not establish equivalence or prove that a benefit is impossible.

Three of the eight selected locality accuracy comparisons exclude zero in the unfavorable direction:

| Local head minus matching whole-chain head | Accuracy difference, percentage points [95% interval] |
| --- | ---: |
| B173 local mean | −1.388 [−2.530, −0.262] |
| B173 local attention | −2.616 [−3.999, −1.258] |
| C152 local attention | −1.620 [−2.908, −0.359] |

No selected locality Spearman interval excludes zero. The A149 and S3 locality intervals also include zero. These results do not support a consistent local-readout advantage under the tested setup.

Data-fraction, hidden-width and step-rule comparisons are retained in the CSV. They likewise show no favorable interval excluding zero in the selected direction, while some local-mean accuracy differences are negative. For example, the D25 matched-step versus step-coupled local-mean Spearman difference is +0.02183, but its paired interval [−0.01928, +0.03901] includes zero; a nonzero point difference alone is not enough.

## Uncertainty and remaining gaps

Each comparison uses 10,000 paired bootstrap draws with seed 137. Primary resampling draws 84 source families with replacement and retains all nested domains. A separate sensitivity analysis draws the 83 known connected groups, keeping the linked 2LC2/5UP5 families together and preserving the family-weighted accuracy denominator. Both models' Spearman medians are recomputed in each draw; the statistic is their difference, not the median of paired domain differences.

Intervals are **pointwise and exploratory**, without adjustment across 67 comparisons and two endpoints. They condition on the saved fitted ensembles and reported folds. They do not include training/refitting uncertainty. Known components do not resolve unknown homology or endpoint links, and 64 domains still lack inherited source-group coverage. The previous domain-level sign-test p-values are not used as replacements for these clustered intervals.

The newly added `cohort/contrasts.csv.gz` and `cohort/frozen_contrasts.csv.gz` belong to the corrected 113,737-pair mixed cohort. Their uncompressed hashes differ from the CV run records' prepared-input hashes, and their IDs follow a different scheme. They therefore do **not** fill the historical CV prepared-input, tensor-generation or checkpoint-provenance gaps. Those limitations remain explicit. No CV result is merged with the separate corrected 885-pair test analysis.

## Reproduce

Materialize the pinned LFS objects using the [latest artifact instructions](../README.md). The default hydrated root is `Runs/kirti-latest-artifacts`; a different equivalent repository/artifact root can be supplied with `--artifact-root`.

```powershell
python -S -B Analysis/experiment_registry/kirti_latest_20261130/cv/analyze.py
python -S -B -m unittest discover -s Analysis/experiment_registry/kirti_latest_20261130/cv -p test_analyze.py
```

The first command verifies derived JSON/CSV bytes against a complete deterministic recomputation. It requires the LFS payloads, not merely their small Git pointers. `--write` regenerates only this dated CV analysis folder. The seven tests exercise coverage, cross-arm identity, missing/duplicate rows, score validity, comparison selection, linked-family resampling and the difference between ensemble and mean-seed metrics. Everything runs on the CPU with Python's standard library; no model inference or training occurs.
