# Kirti metric and confidence-interval audit

The committed `family_bootstrap` intervals measure **sign-accuracy differences**.
They do not measure Spearman differences. They also use different domain
weighting from the accuracy displayed in the same result file. This is a
reporting/evaluation issue; determining the corrected intervals requires saved
predictions, without further model training.

This audit pins Kirti's implementation to commit
`93da2aa8f61e6e13d365896d643e68295024d356`. Exact source snapshots and provenance
are shared in [sources/kirti](../sources/kirti/). Originals remain unchanged.

| Published field | What the code computes |
| --- | --- |
| `family_macro_accuracy` | Mean pair correctness within each domain, then equal domains within family, then equal families |
| `family_bootstrap` | Mean pair correctness difference directly within each family, then equal families; resample intact families |
| `a_median`, `b_median` | Median within-domain Spearman over jointly eligible domains |
| `sign_test` | Paired domain-level sign test comparing those Spearman coefficients |

Correctness receives 1 for the right preferred endpoint, 0 for the wrong one,
and 0.5 for a predicted tie within `1e-8`. The evaluated cohort excludes zero
experimental effects. Spearman instead assesses ordering of effect sizes within
a domain and requires at least 20 contrasts and nonconstant values.

Writing `c_i` for pair correctness, the displayed accuracy is
`mean_f(mean_domain_in_f(mean_pair_in_domain(c_i)))`. The bootstrap uses
`mean_f(mean_pair_in_f(c_left_i - c_right_i))`. A domain with more pairs therefore
has more influence inside the bootstrap than inside the displayed accuracy.
The committed definitions are visible in
[train_patch_head.py](../sources/kirti/train_patch_head.py), lines 129–138 and
179–202. `compare`, lines 499–512, reports Spearman summaries and the separate
accuracy bootstrap together.

For the committed `b173` whole-chain versus frozen comparison:

| Quantity | Value |
| --- | ---: |
| Displayed equal-domain/family accuracy: learned | 70.2687% |
| Displayed equal-domain/family accuracy: frozen | 69.7338% |
| Difference of those displayed accuracies | +0.5349 percentage points |
| Bootstrap's pair-within-family accuracy difference | +0.5734 percentage points |
| Existing interval for that bootstrap statistic | [−0.3737, +1.5110] percentage points |
| Median domain Spearman: learned / frozen | 0.491549 / 0.501006 |
| Difference of those Spearman medians | −0.009458 |
| Matching Spearman or equal-domain accuracy interval | Unavailable from the committed aggregates |

The numerical distinction occurs in **all 49 published within-arm/cross-arm
contrasts**. [relabelled_intervals.json](relabelled_intervals.json) preserves
every original interval, draw count, sign test, and source JSON pointer, with
explicit metric labels. It separately records the displayed accuracy difference
and leaves corrected intervals `null`. No corrected interval is invented.

The planning [design](../sources/kirti/design.md), lines 492–495, describes an
older result as “Spearman, 95% CI [−0.034, −0.013]”. The inspected implementation
does not produce a Spearman bootstrap interval. That planning number also
predates the current rerun endpoints and cannot be transferred to them. The
domain sign-test p-value is a separate inference calculation whose binomial
null does not account for domains clustered within families.

The publisher also **averages predictions across seeds before scoring**
([publish.py](../sources/kirti/publish.py), lines 85–101). These are ensemble
metrics. Our earlier reports average each seed's metric instead. Both summaries
can be useful, but comparisons must identify which one is being used.

Three synthetic examples make the distinctions concrete:

- If experimental effects are `1,2,...,20`, predictions `1,2,...,20` and
  `20,19,...,1` both have 100% sign accuracy. Their Spearman correlations are
  +1 and −1. The implemented accuracy-difference interval is `[0,0]`, although
  the Spearman difference is −2.
- Within one family, let one domain have nine pairs and another have one.
  A model correct on the nine-pair domain and wrong on the other scores 50%
  with equal-domain weighting and 90% with pair weighting. Reverse the two
  models: their difference is 0 versus 80 percentage points, respectively.
- For a positive target, three seed scores `3,−1,−1` give a correct mean score,
  while only one of the three individual seeds is correct: 100% versus 33.3%.

These examples use the two reviewed pure metric functions extracted from the
pinned source; they never execute training code. They are mathematical checks,
not experimental estimates.

No complete Kirti campaign prediction file was found in the pinned Git tree or
the inspected local expected-name artifacts. [artifact_availability.json](artifact_availability.json)
records the search scope and its limits; Kirti's remote compute storage was not
searched. To recompute, obtain every arm's `predictions.csv` with contrast ID,
domain, family, fold, seed, label, learned score and frozen score, plus run
provenance and audited component membership. Align identities and labels, choose
the stated seed aggregation, and resample intact independent groups while
recomputing the exact statistic. A Spearman analysis must specify whether its
endpoint is the difference of medians or the mean/median of paired differences.
Those estimands are also distinct.

The present check verifies source semantics and aggregate preservation. Missing
raw campaign artifacts prevent independent reproduction of the experimental
interval values and complete training provenance.

Run with Python's standard library, from the repository root:

```powershell
python -B Analysis/experiment_registry/metric_audit/audit.py
python -B -m unittest discover -s Analysis/experiment_registry/metric_audit -p "test_*.py" -v
```

The checker validates pinned SHA-256 hashes and regenerates both derived JSON
objects in memory. `--write` explicitly rebuilds the audit outputs; it never
changes upstream sources or experiment results. JSON uses LF line endings.
