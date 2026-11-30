# Matched local-head and training-objective comparison

**Status: all 24 primary fits and the validation-only control are complete.**
Validation selection, separate test evaluation, publication, and independent
portable verification passed on 2026-11-28. The bundle contains 45,925 prediction
rows: every fitted validation/test prediction, the validation control, and the
frozen test reference.

This experiment extends the [corrected all-measured Vani comparison](../family_retraining/summary.json).
Those six completed models and their MAEs remain a separate baseline. Here, the
same corrected parent/component folds are restricted to swaps whose measured
stability difference passes the reconciled uncertainty rule. The experiment
compares both model architecture and training objective on this common subset.

| Configuration | What changes | Training pairs |
| --- | --- | ---: |
| Whole-chain mean on swaps | Average learned residue scores over the whole chain | 26,408 swaps |
| Local mean on swaps | Average the same residue-scoring architecture over the two swapped positions and eight nearby residues | 26,408 swaps |
| Local attention on swaps | Allow those local residues to attend to one another before averaging | 26,408 swaps |
| Whole-chain mean on mixed data | Use an equal-size mixture of eligible mutation comparisons from the same training parents | 26,408 comparisons, including 6,347 swaps |

The eligible screened mixed-training pool contained **111,900 pairs**. It was
sampled to match the **26,408** eligible screened swap-training pairs, so the
swap-versus-mixed comparison changes training composition at a fixed sample
count. These are controlled comparisons, not runs using every available mixed
example. The separate all-measured regression comparison uses **40,492**
training pairs per configuration.

Each configuration is fitted with MSE regression and with the ranking protocol,
using seeds 137, 271, and 409. All 24 fits use exactly the same 952 validation
swaps and 885 test swaps. The test subset contains 20 parents, eight HSSP
families, and eight corrected components. Filtering never moves a parent to a
different fold and does not refill held-out sets. See [protocol.json](protocol.json)
for the frozen specification and [cohort_audit.json](cohort_audit.json) for the
reconciliation and exclusions.

## Observed results

The primary comparison did not establish an improvement over frozen ProteinMPNN.
Validation selected **local attention for ranking**; its test accuracy was
72.43%, versus 74.61% for the frozen reference. The paired difference was
**−2.18 percentage points, pointwise 95% interval [−10.06, +5.45]**. Attention
won in four test families and lost in four. This selection remains fixed even
though other heads had higher descriptive test accuracies.

Validation selected **whole-chain mean for regression**, with test MAE
0.66843 ± 0.00401 kcal/mol. Local mean had the lowest descriptive test MAE,
0.65049 ± 0.01149; its paired difference from whole-chain was −0.01795 kcal/mol,
with interval [−0.05081, +0.00084]. It was not substituted for the
validation-selected architecture.

The table gives mean ± sample SD across the three seeds. Accuracy uses the
parent-then-HSSP-family weighting; Spearman is the seed-specific median across
the 11 eligible parents, followed by its mean and SD across seeds.

| Training data / head | Objective | MAE (kcal/mol) | Accuracy (%) | Median parent Spearman |
| --- | --- | ---: | ---: | ---: |
| Swaps / whole-chain mean | MSE | 0.66843 ± 0.00401 | 75.13 ± 1.93 | 0.541 ± 0.045 |
| Swaps / local mean | MSE | 0.65049 ± 0.01149 | 74.19 ± 0.68 | 0.626 ± 0.025 |
| Swaps / local attention | MSE | 0.69423 ± 0.00792 | 70.95 ± 2.31 | 0.508 ± 0.036 |
| Mixed / whole-chain mean | MSE | 0.66784 ± 0.01705 | 74.39 ± 0.38 | 0.537 ± 0.033 |
| Swaps / whole-chain mean | Ranking | — | 75.06 ± 4.21 | 0.604 ± 0.029 |
| Swaps / local mean | Ranking | — | 75.64 ± 0.48 | 0.567 ± 0.019 |
| Swaps / local attention | Ranking | — | 72.43 ± 1.33 | 0.525 ± 0.025 |
| Mixed / whole-chain mean | Ranking | — | 76.68 ± 1.27 | 0.549 ± 0.020 |
| Frozen ProteinMPNN | No fit | — | 74.61 | 0.543 |
| Zero ΔΔG | No fit | 0.82480 | 50.00 | Undefined: constant prediction |

The zero predictor's RMSE is 0.95703 kcal/mol; model RMSEs and exact numbers
appear in [metrics_summary.csv](metrics_summary.csv). Regression attention had
higher MAE than local mean by 0.04374 kcal/mol [0.00571, 0.08159]. The mixed
whole-chain ranking protocol had higher accuracy than its MSE counterpart by
2.29 percentage points [0.76, 3.56]. These are secondary, unadjusted pointwise
comparisons. The swap-versus-mixed whole-chain differences were inconclusive
for both regression MAE and ranking accuracy; all prespecified comparisons are
in [contrasts.csv](contrasts.csv).

The validation-only shuffled control achieved 61.62% accuracy, compared with
66.10% for unshuffled whole-chain ranking seed 137. Constant-reference and
constant-variant validation accuracies were 48.61% and 51.39%. This single
control preserves parent sign balances and does not supply a statistical null
distribution. The 885 test pairs comprise 725 genuine double-mutant swaps and
160 swaps involving a wild-type restoration; subgroup results are retained in
the JSON report. Regression fits ran 9–23 epochs and ranking fits 11–36 epochs;
selected epochs and full histories are published.

## How to read the results

The primary ranking statistic is accuracy averaged within each parent, then
within each HSSP family, then equally across families. A prediction within
`1e-8` of zero receives half credit. Seed-specific accuracies are averaged and
their sample standard deviation is reported. Accuracy is never calculated by
averaging predictions across seeds first.

MAE and RMSE measure the error in kcal/mol and are reported only for the MSE
fits. The ranking head produces a dimensionless score, so its numerical
distance from a measured energy is not an MAE. A zero-ΔΔG predictor supplies a
deterministic reference MAE/RMSE and 50% tie-aware accuracy on this resolved
cohort. It is not fitted or selected.

Within-parent Spearman correlation measures how well the scores order the
measured contrasts. It requires at least 20 contrasts and nonconstant measured
and predicted values. The report gives the median among eligible parents for
each seed, followed by the mean and sample standard deviation across seeds;
excluded parents and reasons are retained.

Architecture selection uses validation alone: minimum seed-mean validation MAE
for regression and maximum seed-mean validation accuracy for ranking. All
prespecified configurations are reported on test, while the primary ranking
contrast compares the validation-selected swap ranking architecture with frozen
full-chain ProteinMPNN log likelihood. That frozen reference has no fitted
head and is checked against the upstream ProteinMPNN output projection.

Paired 95% percentile intervals use 10,000 bootstrap draws with seed 137. The
resampling unit is the intact corrected component, retaining all nested HSSP
families, models, and seeds together. Ranking still gives equal weight to HSSP
families. These intervals are conditional on the three completed training
seeds and only eight test components; they do not describe all training
uncertainty. These are pointwise 95% intervals, with no multiple-comparison
adjustment across the secondary contrasts. Positive accuracy differences favor the left-hand model, while
negative MAE differences favor it.

The single shuffled-sign control is evaluated on validation only and compared
with the unshuffled whole-chain ranking fit at seed 137. Shuffling retains each
parent's sign balance. It is a diagnostic, not a null distribution or a
significance test; exceeding 50% alone does not establish leakage.

## Evidence and verification

`metrics_summary.csv` contains the eight model configurations
and deterministic references, and `contrasts.csv` contains the paired
comparisons. `results_summary.json` retains seed-level metrics, exclusions,
subgroups, and intervals. `per_parent.csv` and `per_family.csv` show the grouping
behind the aggregate metrics.

`heldout_pairs.csv` records common validation/test truth and local regions.
`heldout_predictions.csv` records every fitted validation/test prediction and
the frozen test predictions, with measured and predicted preferred endpoints.
Here A is the reference arrangement and B is the variant arrangement; positive
`canonical_score` favors A. The trainer's native `q` uses the opposite endpoint
order and is preserved separately. The evaluator verifies this negation,
targets, and pair coverage explicitly. Ranking scores from different fitted
heads need not share a numerical scale; compare their decisions and ranking
metrics, not score magnitudes.

`training_history.csv`, `checkpoint_registry.json`, and
`validation_selection.json` preserve the validation selection evidence.
`publication_manifest.json` hashes the exported inputs and records relative
source paths and original hashes. Checkpoints, feature caches, and full raw
datasets remain outside the published result bundle. Numeric output is
preserved; JSON is written with LF line endings so Git normalization does not
change the recorded hashes.

Verification needs only the checked-in tables
and Python's standard library:

```console
python -B Analysis/local_heads/verify_published.py
```

This recomputes the metrics, seed summaries, paired bootstrap intervals,
checkpoint selection, and all derived CSV tables without Torch, GPU access,
checkpoints, or ignored full datasets. Analysis tests use synthetic data and
can also run before production training finishes:

```console
python -B -m unittest discover -s Analysis/local_heads -p "test_*.py" -v
```

## Comparison limits

The historical [comparison table](historical_comparison.csv) preserves the
original Vani and corrected all-measured MAEs. The original swap/mixed MAEs were
0.53677/0.57450, versus corrected three-seed means of 0.54856/0.60948. The folds,
training counts, seeds, and validation procedure differ, so their changes are
descriptive and cannot be attributed solely to leakage correction. The new
resolved subset is another distinct cohort; it does not replace either earlier
result.

Ranking versus regression changes sampling, regularization, and checkpoint
selection along with the loss. It therefore compares training protocols, not
the isolated effect of changing the loss. Local attention also adds parameters;
a predictive gain alone would not demonstrate a particular physical interaction
mechanism. The architecture and objective follow Kirti's design, using the main
specification's shared 149-channel input rather than her branch's standardized
173-channel feature implementation. Previously inspected test data make this
a corrected internal evaluation, not a fresh blind external benchmark.
