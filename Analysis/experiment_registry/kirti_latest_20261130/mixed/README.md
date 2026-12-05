# Audit of Kirti's 24 mixed-pool fits

All 24 published prediction tables are accounted for: four settings × two heads × three seeds, with 885 identical test pairs per fit (21,240 rows). Their pair IDs, parent/family assignments, experimental targets and restoration flags match the earlier screened pilot. The test set contains 20 parents, eight HSSP families and eight corrected components. This analysis uses saved predictions only; it does not train or select another model.

The substantive result is that regression predicts energy differences better than a zero predictor. The larger training pool, local pooling and learned ranking do not establish additional improvement in this small test set: all 20 relevant paired intervals include zero. These intervals allow effects in either direction; they do not establish equivalence or prove no effect.

## Recomputed point estimates

Values below are the arithmetic mean over seeds 137, 271 and 409. Accuracy averages pairs within each parent, parents within each HSSP family, and families equally. MAE is pair weighted, in kcal/mol. SDs and each seed are in `metrics.csv` and `per_seed.csv`.

| Objective / training pairs | Head | Accuracy | MAE |
|---|---|---:|---:|
| Ranking / 111,900 | Whole chain | 71.65% | — |
| Ranking / 111,900 | Local mean | 73.06% | — |
| Ranking / 26,408 | Whole chain | 70.55% | — |
| Ranking / 26,408 | Local mean | 72.94% | — |
| Regression / 111,900 | Whole chain | 73.64% | 0.7002 |
| Regression / 111,900 | Local mean | 71.99% | 0.6714 |
| Regression / 26,408 | Whole chain | 74.87% | 0.7118 |
| Regression / 26,408 | Local mean | 72.23% | 0.6789 |
| Matching frozen ProteinMPNN | Whole chain | 72.87% | — |
| Zero energy difference | Deterministic reference | 50.00% | 0.8248 |

The zero reference RMSE is 0.9570 kcal/mol. Ranking scores and frozen log likelihoods are not calibrated energy predictions, so they have no energy MAE here. Spearman diagnostics require at least 20 contrasts and nonconstant targets/predictions; 11 parents qualify and nine do not for every learned fit and frozen score. They are reported separately, without new Spearman interval claims in this audit.

The source `summary.json` head metrics use the **mean prediction ensemble**, which differs from averaging three fit-level accuracies. For example, small-pool whole-chain ranking is 70.55% by mean seed but 72.29% by ensemble. Both definitions are retained explicitly in this audit's `summary.json`; no seed or definition was selected for its outcome. All 24 reported seed accuracies, all 12 reported regression MAEs, all eight reported ensemble accuracy/Spearman summaries and all four frozen summaries reproduce.

## Matched uncertainty

The analysis resamples the eight corrected components 10,000 times (seed 137), keeping their pairs, parents, families and all models/seeds together. These are exploratory, pointwise 95% percentile intervals; there is no multiple-comparison adjustment. They condition on the three trained seeds and are not complete uncertainty over retraining. The small number of components limits precision.

Selected contrasts below illustrate the full set of 24 in `contrasts.csv`. Negative MAE differences favor the left-hand model; positive accuracy differences favor it.

| Contrast | Difference | 95% interval |
|---|---:|---:|
| Full − small, whole-chain ranking accuracy | +1.10 percentage points | −1.60 to +4.16 |
| Full − small, local ranking accuracy | +0.12 percentage points | −2.23 to +2.58 |
| Full − small, whole-chain regression MAE | −0.0116 kcal/mol | −0.0353 to +0.0226 |
| Full − small, local regression MAE | −0.0075 kcal/mol | −0.0213 to +0.0102 |
| Local − whole, full-pool ranking accuracy | +1.40 percentage points | −4.04 to +6.47 |
| Local − whole, full-pool regression MAE | −0.0289 kcal/mol | −0.0820 to +0.0194 |
| Full local ranking − matching frozen accuracy | +0.18 percentage points | −7.21 to +7.40 |
| Full whole-chain regression − zero MAE | −0.1246 kcal/mol | −0.1824 to −0.0665 |
| Full local regression − zero MAE | −0.1534 kcal/mol | −0.2101 to −0.0893 |
| Small whole-chain regression − zero MAE | −0.1130 kcal/mol | −0.1720 to −0.0611 |
| Small local regression − zero MAE | −0.1459 kcal/mol | −0.2003 to −0.0781 |

All four regression-minus-zero MAE intervals remain negative. All six full-minus-small intervals, six local-minus-whole intervals and eight learned-minus-frozen accuracy intervals span zero. Local mean reduces regression MAE at the point estimate while reducing regression sign accuracy; these are different outcomes, not conflicting calculations.

## Scope and provenance

Source commit: `a846b4c5b0c6c111878afd35f88524e9a0a34a4a`. Inputs are the exact snapshots under `../sources/Analysis/three_heads_rerun/mixed_cohort`, plus the published pilot `Analysis/local_heads/heldout_pairs.csv`. SHA256s, the analysis source hash and metric-helper hash are recorded in the derived summary. Native source `d` and `q` represent variant minus reference stability; both are negated once to match the pilot's positive-destabilizing convention. This preserves accuracy, Spearman and absolute error. Duplicate pairs, missing coverage, different target signs, inconsistent frozen scores or mismatched source summaries fail verification.

The full and small pools use 111,900 and 26,408 training comparisons. Both run up to 400 updates per nominal epoch, so larger pool size does not mean more complete data passes. Ranking uses weight decay 0.0001 and patience 10; regression uses 0.01 and patience 8 with its own checkpoint criterion. The objective comparison therefore also changes regularization/stopping. These are two-head experiments; no attention fit is implied.

The feature/order extraction differs from the earlier pilot. Its frozen score is 72.87%, versus the pilot's 74.61% on the same pairs; this is a scoring difference, not a change in experimental labels. Use each campaign's own frozen comparator. The previous pilot models and results are preserved. The test labels were already examined, so these results are not untouched external validation.

Published test predictions and fit-summary records substantiate the recomputed outcomes. They do not independently verify checkpoint tensors, full validation trajectories or the realized feature cache. The source record's selected epochs and epoch counts are retained without inferring unavailable training histories. Cohort and feature provenance audits elsewhere in the dated registry provide the complementary evidence.

## Reproduce

From the repository root, using Python's standard library:

```text
python -S -B -m unittest discover -s Analysis/experiment_registry/kirti_latest_20261130/mixed -p test_metrics.py -v
python -S -B Analysis/experiment_registry/kirti_latest_20261130/mixed/analyze.py --check
```

`--write` regenerates derived outputs. `--sources` and `--truth` accept alternate copies of the same hashed public inputs. No Torch, external downloads, LFS hydration, training or inference is required. The historical source summaries remain unchanged.
