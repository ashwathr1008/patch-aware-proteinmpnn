# Final-report saved-prediction audit

This bundle connects the final report to the preserved experiment at commit
`1ee46abf130c03ba5278aea6da155162c168a45c`. The **149-feature experiment is the main
study**. The **173-feature experiment is an exploratory feature ablation** on the
same 885 screened test swaps. These scripts recompute metrics from existing
predictions. They do not train models, run model inference, download artifacts,
or change the canonical experiment directories.

## Contents and scientific scope

| File | Purpose |
| --- | --- |
| `all_heads_vs_frozen.csv` and `.json` | Eight 149-feature and four 173-feature configurations versus their matched frozen reference, with paired accuracy and signed-Spearman intervals. Reproduces five published accuracy contrasts and adds seven retrospective secondary contrasts. |
| `regression_vs_zero.csv` and `.json` | All four 149-feature regression configurations versus the zero-change predictor, with paired MAE intervals. |
| `evaluation_parity.json` | Thirteen checks documenting the corresponding evaluation coverage for the 149- and 173-feature experiments. |
| `figures/` | The report's two 149-feature figures as PDF and PNG, with numeric/source provenance. |
| `manifest.json` | Source and output hashes, canonical commit, report crosswalk, and historical-to-published path mappings. |
| `historical/exploratory_spearman.json` | Unmodified 7 KB Dec 4 report-review reference, originally `Report-review-20261201/exploratory_spearman.json`. Used only to reproduce the earlier 173-feature local-ranking Spearman check. Its internal workspace paths are historical attribution, not runtime dependencies. |

Accuracy averages pairs within each parent, parents within each HSSP family, and
then families equally. Learned-model results average three fitted-seed metrics,
not seed-ensemble predictions. Ties within `1e-8` receive half credit. Signed
Spearman is calculated within parents with at least 20 pairs and nonconstant
vectors, reduced to a median across the same 11 eligible parents per seed, then
averaged across seeds. Regression MAE is pair weighted and measured in kcal/mol.

The canonical target is `y = G_A - G_B`, positive when arrangement A is more
stable. Canonical scores match this target orientation. The saved native learned
score `q` has the opposite sign. Ranking and frozen likelihood scores are not
calibrated kcal/mol predictions.

Paired intervals use 10,000 draws of the eight intact corrected components,
Python `random.Random(137)`, and fitted seeds 137, 271, and 409. All nested
families, parents, and seed predictions stay together. Intervals are pointwise,
unadjusted, retrospective, and conditional on these fitted seeds and the
previously inspected test components. The original validation-selected
149-feature attention ranking head remains the primary ranking configuration.
The all-head file also preserves the original 173 campaign's primary designation.

Every accuracy and Spearman interval against frozen includes zero. All four
regression-minus-zero MAE intervals lie below zero. These statements apply only
to the matched screened 885-pair cohort. They do not establish an improvement
over frozen, equivalence between models, or generalization to new families.

## Reproduction

From the repository root, using Python 3.10 or newer:

```sh
python -B Analysis/final_report_audit/verify_published.py
```

This standard-library entrypoint checks recorded source/output hashes, regenerates
both numerical audits and the parity summary in a temporary directory, and
compares CSV bytes and scientific JSON content. It leaves committed results
unchanged. Required saved predictions are already under `Analysis/local_heads`
and `Analysis/swap173`. No GPU, PyTorch, NumPy, Matplotlib, or new LFS downloads are
required for this verification. Missing local inputs fail explicitly.

To regenerate into a chosen directory, run these in order:

```sh
python -B Analysis/final_report_audit/compare_frozen.py --repo-root . --output /path/to/audit-output
python -B Analysis/final_report_audit/compare_regression_zero.py --repo-root . --output /path/to/audit-output
python -B Analysis/final_report_audit/check_evaluation_parity.py --repo-root . --output /path/to/audit-output
```

Each script defaults to the repository containing it and this audit directory.
The baseline script accepts `--historical-spearman PATH` to override the bundled
historical reference. Provenance paths for an external output directory use the
`audit-output/` prefix. Numerical outputs are independent of output location.

Figure regeneration is optional and uses Matplotlib and its NumPy dependency:

```sh
python -B Analysis/final_report_audit/make_figures149.py --repo-root . --output /path/to/figures
```

The PDFs contain vector artwork and omit changing creation/modification dates.
Rendering bytes can depend on Matplotlib and fonts. The numeric family values,
counts, captions, and source hashes are also recorded separately. The figure
layout and plotted values match the delivered report. No report binary is
included in this analysis bundle.

## Report crosswalk

| Report label | Canonical or supplemental evidence |
| --- | --- |
| `tab:cohort` | `Analysis/local_heads/cohort_audit.json`, `heldout_pairs.csv`, `protocol.json` |
| `fig:workflow` | `Code/scorer/predictor.py`, `local_heads.py`, `Analysis/local_heads/protocol.json`, `validation_selection.json`, and `figures/architecture149.pdf` |
| `tab:results`, `tab:variation` | `Analysis/local_heads/metrics_summary.csv`, `results_summary.json`, `validation_selection.json` |
| `fig:family` | `Analysis/local_heads/per_family.csv`, `results_summary.json`, and `figures/family_accuracy149.pdf` |
| `tab:feature_ablation` | `Analysis/swap173/metrics_summary.csv`, `contrasts.csv`, `protocol.json`, and the 149-feature metrics |
| `tab:zero` | `regression_vs_zero.csv` and `.json` |
| `tab:allheads` | `all_heads_vs_frozen.csv` and `.json` |
| Main pooling/attention/training comparisons | `Analysis/local_heads/contrasts.csv`, `results_summary.json` |

Separate appendix settings retain their own cohorts and protocols:
`Analysis/full_local_heads` has 1,500 all-measured test swaps.
`Analysis/thermompnn_corrected` has 1,500- and 885-pair evaluations, interpreted
with the source-overlap evidence in `Analysis/thermompnn_overlap`.
`Analysis/experiment_registry/kirti_latest_20261130/cv` has 84-family cross-validation,
seed-ensemble metrics, and its own 69.73% frozen reference.
The sibling `mixed` directory uses a different feature/order implementation and
its own 72.87% frozen reference, even though its test pair IDs match the main
885-pair cohort. Do not replace those references with the main study's 74.61%.
No AlphaFold-feature stability head or new AlphaFold inference is reported here.

## Historical preservation

The original workspace scripts, audits, and report archive remain unchanged.
Portable script copies only change path/argument handling, provenance locations,
and parity-summary wording. Both regenerated numeric CSVs match their original
historical files byte for byte. Detailed model metrics and bootstrap results
match the original JSON records exactly. The manifest records original hashes
and new destinations rather than silently rewriting historical source locations.
