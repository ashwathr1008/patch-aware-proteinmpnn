# Final report and supporting evidence

Read the [final report PDF](Final_Report.pdf), download the [editable LaTeX ZIP](Final_Report_LaTeX.zip), or review the [tracked LaTeX source](source/main.tex). The ZIP includes the full-precision numerical supplement, both report figures, and the saved geometry, backbone-scoring, and side-chain-clash results. It compiles with XeLaTeX and BibTeX, or Tectonic. The report's page count and artifact checksums are recorded in the [report manifest](report_manifest.json).

The main study uses **149 features**. The 173-feature extension is an exploratory comparison. The evidence snapshot is commit [`1ee46ab`](https://github.com/ashwathr1008/patch-aware-proteinmpnn/tree/1ee46abf130c03ba5278aea6da155162c168a45c), with additional retrospective baseline analyses published in [Analysis/final_report_audit](../../Analysis/final_report_audit/README.md). The [report manifest](report_manifest.json) records paths, checksums, cohort identities, and the table/figure crosswalk.

The [current reproducibility guide](../../Analysis/final_report_reproducibility/README.md) covers the final-report inference replay and model/input checksums. Historical pilot checks are not used as validation of these stability predictions.

## Read the repository in report order

| Report item | Evidence |
| --- | --- |
| Methods and Table 1: cohort | [Cohort audit](../../Analysis/local_heads/cohort_audit.json), [split distributions](../../Analysis/local_heads/cohort_members.csv), [held-out pairs](../../Analysis/local_heads/heldout_pairs.csv), [protocol](../../Analysis/local_heads/protocol.json) |
| Figure 1: 149-feature architecture | [Readout implementation](../../Code/scorer/local_heads.py), [decoder features](../../Code/scorer/predictor.py), [protocol](../../Analysis/local_heads/protocol.json) |
| Table 2: all eight main configurations | [Metrics](../../Analysis/local_heads/metrics_summary.csv), [validation selection](../../Analysis/local_heads/validation_selection.json), [full summaries](../../Analysis/local_heads/results_summary.json) |
| Figure 2: attention ranking minus frozen, by family | [Per-family values](../../Analysis/local_heads/per_family.csv), [paired comparisons](../../Analysis/local_heads/contrasts.csv) |
| Table 3: 149 versus 173 features | [Matched metrics](../../Analysis/swap173/metrics_summary.csv), [paired contrasts](../../Analysis/swap173/contrasts.csv) |
| Appendix A, Table 4: seed variation and RMSE | [Main metrics](../../Analysis/local_heads/metrics_summary.csv) |
| Appendix A, Table 5: regression versus zero | [New paired MAE analysis](../../Analysis/final_report_audit/regression_vs_zero.csv) |
| Appendix B, Table 6: all heads versus frozen | [Complete accuracy and Spearman comparisons](../../Analysis/final_report_audit/all_heads_vs_frozen.csv) |
| Appendix C: all-measured regression | [Separate 1,500-pair study](../../Analysis/full_local_heads/README.md) |
| Appendix C: released stability models | [ThermoMPNN evaluation](../../Analysis/thermompnn_corrected/README.md), [overlap audit](../../Analysis/thermompnn_overlap/README.md) |
| Appendix C: family CV and expanded mixed training | [Separate experiment guide](../../Analysis/experiment_registry/kirti_latest_20261130/README.md) |
| Section 4.3: stability differences with small predicted local changes | [Descriptive summary](../../Analysis/af2_swap_run/results/report_geometry_summary.json), [summary generator](../../Analysis/af2_swap_run/scripts/summarize_report_geometry.py), [saved geometric measurements](../../Analysis/af2_swap_run/results/analysis_corrected.json) |
| Appendix C.3: AlphaFold2 methods and directional comparisons | [Completed analysis](../../Analysis/af2_swap_run/README.md), [primary comparisons](../../Analysis/af2_swap_run/results/af2_primary_final.txt), [sensitivity analysis](../../Analysis/af2_swap_run/results/sensitivity.json) |
| Section 4.4 and Appendix C.4: shared versus variant-specific backbones | [Matched study](../../Analysis/paired_backbone/README.md), [paired results](../../Analysis/paired_backbone/results/paired_backbone.json), [independent verification](../../Analysis/paired_backbone/results/saved_verification.json) |
| Section 5.5 and Appendix C.5: side-chain clashes | [Clash analysis](../../Analysis/sidechain_fit/README.md), [saved results](../../Analysis/sidechain_fit/results/sidechain_fit.json), [independent verification](../../Analysis/sidechain_fit/results/saved_verification.json) |

The additional paired baseline comparisons reuse existing predictions. They do not represent new fitted models. The [audit guide](../../Analysis/final_report_audit/README.md) documents reproduction, historical sources, and the complete 149-versus-173 evaluation coverage.

## Interpret the results consistently

- **Main target:** `y = G(A) - G(B)`, in kcal/mol, where greater published `dG_ML` means greater stability. Positive `y` favors arrangement A and means an A-to-B change is destabilizing. Canonical published prediction columns use this orientation. Some trainer-native fields use the opposite endpoint order.
- **Main accuracy:** pairs within parent, parents within HSSP family, then equal family weights. Ties receive half credit. Reported model results average three seed-specific metrics, not an ensemble of predictions.
- **Correlation:** median signed within-parent Spearman over 11 eligible parents, then averaged across fitted seeds.
- **Energy errors:** pair-weighted MAE/RMSE only for regression and energy-valued references. Frozen likelihoods and ranking scores are not kcal/mol predictions.
- **Intervals:** 10,000 paired bootstrap draws of eight intact components, conditional on completed fits. Secondary intervals are pointwise and unadjusted.
- **Selection:** validation selected attention for ranking and whole-chain mean for regression. Higher descriptive test results from other heads do not replace those selections.

## Interpret the mixed-training comparison

Within each objective, the main 149-feature whole-chain arms share trainer settings, feature extraction, decoding-order procedure, seeds, and identical validation and test swap pairs. Both use raw endpoint reconciliation and the same uncertainty rule. SQLite corroboration covers strict-swap endpoint keys. The strict-swap arm retains eligible deduplicated pairs from the corrected manifest. The mixed arm samples a separate candidate manifest with active training parent coverage. The contrast measures the choice of training set at matched counts, with differences in pair eligibility, sampling, and label distribution. It does not isolate mutation type.

## Keep the experimental settings separate

| Setting | Test set / reference | Qualification |
| --- | --- | --- |
| Main 149 and exploratory 173 | Same 885 swaps, 20 parents, frozen accuracy 74.61% | Previously inspected test data, eight components |
| All-measured regression | 1,500 swaps, 21 parents | Different filtering and training counts |
| ThermoMPNN comparisons | Both 1,500 and 885-pair cohorts | Published train/validation source overlap, exact checkpoint membership unverified |
| Family cross-validation | 68,273 contrasts, 208 domains, frozen 69.73% | Prediction ensembling across seeds and incomplete feature-cache/checkpoint provenance |
| Expanded mixed training | Same 885 IDs, frozen 72.87% | Different feature/decoding-order implementation |

The frozen reference from one pipeline must not be substituted for another's. Section 4.3 reports that substantial measured stability differences can accompany small predicted changes in local backbone geometry. Section 4.4 directly tests structural input with the same frozen scorer: 74.61% shared-backbone versus 74.02% variant-backbone accuracy, a difference of −0.59 points [−5.45, +4.85]. These results support the shared-backbone design as a controlled comparison, without establishing equivalence or experimental structural invariance. Variant scores average three AlphaFold2 seeds before preference assignment. The side-chain subset uses direct patch RMSD ≤0.5 Å (556 pairs), not the internal-distance median split (443 pairs). Clash-based agreement is 50.00% [42.78, 57.73], with 175 ties. These are retrospective analyses on the same eight families. The original protocols retain their dated campaign labels, which need not match their prominence in the final paper.

## Edit, build, and verify

Edit the files under [source](source/). From the repository root:

```bash
python Documentation/Final_Report/build.py --date YYYY-MM-DD --tectonic /path/to/tectonic
python Documentation/Final_Report/build.py --check
python Analysis/af2_swap_run/scripts/summarize_report_geometry.py --check
python Analysis/paired_backbone/scripts/verify_saved.py --check
python Analysis/sidechain_fit/scripts/verify_published.py --check
```

The build runs in a temporary directory, refreshes the resolved bibliography and evidence supplement, and updates the PDF, deterministic LaTeX ZIP, and their manifest together. `--only-cached` restricts Tectonic to already cached resources. The integrity check needs neither TeX nor GPU access. It verifies that the ZIP matches the tracked source, that the artifact hashes match the manifest, and that supplement copies match their repository evidence.

After a content change, rebuild and visually inspect every page before publishing. Run the scientific checks in [CONTRIBUTING.md](../../CONTRIBUTING.md) as well. Building the report verifies document packaging, not new model inference or retraining.
