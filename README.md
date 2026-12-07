# Predicting stability effects of residue arrangement with ProteinMPNN

Final project for **02-741 Generative AI for Biomedicine**, Carnegie Mellon University, Fall 2026. Ashwath Raghuram, Kirti Hargunani, and Vani Nigam.

We ask whether a supervised scorer can identify the more stable of two experimentally measured sequences that differ by a composition-preserving residue swap. Both sequences are scored on the same parent backbone. The main study uses **149 features per residue** from frozen ProteinMPNN. The **173-feature expansion is an exploratory ablation**.

**Start with the [final report](Documentation/Final_Report/Final_Report.pdf), [editable LaTeX ZIP](Documentation/Final_Report/Final_Report_LaTeX.zip), or [report-to-evidence guide](Documentation/Final_Report/README.md).** The [machine-readable report manifest](Documentation/Final_Report/report_manifest.json) maps every table and figure to its inputs.

**[Explore the interactive scoring pipeline](Documentation/Patch_Aware_Scoring_Pipeline.html).** On GitHub, choose **Download raw file**, then open the HTML in your browser. Select any step to see why we tried it, how we tested it, what we found, and the supporting evidence.

The [current reproducibility guide](Analysis/final_report_reproducibility/README.md) covers the final-report models, pinned inputs, checksums, and held-out inference. Earlier pilot work is archived under [Supplemental](Supplemental/README.md).

Explore the completed 885-swap run in the [interactive AlphaFold2 workflow](Documentation/AlphaFold2_Workflow.html). Choose **Download raw file** on GitHub and open the HTML in a browser to inspect the alignment API calls, GPU inference settings, and family-level results for correct and incorrect ProteinMPNN rankings.

## Main experiment

The screened MegaScale cohort contains 26,408 training swaps, 952 validation swaps, and 885 test swaps. Test examples come from 20 parent proteins in eight held-out families/components. The representation combines 128 frozen decoder values with 21 residue-identity indicators.

We fitted whole-chain mean, local mean, and local attention on swaps, plus a whole-chain control on a size-matched mixture of mutation comparisons. Each configuration used regression and ranking with three seeds, giving 24 fits. All share the same validation and test swaps.

| Reported comparison | Result |
| --- | --- |
| Validation-selected attention ranking vs. frozen ProteinMPNN | 72.43% vs. 74.61% accuracy, paired difference −2.18 percentage points, 95% interval [−10.06, +5.45] |
| Local-mean ranking vs. frozen | 75.64% vs. 74.61%, difference +1.03 points, interval [−3.68, +5.50] |
| Validation-selected whole-chain regression vs. zero change | MAE 0.668 vs. 0.825 kcal/mol |
| 173-feature expansion | No established benefit over matched 149-feature readouts |

No learned configuration established better arrangement-choice accuracy than frozen ProteinMPNN. All four main regression configurations had lower MAE than the zero-change reference. The original validation selection is retained even where another model has a higher descriptive test accuracy. These are retrospective internal comparisons on previously inspected test data, with only eight held-out components.

See the [complete main results](Analysis/local_heads/README.md), [full-precision metrics](Analysis/local_heads/metrics_summary.csv), [matched contrasts](Analysis/local_heads/contrasts.csv), and [additional frozen/zero-reference comparisons](Analysis/final_report_audit/README.md).

## Find the evidence

| Role in the report | Entry point | Scope |
| --- | --- | --- |
| Main 149-feature experiment | [Analysis/local_heads](Analysis/local_heads/README.md) | 885 screened test swaps, 24 fits, frozen reference 74.61% |
| Exploratory 173-feature ablation | [Analysis/swap173](Analysis/swap173/README.md) | Same test pairs and seeds, 12 additional fits |
| Completed baseline comparisons and evaluation coverage | [Analysis/final_report_audit](Analysis/final_report_audit/README.md) | Saved-prediction analyses, no new training |
| Complementary AlphaFold2 geometry analysis | [Completed run](Analysis/af2_swap_run/README.md) | 5,307 endpoint-seed predictions for all 885 swaps, with structural metrics and sensitivity analyses |
| Shared versus variant-specific backbones | [Matched frozen scoring](Analysis/paired_backbone/README.md) | Same 885 pairs: 74.61% versus 74.02%, paired difference −0.59 points [−5.45, +4.85] |
| Side-chain clashes on similar predicted backbones | [Contact analysis](Analysis/sidechain_fit/README.md) | 556 pairs, 50.00% agreement [42.78, 57.73], 175 ties |
| All-measured regression | [Analysis/full_local_heads](Analysis/full_local_heads/README.md) | Separate 1,500-pair test cohort |
| Released ThermoMPNN comparisons | [Results](Analysis/thermompnn_corrected/README.md), [overlap audit](Analysis/thermompnn_overlap/README.md) | Descriptive because of published training/validation overlap |
| Family cross-validation and expanded mixed training | [Dated experiment guide](Analysis/experiment_registry/kirti_latest_20261130/README.md) | Separate pipelines with their own aggregation and frozen references |

The [analysis index](Analysis/README.md) covers additional diagnostics. The [experiment registry](Analysis/experiment_registry/README.md) retains detailed historical provenance. Current report inputs and hash-pinned dependencies retain their original paths. Superseded plans, pilot results, and early writing are indexed separately in the [supplemental archive](Supplemental/README.md).

## Reproduce the final-report results

The main ProteinMPNN experiment's evidence snapshot is pinned at [`1ee46ab`](https://github.com/ashwathr1008/patch-aware-proteinmpnn/tree/1ee46abf130c03ba5278aea6da155162c168a45c). Published manifests record SHA-256 checksums for the model, scientific code, cohort, selected heads, and numerical results. The later [AlphaFold2 run](Analysis/af2_swap_run/README.md) records its own execution provenance and downstream analyses.

The main numerical checks use Python's standard library, saved predictions, and no GPU. Large training inputs and some historical prediction payloads use Git LFS. To inspect and verify the main report without downloading those large assets, set `GIT_LFS_SKIP_SMUDGE=1` before cloning:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/ashwathr1008/patch-aware-proteinmpnn.git
cd patch-aware-proteinmpnn
python -B Analysis/local_heads/verify_published.py
python -B Analysis/final_report_audit/verify_published.py
python -B Analysis/final_report_reproducibility/verify.py
```

In bash, prefix the clone command with `GIT_LFS_SKIP_SMUDGE=1`. The checks above do not train models, run inference, or download data. The [inference replay bundle](Analysis/final_report_reproducibility/README.md) documents the separate model-execution check and its required environment. Fresh model training has additional dependencies and inputs, described in the [code guide](Code/README.md), [data guide](Data/README.md), and experiment-specific protocols.

The current inference repeat covers all 24 heads and frozen ProteinMPNN on all 885 test pairs. Reusing the recorded features reproduced all **22,125 predictions exactly**. Fresh feature extraction preserved every arrangement preference and all metrics within `1e-6`, but five fits exceeded the predeclared per-score tolerance. The maximum score difference was `1.7643e-5`. The replay record preserves those strict failures alongside the successful metric checks.

Accuracy is averaged within parents, then within families, then equally across families. Metrics are calculated for each fitted seed before averaging. Confidence intervals resample intact components. Ranking scores and frozen likelihoods are not calibrated energies. The numerical supplement and [report guide](Documentation/Final_Report/README.md) give the sign conventions and units.

## Repository guide

| Directory | Contents |
| --- | --- |
| [Documentation/Final_Report](Documentation/Final_Report/README.md) | Final PDF, LaTeX ZIP, table/figure crosswalk, and manifest |
| [Analysis](Analysis/README.md) | Published results, predictions, verification scripts, and historical audits |
| [Code](Code/README.md) | Feature extraction, readouts, training, scoring, and preparation code |
| [Data](Data/README.md) | Source manifests, prepared cohorts, and structure mappings |
| [Results/swap173-20261201](Results/swap173-20261201) | Published 173-feature run records and checkpoints |
| [Documentation](Documentation/README.md) | Final report and evidence navigation |
| [Supplemental](Supplemental/README.md) | Archived plans, midreport, pilot results, course documents, and unexecuted proposals |
| [Compute/psc](Compute/psc/README.md) | Compute preparation and transfer utilities |

The structural follow-ups support ProteinMPNN's shared-backbone setup as a controlled comparison of sequence placement. Small predicted local backbone changes coexist with measured stability differences, and the matched frozen-scoring experiment did not establish an accuracy gain from variant-specific backbones. Its interval does not establish equivalence. The side-chain clash endpoint did not establish above-chance agreement with stability. These results neither establish unchanged experimental backbones nor identify a physical mechanism. A trained AlphaFold2-feature stability head remains unperformed. Solubility, aggregation, enzyme activity, and prospective design success were not evaluated in the main study.

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and verification, and [Papers/README.md](Papers/README.md) for reference links. The report and dataset manifests retain the relevant scientific citations and template attribution.
