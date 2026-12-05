# Predicting stability effects of residue arrangement with ProteinMPNN

Final project for **02-741 Generative AI for Biomedicine**, Carnegie Mellon University, Fall 2026. Ashwath Raghuram, Kirti Hargunani, and Vani Nigam.

We ask whether a supervised scorer can identify the more stable of two experimentally measured sequences that differ by a composition-preserving residue swap. Both sequences are scored on the same parent backbone. The main study uses **149 features per residue** from frozen ProteinMPNN. The **173-feature expansion is an exploratory ablation**.

**Start with the [final report](Documentation/Final_Report/Final_Report.pdf), [editable LaTeX ZIP](Documentation/Final_Report/Final_Report_LaTeX.zip), or [report-to-evidence guide](Documentation/Final_Report/README.md).** The [machine-readable report manifest](Documentation/Final_Report/report_manifest.json) maps every table and figure to its inputs.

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
| All-measured regression | [Analysis/full_local_heads](Analysis/full_local_heads/README.md) | Separate 1,500-pair test cohort |
| Released ThermoMPNN comparisons | [Results](Analysis/thermompnn_corrected/README.md), [overlap audit](Analysis/thermompnn_overlap/README.md) | Descriptive because of published training/validation overlap |
| Family cross-validation and expanded mixed training | [Dated experiment guide](Analysis/experiment_registry/kirti_latest_20261130/README.md) | Separate pipelines with their own aggregation and frozen references |
| Historical compatibility pilot | [Midreport guide](Documentation/Midreport/README.md) | Native/permuted compatibility, not measured stability labels |

The [analysis index](Analysis/README.md) covers additional diagnostics. The [experiment registry](Analysis/experiment_registry/README.md) retains detailed historical provenance. Original experiment paths and hash-pinned records are preserved so existing verification commands remain valid.

## Reproduce the reported numbers

The main numerical checks use Python's standard library, saved predictions, and no GPU. Large training inputs and some historical prediction payloads use Git LFS. To inspect and verify the main report without downloading those large assets, set `GIT_LFS_SKIP_SMUDGE=1` before cloning:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/ashwathr1008/patch-aware-proteinmpnn.git
cd patch-aware-proteinmpnn
python -B Analysis/local_heads/verify_published.py
python -B Analysis/final_report_audit/verify_published.py
```

In bash, prefix the clone command with `GIT_LFS_SKIP_SMUDGE=1`. The checks above do not train models, run inference, or download data. Fresh model training has additional dependencies and inputs, described in the [code guide](Code/README.md), [data guide](Data/README.md), and experiment-specific protocols.

Accuracy is averaged within parents, then within families, then equally across families. Metrics are calculated for each fitted seed before averaging. Confidence intervals resample intact components. Ranking scores and frozen likelihoods are not calibrated energies. The numerical supplement and [report guide](Documentation/Final_Report/README.md) give the sign conventions and units.

## Repository guide

| Directory | Contents |
| --- | --- |
| [Documentation/Final_Report](Documentation/Final_Report/README.md) | Final PDF, LaTeX ZIP, table/figure crosswalk, and manifest |
| [Analysis](Analysis/README.md) | Published results, predictions, verification scripts, and historical audits |
| [Code](Code/README.md) | Feature extraction, readouts, training, scoring, and preparation code |
| [Data](Data/README.md) | Source manifests, prepared cohorts, and structure mappings |
| [Results/swap173-20261201](Results/swap173-20261201) | Published 173-feature run records and checkpoints |
| [Documentation](Documentation/README.md) | Course requirements, final report, midreport, and template |
| [Planning](Planning/README.md), [docs](docs/README.md) | Historical specifications and proposed work, clearly distinguished from completed results |
| [Compute/psc](Compute/psc/README.md) | Historical compute preparation and transfer utilities |

The AlphaFold evaluation specification is proposed work, not a completed baseline. AlphaFold-generated parent structures are used as ProteinMPNN inputs, but no AlphaFold-feature stability head was evaluated. Solubility, aggregation, enzyme activity, and prospective design success were not evaluated in the main study.

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and verification, and [Papers/README.md](Papers/README.md) for reference links. The report and dataset manifests retain the relevant scientific citations and template attribution.
