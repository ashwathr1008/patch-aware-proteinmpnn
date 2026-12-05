# Historical plans and specifications

These documents preserve design decisions, proposed work, and earlier preparation records. For the finished study, use the [final report](../Documentation/Final_Report/Final_Report.pdf), [evidence guide](../Documentation/Final_Report/README.md), and [analysis index](../Analysis/README.md). The main report uses 149 features. Its 173-feature extension is exploratory.

A plan is not evidence that every proposed setting was executed. The published [main protocol](../Analysis/local_heads/protocol.json) and [173-feature protocol](../Analysis/swap173/protocol.json) record the corresponding completed experiments.

## Stability study development

| Document | Status and interpretation |
| --- | --- |
| [Local-scorer specification](Patch_Local_Scorer_Experiment_Spec.md), [Word copy](Patch_Local_Scorer_Experiment_Spec.docx) | Original proposal for matched whole-chain, local-mean, and attention comparisons. Final settings and results are in [Analysis/local_heads](../Analysis/local_heads/README.md). |
| [Full mixed-pool specification](Patch_Scorer_Full_Mixed_Experiment_Spec.md) | Separate 173-feature expanded-training plan. Do not substitute its proposed feature definitions or training schedule for the main study. See the [separate mixed-run audit](../Analysis/experiment_registry/kirti_latest_20261130/mixed/README.md). |
| [Patch-scorer specification](Patch_Scorer_Spec.md) and [architecture draft](Patch_Scorer_Architecture.md) | November 6 design documents. Proposed components are not automatically part of the implemented final head. |
| [Preparation and CPU-run inventory](final_report.md), [file inventory](data_processed_inventory.csv) | Historical Vani dataset versions and preparation records. Despite its filename, `final_report.md` is not the final scientific report. |
| [Training implementation notes](vani_add_training.md) | Earlier stages of data preparation and whole-chain training. |

## Midreport and alternative-data planning

| Document | Scope |
| --- | --- |
| [Midreport plan](Midreport_Plan_2026-11-04.md) | Original November schedule and provisional responsibilities |
| [Midreport versus final scope](Midreport_vs_Final_Scope.md) | Historical distinction between compatibility controls and planned measured-outcome evaluation |
| [Kirti handoff](Kirti_Handoff_2026-11-04.md) | Original workflow handoff, not a current assignment |
| [Controlled scoring specification](Scoring_Experiment_2026-11-04.md) | Frozen native/permuted compatibility experiment |
| [eSOL dataset plan](eSOL_Dataset_Plan.md) | Solubility-data investigation, not a source of measured swap folding-stability labels |

The [AlphaFold2 follow-up proposal](../docs/README.md) is retained separately. Original filenames and links remain intact so earlier commits and provenance records can still be interpreted.
