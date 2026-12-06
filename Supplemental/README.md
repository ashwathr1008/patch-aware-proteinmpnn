# Supplemental and historical material

The [final report](../Documentation/Final_Report/Final_Report.pdf) and [evidence guide](../Documentation/Final_Report/README.md) describe the completed 149-feature study and exploratory 173-feature extension. This folder preserves earlier work, separate workflows, and proposed follow-ups without presenting them as the final experiment.

Historical execution checks establish only what ran at that earlier stage. The midreport's small sequence-generation repeat is not a reproducibility result for the final stability benchmark. Dates, allocations, unfinished-work statements, and proposed settings inside archived documents retain their historical meaning.

## Reproduction records

| Record | Scope |
| --- | --- |
| [All-measured regression](reproduction/all_measured_regression.md) | Corrected family training and local-head extension on 1,500 test swaps, separate from the screened main cohort |
| [Legacy stability heads](reproduction/legacy_stability_heads.md) | V2/V3 preparation, 10k CPU runs, caching, and the original whole-chain scoring interface |
| [Expanded mixed pool](reproduction/expanded_mixed_pool.md) | Separate mask workflow and study conventions |
| [Local pilot commands](reproduction/local_pilot.md) | Frozen sequence generation and compatibility demonstrations |
| [PSC record, November 4](compute/psc_20261104.md) | Historical jobs, deadlines, hardware observations, and verified retrieval |

Executable utilities remain under [Code](../Code/README.md) and [Compute](../Compute/psc/README.md). They were not moved into this archive. Current numerical verification is documented with the [main study](../Analysis/local_heads/README.md) and [final report audit](../Analysis/final_report_audit/README.md).

## Midreport evidence and writing

- [Baseline contribution](midreport/ashwath_section.md)
- [Controlled compatibility scoring](midreport/controlled_scoring_results.md)
- [Score decomposition](midreport/decomposition_results.md)
- [Earlier scope statement](midreport/scope_statement.md)
- [Decoding-order exception table](midreport/edge_case_orders.csv)
- [Archived historical result bundles](historical_results/) and their [move manifest](historical_results/archive_manifest.json)

These studies used model compatibility scores or investigated candidate data. They do not establish experimentally improved stability, solubility, or function. The earlier report-assembly instructions were removed.

## Planning history

| Document | Context |
| --- | --- |
| [Local-scorer specification](planning/Patch_Local_Scorer_Experiment_Spec.md), [Word copy](planning/Patch_Local_Scorer_Experiment_Spec.docx) | Original matched-head design |
| [Full mixed-pool specification](planning/Patch_Scorer_Full_Mixed_Experiment_Spec.md) | Separate proposed feature and expanded-training choices |
| [Patch specification](planning/Patch_Scorer_Spec.md) and [architecture draft](planning/Patch_Scorer_Architecture.md) | Earlier design alternatives, not the final implemented architecture |
| [Training inventory](planning/historical_training_inventory.md), [file inventory](planning/data_processed_inventory.csv), [implementation notes](planning/vani_add_training.md) | Historical dataset versions and CPU preparation |
| [Midreport plan](planning/Midreport_Plan_2026-11-04.md), [scope comparison](planning/Midreport_vs_Final_Scope.md), [handoff](planning/Kirti_Handoff_2026-11-04.md) | Earlier schedule and provisional responsibilities |
| [Controlled-scoring plan](planning/Scoring_Experiment_2026-11-04.md) | Original compatibility experiment |
| [eSOL plan](planning/eSOL_Dataset_Plan.md) | Solubility-data investigation, not measured swap folding-stability supervision |

The misleading filename `Planning/final_report.md` became `planning/historical_training_inventory.md`. The actual final report remains under [Documentation/Final_Report](../Documentation/Final_Report/README.md).

## Follow-up specifications

The [AlphaFold2 full-test specification](proposed_followups/AlphaFold2_Full_Test_Swap_Experiment_Spec.md) preserves the original proposal. Variant-specific inference and the reported geometry analyses have since been completed for all 885 swaps. The [executed-run record](../Analysis/af2_swap_run/README.md) distinguishes completed endpoints from remaining analyses and documents the results used in the final report.

The [side-chain-fit specification](proposed_followups/Side_Chain_Fit_on_Similar_Backbones.md) is retained as planning history. Its primary clash analysis is now [completed](../Analysis/sidechain_fit/README.md), alongside the [matched backbone-scoring comparison](../Analysis/paired_backbone/README.md). The analysis guides distinguish verified endpoints from auxiliary outputs that need correction. A trained AlphaFold-feature stability head remains unperformed. Therapeutic motivation remains an application hypothesis, without a demonstrated binding, function, or prospective design outcome.

## Course documents, reading, and template origin

- Original proposal: [PDF](course_documents/Patch%20aware%20protein%20design%20with%20ProteinMPNN.pdf) and [Word source](course_documents/Patch%20aware%20protein%20design%20with%20ProteinMPNN.docx)
- [Proposal feedback](course_documents/Feedback%20on%20Proposal.txt) and [course requirements](course_documents/Project%20Guidelines.txt)
- [Early reading list](literature/early_reading_list.md), separate from the [final bibliography guide](../Papers/README.md)
- Upstream template [attribution](template_origin/README.md), [license](template_origin/LICENSE), and [original class](template_origin/preprint.cls)

Unused template examples and placeholder sections were deleted. The final report's [LaTeX archive](../Documentation/Final_Report/Final_Report_LaTeX.zip) contains the assets required to build that document.

## Archive provenance

[archive_manifest.json](archive_manifest.json) records old and new paths, reasons, before/after hashes, and deletions relative to the published December 5 tree. Markdown archive labels and relative links were updated. Binary documents, tables, the license, and original class preserve their bytes. Scientific evidence bundles remain subject to their original manifests, with the separate [historical-result move manifest](historical_results/archive_manifest.json) recording those relocations.
