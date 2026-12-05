# Data, cohorts, and provenance

The final report's main stability experiment uses the **final MegaScale release, v2_230420**, recorded in [megascale_manifest.json](megascale_manifest.json), from Zenodo record **7992926**. It uses measured composition-preserving sequence pairs and supplied parent backbones. Those backbones were predicted with AlphaFold and are structural inputs to ProteinMPNN, not a new AlphaFold scoring experiment.

## Main 149-feature study and 173-feature extension

| Partition | Swap pairs | Parents | HSSP families | Components |
| --- | ---: | ---: | ---: | ---: |
| Training | 26,408 | 98 | 46 | 45 |
| Validation | 952 | 21 | 10 | 10 |
| Test | 885 | 20 | 8 | 8 |

The main study reconciles the filtered `dG_ML` measurements, excludes conflicting replicates, and retains exact two-site exchanges that pass its uncertainty screen. Related parents remain together in corrected connected-component partitions. The size-matched mixed-training control uses 26,408 mutation comparisons, including 6,347 swaps, from the same training parents. The exploratory 173-feature extension uses the same swap partitions.

| Record | Purpose |
| --- | --- |
| [Main protocol](../Analysis/local_heads/protocol.json) | Cohort, features, objectives, selection, and evaluation rules |
| [Cohort audit](../Analysis/local_heads/cohort_audit.json) | Reconciliation, source hashes, eligibility, and split checks |
| [Published membership](../Analysis/local_heads/cohort_members.csv), [held-out pairs](../Analysis/local_heads/heldout_pairs.csv), [exclusions](../Analysis/local_heads/cohort_exclusions.csv) | Compact records of the evaluated cohort |
| [Cohort publication manifest](../Analysis/local_heads/cohort_publication_manifest.json) | Hashes and provenance of the full preparation |
| [Preparation and training instructions](../Code/scorer/README.md#matched-local-heads-with-ranking-and-regression) | How to rebuild the corrected inputs and run the heads |
| [Final report evidence guide](../Documentation/Final_Report/README.md) | Mapping from reported results to supporting files |

The full main training manifests are expected under `Data/processed/local_heads_20261128/`. That directory and the feature cache are not included in the ordinary published tree. Saved-prediction verification uses the compact analysis bundles. Retraining requires restoring or preparing the full inputs and checking their recorded hashes. Some older large datasets are represented by Git LFS pointers, which are not the underlying data until retrieved.

The acquisition manifest is a dated record. Its original “no training” status describes acquisition time, not the completed project. The [main results](../Analysis/local_heads/README.md) record the subsequent fits.

## Separate stability datasets

The [all-measured regression study](../Analysis/full_local_heads/README.md) evaluates 1,500 test swaps without the main uncertainty screen. The [family-CV and expanded mixed study](../Analysis/experiment_registry/kirti_latest_20261130/README.md) uses different preparation and feature conventions. These datasets are not substitutes for the main cohort.

The older Figure 4 workflow used Zenodo record **7401275**, `Data_tables_for_figs.zip`, and `dG_for_double_mutants_Fig4.csv`. Its source and extraction commands remain documented in the [historical experiment audits](../Analysis/experiment_registry/fold_audit/README.md). The corresponding scripts are [extract_swap_contrasts.py](../Analysis/extract_swap_contrasts.py) and [test_site_pair_geometry.py](../Analysis/test_site_pair_geometry.py). This workflow does not reconstruct the final-release uncertainty-screened cohort above.

The six older `vani_training*` directories are described in the [historical preparation inventory](../Supplemental/planning/historical_training_inventory.md) and [file index](../Supplemental/planning/data_processed_inventory.csv). Their names, pair counts, and original splits should not be interpreted as the final report's partitions.

## Historical generation and compatibility inputs

- [development_manifest.json](development_manifest.json) records 1UBQ, 1VII, and 1CRN for pipeline development. They do not form a held-out biological benchmark. Crambin's disulfides were not constrained during redesign.
- [compatibility_manifest.json](compatibility_manifest.json) records the original seven-source panel and its historical grouping heuristic.
- [compatibility_pairs/](compatibility_pairs/) contains 85 pairs from 17 patches with fixed geometry, preserved composition, staged backbones, and mapping checks. [first_pair/](first_pair/) preserves the original single-pair demonstration.
- The [later domain-bootstrap audit](../Analysis/experiment_registry/native_patch_audit/README.md) explains the historical six-group/seven-source discrepancy.

Historical pilot commands are kept in the [supplemental reproduction notes](../Supplemental/reproduction/local_pilot.md). They are not the final-report inference workflow.

The [patch-builder guide](../Code/patches/DATASET.md) gives regeneration commands. These pairs have no measured folding-stability or aggregation labels.

## Historical eSOL investigation

The [eSOL plan](../Supplemental/planning/eSOL_Dataset_Plan.md), [candidate audit](../Supplemental/historical_results/esol_cohort/), and [structure filter](../Supplemental/historical_results/structure_filter/) concern solubility data. They are separate from the folding-stability experiment. The filter used RCSB metadata for 2,103 entries covering 185 candidates of 20–150 residues. Its approximately 11 MB metadata download was not committed. See [filter_structures.py](../Analysis/filter_structures.py) for the query and filtering implementation.

Keep raw downloads, caches, and local run outputs separate from curated evidence. Preserve source identifiers, measured labels, structure mappings, partition assignments, and hashes when rebuilding data.
