# Remaining files needed from Kirti

Updated after commit `a846b4c5b0c6c111878afd35f88524e9a0a34a4a` on November 30. The [latest audit](kirti_latest_20261130/README.md) verifies all ten CV prediction tables and all 24 new fixed-split mixed-run test predictions. Configurations, summaries and retrospective CV records are available. The full mixed cohort has also been checked against corrected partitions. Do not request those files again.

The remaining useful handoff is:

1. **The historical CV prepared inputs:** its exact `contrasts.csv`, `frozen_contrasts.csv`, lengths and masks, plus endpoint sequences or unambiguous source/structure mappings. Match the hashes in the ten CV run records. The newly published mixed113737 cohort has different hashes and does not substitute for the CV68273 inputs.
2. **The separate small mixed-training manifest:** `contrasts_small.csv` and its checksum. The expected 26,408 pilot IDs occur in the full pool, but the exact small-run training membership cannot be certified from counts and test predictions alone.
3. **Feature-generation provenance:** the generating code/config, decoding-order records, normalization statistics, and links from the declared tensor hashes to the actual extraction run. The current run records were recovered retrospectively, and their driver/order fields are supplied arguments. Large tensors need not be transferred initially, but their contents cannot be independently certified from hash declarations alone.
4. **Checkpoint manifests/hashes and saved validation histories**, if final reporting requires verification of the saved weights/selection rather than published fit records and test predictions alone.

The latest analysis already recomputes paired feature comparisons and correctly defined accuracy/Spearman intervals. Use those documented statistics in place of the older mismatched CI wording. No additional training is required for the current report conclusions; unresolved provenance can be disclosed rather than inventing missing records.
