# Remaining files needed from Kirti

Updated after commit `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa` on November 30. The [follow-up audit](kirti_update_20261130/README.md) supersedes the earlier request for all run records: ten arms now have configurations, summaries and retrospective run records. S3 also has complete per-pair predictions. Its three-input claim and saved-prediction metrics can now be checked. Do not request those files again.

The remaining useful handoff is:

1. **Predictions for the other nine arms**, especially A149, B173, C152 and S24: retain every head/fold/seed, signed target and score, frozen reference, IDs, domain and family. These allow paired cross-arm comparisons and matching uncertainty intervals. A release or accessible download is sufficient; they need not be committed as ordinary Git files.
2. **The exact prepared inputs:** `contrasts.csv`, `frozen_contrasts.csv`, lengths and masks, and endpoint sequences or unambiguous source/structure mappings. Match the hashes in the published records. These are needed to audit actual endpoint overlap and target/mask lineage beyond the currently known component constraints.
3. **Feature-generation provenance:** the generating code/config, decoding-order records, normalization statistics, and links from the declared tensor hashes to the actual extraction run. The current run records were recovered retrospectively, and their driver/order fields are supplied arguments. Large tensors need not be transferred initially, but their contents cannot be independently certified from hash declarations alone.
4. **The calculation behind the B173-minus-C152 Spearman estimate and interval quoted in the full-mixed specification.** The available older bootstrap is accuracy-based; S3 predictions cannot reconstruct a paired B173/C152 interval.
5. **Checkpoint manifests/hashes**, if final reporting requires verification of the saved weights and selected epochs rather than fit records alone.

S3/S24 are completed reported feature ablations; the expanded 111,900-pair mixed-data experiment remains separate. The inspected push includes preparation code but no completed mixed-data training outputs. No additional training is required to recompute metrics from the remaining saved predictions.
