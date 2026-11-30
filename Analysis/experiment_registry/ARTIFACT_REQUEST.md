# Files needed from Kirti to complete run verification

Please identify which completed runs support the final written claims, including whether the three-summary claim refers to **C152 (149 + 3)** or **S3 (3 only)**. The public aggregate report contains A149, B173, C152, data-fraction and capacity arms. S3/S24 are implemented in code but their results were not found in the inspected public artifacts.

For each arm used in the report, provide:

1. **Saved campaign configuration and run record:** source commit; feature tensor/input hashes; channel selection and dimensions; normalization method and fitted statistics; decoding-order rule; seed; training fraction; optimizer and selection settings; selected/stopping epoch or update; completion records and checkpoint hashes.
2. **Per-pair predictions for every head, fold and seed:** contrast ID, parent/domain, HSSP family, fold and split, measured signed target, predicted signed score, and endpoint orientation. Include the frozen predictions and any failure/exclusion records. Preserve individual seed scores even if the published report scores their average.
3. **Actual cohort and fold manifests:** the prepared `contrasts.csv` used by the runs, endpoint A/B sequences or unambiguous source rows, parent reference sequences and mappings, labels and uncertainty fields, actual train/validation/test assignments per fold, lengths and masks, and exact source checksums. Include the frozen-reference join/filter record.
4. **Final result outputs:** per-arm `summary.json`, subgroup outputs, the final endpoint table and plotting data. Identify the artifact and calculation behind the quoted B173-minus-C152 Spearman estimate and interval.

The recorded source paths include `~/work/runs/th-cv`, `~/work/runs/th-cv-nested`, `~/work/runs/fullchain`, `~/work/runs/fullchain2`, and later rerun-arm directories. These paths describe missing sources; the audit did not access them remotely.

Large model weights and feature tensors are not needed for the first metric/fold recomputation if the smaller manifests, sequence/target records, predictions and provenance are complete. Their hashes and generating configuration are needed to link the results to the intended feature implementation. Further tensor inspection may be needed to resolve the margin/order-fusion discrepancy.

If a proposed arm was never run, mark it as not run rather than reconstructing a run record. No new training is needed to recompute correctly defined intervals from complete existing predictions.
