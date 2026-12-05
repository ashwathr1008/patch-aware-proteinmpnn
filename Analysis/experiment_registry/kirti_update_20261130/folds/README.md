# Updated fold audit: saved S3 predictions and ten campaign records

**S3's saved test assignments are now independently verified.** The new commit
`3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa` supplies ten campaigns' run records and
summaries, plus S3's per-pair predictions. This advances the earlier conditional replay;
it does not certify checkpoint execution or complete biological independence.

## What passes

- S3 contains **614,457 rows: 68,273 unique contrasts × three heads × three seeds**.
  Every contrast occurs exactly once per head/seed. Its domain, family, fold, target,
  frozen prediction and restoration flag agree across all nine repetitions. All predictions
  and targets are finite, and targets are nonzero.
- Observed S3 membership is **208 domains and 84 HSSP families**, exactly the published
  mapping. All 72 head/seed/fold combinations are present, and their test assignments match
  the recorded seed-7, eight-fold partition.
- Across all ten arms, **600 fit records** are unique and complete. Configurations and
  fit records agree between each `summary.json` and `run_record.json`. Recorded train,
  test and test-family counts match the observed S3 cohort and the declared family-wise
  training-fraction rule. For fractional arms, this checks counts, not unpublished sampled IDs.
- All ten recorded assignments agree. Their test bucket and next-bucket validation rule
  reproduce the source algorithm. The partition and fraction-selection functions are
  identical across the three declared driver commits; compact Git source evidence is
  preserved in [driver_rule_evidence.json](driver_rule_evidence.json).
- **Zero known corrected-component, inherited-group or recorded exact-source-sequence
  constraints cross these assignments.** All 337 source parents remain in the union before
  filtering, so excluded-parent bridges are preserved. The merged HSSP families **2LC2 and
  5UP5 remain together in bucket 7**.

| Test fold | Unique S3 contrasts |
|---|---:|
| 0 | 6,064 |
| 1 | 6,327 |
| 2 | 4,997 |
| 3 | 7,703 |
| 4 | 9,468 |
| 5 | 19,263 |
| 6 | 5,705 |
| 7 | 8,746 |

## Evidence that remains unavailable

Only S3 publishes per-pair predictions. The other nine arms' `fold_assignment_verified: true`
fields are source-derived author records, supported by their internal consistency; their raw
test assignments cannot yet be independently checked here.

All ten records declare identical hashes for prepared contrasts, the frozen reference and
lengths. Those files and the feature tensors are not published, so hash agreement between
records is not independent verification of the actual input bytes. The observed prediction
rows cannot establish the upstream uncertainty filtering or prepared-cohort file hash.
Training and validation membership follow the recorded/source rule; there is no independent
checkpoint or executed-training manifest verification.

Inherited-group coverage remains **144/208 domains**; **64 domains are outside the V2 audit**.
The recorded V2 exact-sequence links are checked, but complete Kirti endpoint sequences are
not supplied. Mutation IDs are insufficient for an exhaustive endpoint-sequence overlap check.
The HSSP grouping also uses a heuristic candidate screen and does not exclude all remote
homology. Therefore the supported conclusion is zero **known** crossings, not a certified
clean external benchmark.

## Outputs and reproducibility

[summary.json](summary.json) records campaign-level checks, source hashes and limitations.
[s3_domains.json](s3_domains.json) gives observed domain membership, contrast counts,
per-domain ID digests and available corrected-component mappings.
[known_family_components.json](known_family_components.json) supplies the sensitivity-analysis
mapping: **84 families → 83 known-link resampling blocks**. Only 2LC2/5UP5 merge; other families
remain explicitly labelled HSSP fallback blocks, including uncovered domains. These blocks
preserve known links without asserting that every unmerged family is biologically independent.

The script uses the exact published [source export](../sources/manifest.json), the earlier
committed compact constraints and the prior audit's pure functions. It needs neither the
ignored 340 MB V2 manifest nor a GPU. With Python 3.10 or later, from the repository root:

```powershell
python Analysis/experiment_registry/kirti_update_20261130/folds/audit.py
python -m unittest discover -s Analysis/experiment_registry/kirti_update_20261130/folds -p test_audit.py
```

An alternative exact export can be supplied with `--sources`; `--output` keeps a new replay
separate. The source manifest's hashes are checked before analysis. Twelve tests cover missing
or duplicate predictions/fits, wrong folds, changed metadata, domain/ID mismatches, bad
validation buckets, inconsistent summaries, transitive resampling blocks and altered source
rules. This audit leaves the previous conditional report unchanged and launches no training.
