# Kirti's November 30 artifact update

Source: `kirti/three-heads-impl`, commit `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa`, five commits after the first registry audit. This follow-up supersedes the earlier statement that S3/S24 results and all campaign configurations were unavailable. Earlier audit files remain unchanged as dated snapshots.

## What arrived

- Ten arms now have `summary.json` and retrospective `run_record.json`: A149, B173, C152, S3, S24, D25, D50, their two earlier step-coupled variants, and E128.
- They contain **600 complete, unique head/fold/seed fit records**. S3 and S24 each have 72 records: three heads × eight folds × three seeds. These are published records of prior runs, not new training performed during this audit or independent inspection of 600 saved checkpoints.
- S3 includes **614,457 prediction rows**: 68,273 contrasts × three heads × three seeds. The other nine arms do not include their per-pair predictions in this push.
- Four new scripts prepare the expanded mixed pool, generalize local masks, extract mixed-cohort features, and test mask geometry. No completed 111,900-pair mixed-training outputs were added.

All 26 added files are preserved byte for byte under [sources/](sources/), including the original compressed S3 prediction blob. Its source identity and hashes are in [sources/manifest.json](sources/manifest.json); this reuses the upstream Git blob rather than generating a new prediction table.

## What the new S3 evidence shows

The saved S3 predictions reproduce the published metrics. Primary scoring averages the three seeds' signed scores before computing metrics, matching Kirti's ensemble convention. Accuracy averages pairs within domains, domains within families, then families equally. Spearman is the median within-domain correlation across 199 eligible domains.

| S3 head/reference | Family accuracy | Median domain Spearman |
| --- | ---: | ---: |
| Whole-chain mean | 70.1074% | 0.501495 |
| Local mean | 69.9444% | 0.484695 |
| Local attention | 69.7526% | 0.483701 |
| Frozen ProteinMPNN | 69.7338% | 0.501006 |

The whole-chain advantage over frozen is **+0.3736 percentage points of accuracy**, with a correctly weighted 95% family-bootstrap interval of **[-0.1369, +0.8795] percentage points**. Its difference in median Spearman is **+0.000489**, with interval **[-0.020566, +0.021810]**. Both include zero. All ten computed contrast/metric intervals include zero, covering each S3 head versus frozen and both local heads versus whole-chain.

The known component links merge the 2LC2 and 5UP5 families into one resampling block. A separate 83-block sensitivity analysis gives whole-chain-minus-frozen intervals of **[-0.1513, +0.9105] percentage points** and **[-0.019877, +0.022459] Spearman**, respectively. This does not certify independence where link metadata is absent.

These results support the narrower statement that **a head using the three scalar summaries alone reaches similar observed performance to frozen ProteinMPNN**. They do not establish a learned-head improvement or statistical equivalence. No paired S3-versus-B173/C152/S24 interval can be computed without those arms' predictions. Pointwise intervals are exploratory, conditional on fixed fitted models, and do not cover training/feature uncertainty or adjust for multiple comparisons.

See [metric definitions and reproduction](metrics/README.md), [full metrics/intervals](metrics/summary.json), and separate per-seed descriptive outputs there. The five original S3 bootstrap intervals were also reproduced, but remain labeled as their actual pair-weighted-within-family accuracy statistic; they are not Spearman intervals.

## What is now verified, and what remains conditional

The [fold audit](folds/README.md) verifies S3's actual saved test-fold assignments, complete head/seed coverage, and consistency of domain/family/target/frozen values across repetitions. All ten published assignments match the source shuffle and next-fold validation rule. Known corrected-component, inherited-group and recorded-sequence constraints have zero fold crossings. The 64 domains without inherited-group coverage, absent full endpoint sequences, missing prepared inputs, and unavailable checkpoints remain limitations. The other nine arms' assignments are supported by their records, not independently checked prediction tables.

The [feature audit](features/README.md) checks all ten configurations against their declared source revisions, parameter counts, feature widths and fit records. **S3 is three inputs; C152 is 149+3; S24 is 21+3.** Tensor hashes are now recorded, but their contents and extraction provenance remain unverified. The declared driver/order fields were supplied to retrospective record recovery. The committed extractor's third summary is placed-residue log probability minus the maximum log probability, not the described top-two margin.

The previous eight arms' aggregate metrics are unchanged. One source README claim needs correction: the D25 local-mean step-budget comparison changes median Spearman by **0.02183**, exceeding its stated 0.001–0.009 range. The original source text is preserved and the discrepancy is documented in the feature audit.

## Status of the expanded mixed-data experiment

The new code addresses pool reconstruction and ordinary-mutation neighborhoods, but the pinned `build_masks.py` command fails before reading data: it imports `load_dataset` without calling it, then references undefined `parents` (and later `all_pairs`). A small isolated CLI check reproduces this `NameError`; its 17 geometry unit tests pass but do not exercise that command path. The acceptance gate also counts missing recorded masks without rejecting them. See [the source/readiness review](mixed_pipeline_review.json).

The extractor explicitly documents feature-level order averaging and the `swap_orders_v1` order generator. These differ from the specification's prediction-level averaging and the corrected pilot's `stability_orders_v1`. Resolve or explicitly register that protocol choice before treating a run as a pilot reproduction. This audit makes no claim about unpushed fixes or jobs running elsewhere.

## Reproduction

Run from the repository root with Python; no model weights, GPU, or network are required:

```powershell
python -S -B Analysis/experiment_registry/kirti_update_20261130/verify_sources.py
python -S -B Analysis/experiment_registry/kirti_update_20261130/review_mixed_pipeline.py
python -S -B Analysis/experiment_registry/kirti_update_20261130/features/audit.py
```

The fold and metric folders give their checker/test commands; these also use Python's standard library. Source snapshots are evidence, not an alternative active training pipeline. The [remaining artifact request](../ARTIFACT_REQUEST.md) now asks only for evidence still missing. The [central results table](../RESULTS.md) includes six new S3/S24 head rows, for 58 entries across separate comparison groups.

Publication checks passed from an isolated copy of the staged Git files with site packages disabled: 51 tests (34 registry/audit tests plus the 17 upstream mask-geometry tests), exact source verification, the S3 metric/bootstrap replay, all three derived fold files byte for byte, and the feature/registry verifiers. The separate CLI smoke check reproduces the documented mask-command failure. No training or inference was performed.
