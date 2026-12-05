# Feature provenance update: newly shared run artifacts

This follow-up audits Kirti's publication at commit `3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa`. It preserves the [earlier feature audit](../../feature_audit/README.md) as a dated record of the evidence available before this push. No training, model scoring or tensor reconstruction occurs.

**S3 now has a published three-input configuration, 72 unique fit records, and per-pair prediction bytes.** S24 has a published 24-input configuration and 72 fit records, but its predictions are not in this commit. The configs distinguish C152 (149 + 3 summaries) from S3 (three summaries alone); the ambiguity is resolved at the published configuration/source level. Missing tensor-generation provenance remains a separate limitation.

## Newly available evidence

| Arm | Input width | Hidden width | Declared driver | Published fit records | Prediction file |
| --- | ---: | ---: | --- | ---: | --- |
| A149 | 149 | 64 | `23a7186` | 72 | Missing |
| B173 | 173 | 64 | `23a7186` | 72 | Missing |
| C152 | 152 | 64 | `d132e4b` | 72 | Missing |
| S3 | 3 | 64 | `62895dc` | 72 | Shared |
| S24 | 24 | 64 | `62895dc` | 72 | Missing |
| E128 | 173 | 128 | `23a7186` | 48 | Missing |
| D25 / D50 | 173 | 64 | `d132e4b` | 48 each | Missing |
| D25 / D50 step-coupled | 173 | 64 | `23a7186` | 48 each | Missing |

All ten arms supply `summary.json` and retrospective `run_record.json`. Each pair agrees exactly on config and per-fit records. The grids contain all configured heads × eight folds × seeds 7/17/27 without duplicates: **600 published fit records**, not 600 independently inspected checkpoints. The earlier eight arms' learned and frozen aggregate values are unchanged. Three-head arms have 72 records; two-head arms have 48. E128 changes the hidden width, not the 173-feature input width.

The audit checks source-selected dimensions against every recorded parameter count. At hidden width 64, S3 mean heads have 4,480 parameters, compared with C152's 14,016; S3 attention has 17,088. The declared `62895dc` source selects original columns 170–172 and standardizes all three continuous channels. C152 selects 0–148 and 170–172; S24 selects 149–172. Exact snapshots of the three declared driver versions are in [source_extras](source_extras/manifest.json). The shared head, extractor and ranking helper sources are byte-identical across those declared commits.

## What the S3 result establishes

The new whole-chain S3 summary reports family-macro accuracy **0.7010739702** and median per-domain Spearman **0.5014949612**; its frozen reference reports **0.6973383421** and **0.5010062994**. S24 reports **0.6983597596** and **0.5017330054**. These are seed-ensemble metrics: predictions are averaged across seeds before scoring. The [separate S3 prediction audit](../README.md) supplies the independent raw-prediction analysis; this feature audit verifies byte identities, config/source consistency and exact reported fields.

The S3 values are numerically close to frozen and to the richer feature arms on this reported cohort. That is evidence for a much narrower statement than “the decoder is unnecessary”: it is not an equivalence test or a general conclusion across datasets. A matched C152-minus-S3 or B173-minus-S24 comparison also removes **decoder128 and identity21 jointly**. Complete predictions from both arms are still needed for independently matched uncertainty estimates. Existing `family_bootstrap` fields remain pair-within-family sign-accuracy intervals; they must not be relabeled as Spearman intervals or as intervals for the differently weighted domain-then-family accuracy.

## What input hashes do and do not establish

All ten records declare identical hashes for lengths, prepared contrasts and frozen-reference inputs. All arms except A149 declare the same `fullchain2/decoder_states.npy` hash; A149 declares a different `fullchain` tensor. These are useful new identifiers, but the corresponding tensor/input files or headers have not been shared. We cannot verify their contents, that A149 equals B173's first 149 columns, or the extractor/checkpoint version used to create them.

The records were reconstructed by `recover_provenance.py`: `--driver-commit` and `--decoding-orders` are supplied arguments, and hashes are calculated from files present during recovery. Thus `decoding_orders: 8` is a recorded declaration, not an independently reconstructed tensor property. No extraction run record, fitted normalizer arrays, learned checkpoints or full per-epoch histories accompany this publication. Saved configs and prediction rows improve provenance but do not by themselves certify the executed training source or original input state.

The pinned extractor still captures decoder states from the first fixed decoding order and averages the extra 24 features across requested orders. Its third summary is placed-minus-best log probability, not top-two margin. The new run metadata does not eliminate the previously documented source/proposal discrepancies or identify which extractor version generated the declared tensor hashes.

## Training-budget records and one source-README correction

The older `23a7186` driver computes `max(1, min(400, train_rows // 64))` steps per epoch. Full-data runs still receive 400 steps, but D25 step-coupled runs receive 154–222. The newer drivers use 400 regardless of sample count and explicitly record `steps_per_epoch`; all such records match their source rule. Reported selected/stopped epochs are consistent with the declared maximum and patience. Derived optimizer-update totals are source/config arithmetic, not independently observed optimizer execution.

The new upstream README describes the step-rule confound as approximately 0.001–0.009 Spearman. That range does not cover all published head comparisons: D25 local-mean median Spearman changes from **0.4653599224** to **0.4871877180**, a difference of **+0.0218277956**. The source README is preserved unchanged; [feature_audit.json](feature_audit.json) records all four observed differences rather than repeating the narrower range.

## Reproduce

From the repository root, using only the standard library:

```powershell
python -S -B Analysis/experiment_registry/kirti_update_20261130/features/audit.py
python -S -B -m unittest discover -s Analysis/experiment_registry/kirti_update_20261130/features -p test_audit.py
```

The default command verifies the published report byte-for-byte. `--write` explicitly regenerates only this follow-up's JSON report from the packaged sources. `--sources` can point to an equivalent exact source export. Eight tests check complete grids, duplicate fits, S3/C152 parameter distinctions, config agreement, step rules, stopping records and retained provenance limits. Neither command executes model code or rescans private directories. The original audit, source artifacts and scientific protocols remain unchanged.
