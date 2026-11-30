# Mixed-cohort runs: the identical comparison against the pilot

Trained on the resolved mixed pool, evaluated on the pilot's **own** 885 test swaps and 952
validation swaps — identical pair IDs, verified against `cohort_members.csv`. No parent and
no HSSP family appears in both training and test (98 vs 20 parents, 46 vs 8 families, zero
overlap either way).

`extraction_run_record.json` carries the feature cache's provenance: the sha256 of the pool
and the V2 manifest, the eight decoding orders and their seed, and the channel width. The
cache itself (2.86 GB) regenerates in ~13 minutes; see `../cohort/README.md`.

| Run | Objective | Training pool | Fits |
|---|---|---|---|
| `mixed-full` | ranking | 111,900 | 6 |
| `mixed-small` | ranking | 26,408 (pilot subset) | 6 |
| `reg-full` | regression | 111,900 | 6 |
| `reg-small` | regression | 26,408 | 6 |

Each is 2 heads × 3 seeds (137, 271, 409). `predictions.csv.gz` holds the 885 test pairs per
head per seed.

## Results on the 885 test swaps

Ranking, family-macro accuracy, mean over seeds:

| | whole_chain | local_mean |
|---|---:|---:|
| `mixed-full` | 0.7165 | 0.7306 |
| `mixed-small` | 0.7055 | 0.7294 |
| frozen ProteinMPNN (ours) | 0.7287 | |
| pilot frozen / learned | 0.7461 / 0.7668 | |

Regression, pair-weighted test MAE in kcal/mol, mean over seeds (zero-ΔΔG reference 0.8248):

| | whole_chain | local_mean |
|---|---:|---:|
| `reg-full` | 0.7002 | **0.6714** |
| `reg-small` | 0.7118 | 0.6789 |

Both objectives beat the zero predictor, and both put `local_mean` ahead of
`whole_chain_mean` on this cohort — by 1.4 pp in ranking and 0.029 kcal/mol in MAE.

**Read these against their own noise.** Eight test families give a macro-average standard
error of about 4 pp; `local_mean`'s three ranking seeds alone span 3.7 pp (0.7470 / 0.7347 /
0.7101). The locality effect here is positive, while the 84-family cross-validation puts it
at −0.001 to −0.014. Both are consistent with a small effect that eight families cannot
resolve, which is the reason for the 55-component study rather than a result to report.

## Provenance gap, stated

These use a committed train/val/test split, so `recover_provenance.py` cannot build a fold
assignment for them — it supports k-fold campaigns only, and refuses rather than inventing
one. Their provenance is `extraction_run_record.json` plus the `config` block inside each
`summary.json`.
