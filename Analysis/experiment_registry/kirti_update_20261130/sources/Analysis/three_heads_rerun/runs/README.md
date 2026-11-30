# Clean re-run artifacts

One directory per arm. `summary.json` carries the driver's full flag set and every
per-fit record; `run_record.json` adds what the driver does not write — the sha256 of
each input, the driver commit the campaign ran at, the reconstructed fold assignment,
and a check that the derived assignment matches the folds visible in the saved
predictions. All ten verify: 68,273 contrasts, all 8 folds, `fold_assignment_verified`
true.

`predictions.csv.gz` is one row per contrast per head per seed, with `q_learned`,
`q_frozen`, `d`, `fold`, `seed`, `domain`, `family` and `restores_wild_type`. Every
number in `endpoints.json` is recomputed from these by `publish.py`, with no GPU.

Only `s3` carries its predictions here. The ten arms total 541 MB of CSV (163 MB
gzipped), which does not belong in plain git history; the rest need Git LFS, which is
not yet configured on this branch. Ask and they can be added.

| Arm | Features | Heads | Fits | Driver commit |
|---|---|---|---|---|
| `b173` | 173 channels | 3 | 72 | `23a7186` |
| `a149` | 149 channels | 3 | 72 | `23a7186` |
| `c152` | 149 + 3 summaries | 3 | 72 | `d132e4b` |
| `s24` | sequence block alone (21+3) | 3 | 72 | `62895dc` |
| `s3` | **3 scalar summaries alone** | 3 | 72 | `62895dc` |
| `e128` | 173, hidden 128 | 2 | 48 | `23a7186` |
| `d50` / `d25` | 173 at 50% / 25%, 400 steps/epoch | 2 | 48 each | `d132e4b` |
| `d50-stepcoupled` / `d25-stepcoupled` | as above, superseded step rule | 2 | 48 each | `23a7186` |

The `-stepcoupled` arms are kept deliberately. They ran under
`steps = min(400, train_rows / batch_size)`, which gave the curve arms fewer optimizer
updates as well as less data; measuring against the step-matched arms shows the
confound was worth about 0.001–0.009 Spearman, i.e. real but not material.
