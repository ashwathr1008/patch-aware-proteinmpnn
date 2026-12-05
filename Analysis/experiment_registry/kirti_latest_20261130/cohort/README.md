# Actual mixed-cohort split and endpoint audit

The published **113,737-row fixed-split cohort matches the corrected split constraints**.
The audit reads the hydrated files from commit `a846b4c5b0c6c111878afd35f88524e9a0a34a4a`,
checking compressed LFS SHA256 and size before parsing. This verifies actual prepared rows,
rather than relying solely on extraction-record counts.

| Split | Pairs | Parents | HSSP families | Corrected components |
|---|---:|---:|---:|---:|
| Training | 111,900 | 98 | 46 | 45 |
| Validation | 952 | 21 | 10 | 10 |
| Test | 885 | 20 | 8 | 8 |

Training IDs exactly equal the published resolved mixed pool. Validation/test IDs, targets,
parents, families and recorded regions exactly match the corrected held-out records.
**Zero parents, HSSP families, corrected components, inherited groups or exact endpoint
sequences cross splits.** The corrected component mapping retains the earlier union's links
through excluded source parents; no new clustering or unsupported singleton assumptions are
introduced.

All **114,704 unique endpoint sequences** map consistently to contiguous declared feature-row
indices. `row_a` denotes the variant and `row_b` the reference. Negating native `d` reproduces
the positive-destabilizing target for every row. This checks cache indexing metadata, not the
unpublished tensor contents. Training neighborhood geometry is not recomputed here; held-out
regions are compared to their already-published corrected records.

All **26,408 expected pilot mixed-training IDs** occur in the full training pool. However,
`contrasts_small.csv` is not published, so the exact rows used by the small fits remain
unverified. Their configurations use `train_fraction=1.0` on that separate file; they are not
the CV study's per-family fractional draws.

This closes the split/endpoint gap for the fixed-split **mixed113737** cohort. It does not
supply the older **CV68273** prepared input, validate feature tensors/checkpoints, repeat raw
measurement reconciliation, or prove the absence of remote homology. All source hashes,
compressed sizes, ID digests and qualifications are in [summary.json](summary.json).

From the repository root, after the two pinned LFS payloads have been materialized by
[../artifacts.py](../artifacts.py), run:

```powershell
python -S -B Analysis/experiment_registry/kirti_latest_20261130/cohort/audit.py --check
```

Use `--artifact-root` for another local exact export. `--write --output <path>` creates a
separate replay report. The standard-library checker requires no model weights, GPU, network
or 340 MB V2 manifest. It fails on altered source bytes, duplicate/missing IDs, incorrect
targets or split assignments, inconsistent endpoint indexing, or any known constraint
crossing. No training or inference is performed.
