# Original native-patch benchmark: domain bootstrap

This completes the domain-level uncertainty analysis requested in the midreport
feedback. It uses the **original 85-pair, seven-source native-patch benchmark**,
separately from the later experimental stability cohorts. No model was trained
or scored again, and all historical files remain unchanged.

Both frozen checkpoints prefer the original input in 84 of 85 pairs. Resampling
intact source protein chains gives the following descriptive results:

| Weighting | Original preference, both checkpoints | Pointwise 95% domain-bootstrap interval |
| --- | ---: | ---: |
| Every pair equally weighted | 98.82% (84/85) | [95.38%, 100%] |
| Every source protein equally weighted | 97.14% | [91.43%, 100%] |

The values differ because the one source with an exception, `1ENH:A`, has only
five pairs; several other sources have fifteen. Both weightings retain the
source protein as the resampling unit. For the pair-weighted statistic, each
draw recomputes its numerator and denominator after whole proteins are sampled.
For the equal-domain statistic, each sampled protein contributes its mean once.
There are seven resampling units; the 85 pairs are not treated as independent
observations.

The procedure uses **10,000 draws with seed 137**, sampling seven source chains
with replacement. Every overlapping patch and permutation remains with its
source. Both checkpoints use the same draws. Each pair is first averaged across
its eight recorded decoding orders; orders are not treated as independent
replicates. Positive full-chain mean NLL gap means original-input preference;
ties within `1e-8` receive half credit. This tolerance changes no decisions
relative to the historical `1e-6` threshold. The intervals are percentile
intervals with linear quantile interpolation, as recorded in
[protocol.json](protocol.json).

The decomposition remains arithmetically exact for all 170 pair/checkpoint
rows: **maximum |ΔF − ΔU − R| = 0** and **maximum outside-patch unconditional gap
= 0**. Here ΔU is the model's unconditional first-order term and R is the
defined residual. These checks establish computational consistency, not a
causal separation of burial and coupling.

For completeness, mean chain-total gaps are reported under both weightings
(nats per chain):

| Checkpoint | Weighting | Mean ΔF | Mean ΔU | Mean R [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Vanilla | Pair | 15.369 | 13.634 | 1.735 [1.033, 2.370] |
| Vanilla | Equal domain | 14.723 | 13.130 | 1.592 [1.024, 2.199] |
| Soluble | Pair | 15.084 | 13.380 | 1.704 [1.090, 2.217] |
| Soluble | Equal domain | 14.523 | 12.882 | 1.641 [1.142, 2.111] |

Full precision and intervals for ΔF and ΔU are in [summary.json](summary.json).
These are means, whereas some historical tables report medians. Chain totals
depend on length; comparing the two weightings also changes how chains of
different lengths contribute. No ratio of these means is presented as a
mechanistic fraction. [domain_metrics.csv](domain_metrics.csv) contains the
fourteen domain/checkpoint records, including counts and original/tie/permuted
preferences.

The current pair, order, and decomposition tables consistently contain **seven
distinct source groups**, one per source chain. The historical
`Analysis/paired_expanded/run_record.json` says six groups. This inconsistency
is preserved and recorded with the observed mapping in
[provenance.json](provenance.json). The bootstrap uses the seven observed source
chains, without silently editing the historical record or asserting that these
convenience groups are verified homology components.

Interpretation remains limited by seven convenience-sampled proteins, an
extreme preference ceiling, fixed checkpoints, and previously inspected data.
The upper interval endpoint of 100% does not establish universal native
preference. ProteinMPNN is optimized to predict sequence identities from
structure, so preference for the original input is a compatibility control;
it does not establish experimentally measured stability, aggregation, or added
value from a newly trained patch scorer. Some originals are designed scaffolds,
so “original input” is more accurate than universally calling them natural
native proteins. Pretraining overlap and structure/order uncertainty are not
estimated by this bootstrap.

This retrospective analysis pools the historical development and diagnostic
sources only for the stated seven-domain description. It creates no new held-out
test. Intervals are pointwise, conditional on the observed panel, with no
multiple-comparison adjustment. Historical pair-level sign-test p-values are
not reused as independent-protein evidence.

The checker verifies the exact SHA-256 hashes of the saved inputs, all 1,360
raw order rows, 170 averaged pair rows, 170 decomposition rows, common pair IDs,
duplicate-free order coverage, shared decoding-order hashes, both checkpoints,
units and zero invariants. It then recomputes the bootstrap and derived files
using only Python's standard library:

```powershell
python -S -B Analysis/experiment_registry/native_patch_audit/analyze.py --check
python -S -B -m unittest discover -s Analysis/experiment_registry/native_patch_audit -p "test_*.py" -v
```

`--write` explicitly rebuilds this analysis folder's derived JSON/CSV. A fresh
clone needs only the tracked `Analysis/paired_expanded` and
`Analysis/decomposition` input files; no weights, raw experimental datasets,
Torch or GPU are required. JSON and CSV outputs use LF line endings.
