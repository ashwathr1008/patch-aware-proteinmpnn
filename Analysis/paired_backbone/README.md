# Paired backbone comparison

Frozen ProteinMPNN scores the same 885 held-out composition-preserving swaps
using either the shared parent backbone or a separate AlphaFold2 backbone for
each arrangement. This follow-up tests whether supplying variant-specific
coordinates improves arrangement-choice accuracy under the frozen scoring
protocol. It uses completed AlphaFold2 predictions and does not train a head.
The imported experiment was published at commit
`947e44ee2a0da345d1c6c989ebcf88bf1db9ae16`.

| Condition | Arrangement A | Arrangement B |
|---|---|---|
| Fixed backbone | A on the parent backbone | B on the same parent backbone |
| Variant-specific backbones | A on its own AlphaFold2 backbone | B on its own AlphaFold2 backbone |

Both arms use the same frozen `v_48_020` checkpoint, pinned ProteinMPNN source,
eight fixed decoding orders per parent, sequences, measured labels and tie rule.
The sequence score is the mean log probability per residue, averaged over the
eight decoding orders. The pair score is A minus B, with positive values
favoring A. Arrangement A is the reference endpoint of the comparison, not
necessarily the wild-type sequence.

For the variant arm, A and B use matching AlphaFold2 seeds. Their three
seed-specific pair scores are averaged **before** assigning a preference and
calculating accuracy. This differs from the main learned-head results, which
average separately calculated metrics over fitted seeds. The fixed arm uses one
shared parent backbone. Accuracy averages pairs within parents, parents within
HSSP families, then families equally.

## Result

| Metric | Fixed | Variant-specific | Variant minus fixed |
|---|---|---|---|
| Parent-then-family accuracy | 74.61% | 74.02% | -0.59 pp, 95% interval [-5.45, +4.85] |
| Absolute accuracy interval | [66.08, 82.33]% | [69.01, 78.87]% | Paired interval above |
| Pair-weighted accuracy | 70.40% (623/885) | 71.19% (630/885) | +0.79 pp |

Variant-specific coordinates change 243 of 885 preferences. They correct 125
fixed-backbone errors and reverse 118 fixed-backbone correct decisions. The
paired interval does not establish an accuracy improvement, and does not
establish equivalence or random reassignment of preferences.

The intervals use 10,000 paired percentile bootstrap draws of eight intact HSSP
families, seed 137. These families correspond one-to-one with the corrected
components. All nested parents and scores remain together. The intervals are
retrospective, pointwise and conditional on the existing cohort, frozen scoring
protocol and three AlphaFold2 seeds. They do not represent full uncertainty
over structure prediction or generalization to new families.

Family differences range from -10.44 percentage points for 1E0L to +11.27 for
2JVD, with five of eight negative. Leaving one family out gives differences
between -2.29 and +0.82 points.

![Per-family difference](figures/per_family_difference.png)

## Fixed-backbone reproduction and coverage

The saved fixed-backbone scores reproduce all published preferences and the
74.6110% family-balanced accuracy. Their maximum absolute difference from the
published scores is 4.17e-7. This is numerical agreement, not bitwise equality.
The saved record reports unchanged checkpoint weights, the pinned ProteinMPNN
source and checkpoint hashes, 885 pairs in both arms, 5,307 endpoint-seed scores,
zero exclusions and zero ties.

The saved-data verifier checks pair IDs, parent/family assignments, targets,
published scores, score-derived verdicts, structural subgroup membership and
family/component correspondence against the existing evidence. It checks that
the variant score matches the average of the three recorded seed scores within
their six-decimal rounding precision. It does not repeat model execution or
verify the raw structures on lab storage.

## Secondary displacement split

The 0.5 Angstrom direct A-B patch RMSD cutoff is carried forward from the
side-chain-fit protocol. It is an operational definition of similar modeled
backbones, not a validated boundary for structural invariance. This follow-up
reuses previously inspected test data.

| Subset | Pairs | Fixed | Variant | Paired difference, 95% interval | Corrected errors | Reversed correct calls |
|---|---|---|---|---|---|---|
| RMSD <= 0.5 Angstrom | 556 | 76.11% | 75.20% | -0.91 pp [-5.43, +3.63] | 59 | 60 |
| RMSD > 0.5 Angstrom | 329 | 61.45% | 69.29% | +7.84 pp [-5.95, +22.26] | 66 | 58 |

Both intervals include zero. The observed higher-minus-lower difference in
these treatment contrasts is **+8.76 points**, with interval [-4.09, +21.94].
The original `diagnostics.json` reports +8.64 because its script used the mean
of the bootstrap draws as the point estimate. The additional
[`saved_verification.json`](results/saved_verification.json) preserves that
historical value and reports the observed contrast separately. The original
result files are unchanged.

The positive higher-displacement shifts occur in 2LVN (23 pairs), 2JVD (9) and
2RU9 (4). These families contain 36/329 pairs and receive three of eight equal
family weights. The two largest families in this subgroup, 2MKX and 1E0L, have
negative shifts. Pair-weighted accuracy increases by 2.43 points. These results
do not establish that the benefit differs by modeled displacement.

## Confidence association

Pooled score correlations with the A-minus-B patch pLDDT difference are 0.357
for fixed backbones and 0.671 for variant-specific backbones. The score change
correlates with the pLDDT difference at 0.561. These descriptive associations
can motivate further analysis, but do not show that confidence causes the
score changes or explain why the net accuracy difference is small. No
independent-pair significance test is used for these pooled correlations.

The historical diagnostic artifact also contains exact McNemar p-values.
They treat discordant pairs as independent and do not account for shared
parents or families. They are reproduced for audit purposes and are not the
basis for inference here. Use the family/component bootstrap intervals.

## Reproducing the saved-data analysis

From the repository root, using the Python standard library:

```bash
python -B Analysis/paired_backbone/scripts/verify_saved.py --check
python -B Analysis/paired_backbone/scripts/test_saved_guards.py
```

This checks the original primary and subgroup results, paired decision counts,
fixed-score agreement and confidence correlations. It also verifies the
additional absolute-accuracy intervals and corrected observed interaction
against the saved verification summary. `--write` regenerates only that
additional summary. It never changes the original per-pair scores or results,
and performs no folding, scoring or training.

For a new model-execution repeat, the historical scoring entry point is:

```bash
python Analysis/paired_backbone/scripts/paired_backbone.py \
  --repo <repo_root> --mpnn-dir <ProteinMPNN_checkout> \
  --checkpoint <ProteinMPNN_checkout>/vanilla_model_weights/v_48_020.pt \
  --af2-manifest Analysis/af2_swap_run/results/cohort_manifest.json \
  --predictions <archived_AF2_predictions> \
  --sidechain-fit Analysis/sidechain_fit/results/sidechain_fit.json \
  --device <device> --out <new_result.json> --table <new_per_pair.csv>
```

The archived model-backed test script contains host-specific paths and
requires PyTorch, the checkpoint and raw AlphaFold2 files. Its original
execution record is separate from the portable saved-data verification.

## Execution and interpretation limits

The imported scoring script logged the fixed-baseline comparison without
aborting on a mismatch, and its in-loop sequence check compared the manifest
value with itself. The current entry point now stops before variant scoring
if the fixed scores exceed an absolute 1e-5 tolerance or any preference or
balanced accuracy changes. It also compares the actual PDB residue sequence
with the expected endpoint. Portable guard tests cover mismatched sequences,
nonfinite scores, excessive score differences and changed preferences or
accuracy. These safeguards were added after the original run, without rerunning
inference or changing the saved results. The original AlphaFold2 run records
complete sequence-checked coverage, and the saved-data audit finds no mismatch
in the reported cohort or preferences.

Raw AlphaFold2 PDBs remain in the external laboratory prediction archive.
The committed side-chain-fit summary supplies the structural metrics
and pLDDT values needed for the downstream diagnostic checks. Both arms use
predicted backbones. The result does not determine whether either backbone is
experimentally accurate, establish a physical mechanism, or rule out effects
outside this cohort and scoring protocol.

## Files

Model-execution tests require `PROTEINMPNN_ROOT` to point to a local ProteinMPNN
checkout containing the published checkpoint. The saved-result verifier does
not require this checkout, PyTorch, or GPU access.

- `scripts/paired_backbone.py`: original model-scoring and analysis entry point.
- `scripts/paired_backbone_report.py`: original diagnostics and figure generator.
- `scripts/test_paired_backbone.py`: archived model-backed validation script.
- `scripts/test_saved_guards.py`: portable tests of the current execution guards.
- `scripts/verify_saved.py`: portable saved-data verification and additional intervals.
- `results/per_pair.csv`: 885 pairs with scores, three rounded seed scores and RMSD.
- `results/paired_backbone.json` and `results/diagnostics.json`: unchanged original results.
- `results/saved_verification.json`: additional audit, absolute intervals and observed interaction.
- `figures/`: original figures. Historical captions using McNemar or causal confidence language should be interpreted with the qualifications above.
