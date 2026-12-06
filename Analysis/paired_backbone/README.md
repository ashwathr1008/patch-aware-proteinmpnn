# Paired backbone comparison

Frozen ProteinMPNN scores the same 885 held-out A/B swap pairs twice. The only
thing that changes between the two arms is the coordinates supplied for scoring.

| Condition | Score for mutant A | Score for mutant B |
|---|---|---|
| **Fixed backbone** | A on the parent backbone | B on the same parent backbone |
| **Variant-specific backbones** | A on its own AlphaFold2 backbone | B on its own AlphaFold2 backbone |

Everything else is held identical: the same frozen `v_48_020` checkpoint, the
same pinned ProteinMPNN source, the same eight fixed decoding orders per parent,
the same sequences, measured labels, tie rule, and parent-then-family weighting.
Within a pair, A and B are always scored under the same decoding order and the
same AlphaFold2 seed. No new folding and no head training was needed.

Orientation follows the rest of the repo: `q = logP(reference A) − logP(variant B)`,
averaged over the eight orders (and over the three seeds in the variant arm).
Positive prefers A.

## Headline

**Variant-specific geometry changes 243 of 885 decisions and buys nothing.**
125 of the fixed scorer's 262 errors are rescued; 118 of its 623 correct calls
are overturned. Family-balanced accuracy moves **−0.59 pp, 95% CI
[−5.45, +4.85]** — an interval comfortably containing zero, and a McNemar exact
test on the 243 discordant decisions gives **p = 0.70**. A quarter of the
cohort's decisions are reshuffled at random with respect to the truth.

![paired contingency](figures/paired_contingency.png)

## Step 1 — the fixed-backbone baseline reproduces exactly

Run before the variant arm was read, as a guard against sign, sequence-mapping
or scoring differences:

| Check | Result |
|---|---|
| Family-balanced accuracy | **74.6110%**, against a published 74.6110% |
| Max absolute score difference vs published `canonical_score` | 4.17e-07 (predeclared tolerance 1e-5) |
| Per-pair preferences changed | **0** |
| Raw counts | **623 correct / 262 wrong**, matching the published counts |
| Frozen-projection identity check | max abs error 0.000e+00 |

The checkpoint (`c9cb4a67…`) and the ProteinMPNN source (LF-normalised
`74c8f9b7…`, upstream `8907e667`) both match the hashes recorded in
`Analysis/final_report_reproducibility/inputs/manifest.json`, and the weight
digest is identical before and after scoring.

## Coverage

885 of 885 pairs scored in both arms. 5307 of 5307 endpoint–seed predictions
used; **0 pairs excluded, 0 endpoint–seed problems**. No pair was dropped and no
missing structure was scored as zero — a short or incomplete backbone is
reported as missing data, never padded. Neither arm produced a single tie.

## Primary result

| | Fixed | Variant-specific | Difference |
|---|---|---|---|
| Family-balanced | 74.61% | 74.02% | **−0.59 pp** [−5.45, +4.85] |
| Pair-weighted (raw) | 70.40% (623) | 71.19% (630) | +0.79 pp |

Paired bootstrap: 10,000 draws resampling the eight intact HSSP families, seed
137. Families disagree in direction, from −10.4 pp (1E0L) to +11.3 pp (2JVD),
with five of eight negative. Leaving any one family out moves the difference
only between −2.29 pp and +0.82 pp, so no single family is holding the result up.

![per-family difference](figures/per_family_difference.png)

## Secondary — the prespecified displacement split

Split at the existing direct A–B patch RMSD of 0.5 Å (556 similar-backbone
pairs, 329 higher-displacement pairs), from the side-chain fit analysis.

| Subset | n | Fixed | Variant | Difference (balanced) | Rescued | Lost | McNemar |
|---|---|---|---|---|---|---|---|
| ≤ 0.5 Å | 556 | 76.11% | 75.20% | −0.91 pp [−5.43, +3.63] | 59 | 60 | p = 1.00 |
| > 0.5 Å | 329 | 61.45% | 69.29% | +7.84 pp [−5.95, +22.26] | 66 | 58 | p = 0.53 |

This is the shape the hypothesis predicted — switching looks like it helps only
where A and B are predicted to adopt different local geometries — but **the
result does not survive inspection, and should not be reported as support.**

- The interval includes zero, and so does the direct interaction test
  (+8.64 pp, 95% CI [−4.09, +21.94]).
- The rescue/loss counts are near-even (66 vs 58); McNemar p = 0.53.
- **The entire apparent gain is three small families.** Every family with a
  positive shift in this subset — 2LVN (n=23), 2JVD (n=9), 2RU9 (n=4) — is tiny.
  Together they hold 36 of 329 pairs (10.9%) but carry 37.5% of the
  family-balanced weight. The two largest families in the subset, 2MKX (n=198)
  and 1E0L (n=65), both move *down*.
- Pair-weighted, the same subset gains only **+2.43 pp** instead of +7.84 pp.

![displacement split](figures/displacement_split.png)

## Why switching churns decisions without improving them

Scoring each sequence on its own predicted backbone imports AlphaFold2's
confidence about that backbone into the score. ProteinMPNN assigns higher log
likelihood to sequences on cleaner, more idealised geometry, so the A-minus-B
difference starts carrying "which endpoint did AlphaFold2 model more
confidently" alongside sequence–structure fit.

| | Fixed | Variant-specific |
|---|---|---|
| Spearman ρ, score vs patch pLDDT (A−B) | +0.36 | **+0.67** |
| Score sign follows the more-confident endpoint | 66.0% | **75.8%** |
| Median \|q\| | 0.031 | 0.052 |

The *change* in score correlates with the pLDDT difference at ρ = +0.56. The
variant arm nearly doubles both the coupling to AlphaFold2 confidence and the
magnitude of the scores: louder, and no more accurate.

![confidence confound](figures/confidence_confound.png)

This is a diagnostic, not a clean decomposition. Both arms score the same
sequences, and some coupling is expected because sequence plausibility drives
ProteinMPNN score and AlphaFold2 confidence alike — the fixed arm already sits
at +0.36. What the comparison shows is that supplying variant-specific
coordinates roughly doubles it.

## Limitations

- **AlphaFold2 confidence is a confound, not a controlled variable.** The two
  arms differ in more than "better geometry": the variant arm also varies how
  well-modelled each endpoint is. These results cannot separate the two.
- **Eight families is a small resampling unit.** Every interval here is wide;
  the primary interval spans about 10 pp. This experiment can exclude a large
  effect, not a small one.
- **Predicted, not experimental, geometry.** Both arms are scored against
  models. The side-chain fit analysis found the direct A–B patch RMSD (median
  0.331 Å) is only ~3.3× the same-variant seed scatter, so for many pairs the
  two "different" backbones are barely different.
- Measured labels of exactly zero are not scored, following the repo's rule.

## Reproducing

```bash
python scripts/paired_backbone.py \
  --repo <repo root> \
  --mpnn-dir <ProteinMPNN checkout> \
  --checkpoint <ProteinMPNN>/vanilla_model_weights/v_48_020.pt \
  --af2-manifest <af2 run>/outputs/cohort/manifest.json \
  --predictions <af2 run>/outputs/predictions \
  --sidechain-fit <af2 run>/outputs/sidechain/sidechain_fit.json \
  --device cuda:1 \
  --out results/paired_backbone.json --table results/per_pair.csv

python scripts/paired_backbone_report.py \
  --table results/per_pair.csv --result results/paired_backbone.json \
  --geometry <af2 run>/outputs/sidechain/geometry.json \
  --out results/diagnostics.json --figures figures

python scripts/test_paired_backbone.py   # 33 assertions
```

Both arms take about three minutes on one GPU. `CUBLAS_WORKSPACE_CONFIG=:4096:8`
is set inside the scripts before torch is imported, as the replay harness does.

### Validation

`scripts/test_paired_backbone.py` runs 33 assertions **before** results are read,
covering the backbone reader (atom order, wrong length, missing atom as missing
data rather than zero), the credit and tie rules, bootstrap determinism and
direction, and the agreement of the weighting with the published 74.61%.

The variant arm's one real shortcut is batching endpoints of a parent into a
single forward pass, which is only safe because `expand` is a no-op when the
leading dimension already equals the batch. That shortcut is tested directly:
batched scores equal one-at-a-time scores (< 1e-5), a score does not depend on
the other members of its batch, passing coordinates directly reproduces the
pinned `backbone_features` path, and scores are invariant to rigid motion of the
backbone.

## Files

```
scripts/paired_backbone.py          both arms, the paired table, the bootstrap
scripts/paired_backbone_report.py   McNemar, concentration, confound, figures
scripts/test_paired_backbone.py     33 validation assertions
results/paired_backbone.json        primary result, per-family, leave-one-out
results/diagnostics.json            subset views, interaction, confound
results/per_pair.csv                885 rows: both scores, per-seed, verdicts, RMSD
figures/                            the four figures above
```

Bulk inputs stay on lab storage at `/home/kirti/af2_swap_run` on MAIL-10: the
AlphaFold2 predictions (`outputs/predictions`) and the structural geometry
(`outputs/sidechain/geometry.json`). The RMSD split used here comes from the
side-chain fit analysis; `results/per_pair.csv` carries each pair's
`median_direct_patch_rmsd_AB`, so the secondary analysis is reproducible from
this directory alone.
