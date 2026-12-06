# AlphaFold2 full-test swap run — executed results and analysis review

Executes [`Supplemental/proposed_followups/AlphaFold2_Full_Test_Swap_Experiment_Spec.md`](../../Supplemental/proposed_followups/AlphaFold2_Full_Test_Swap_Experiment_Spec.md)
on all 885 held-out test swaps. The spec was written as an unexecuted proposal; this
directory records what the run actually produced.

Repo pinned at `2100185236152f2d85ab1cf210ac93d2b9fc5f44`. Run host MAIL-10, GPU 2.

## Coverage

| Quantity | Expected | Observed |
|---|---|---|
| Endpoint–seed predictions | 5307 | 5307 |
| Fully modeled swaps | 885 | 885 |
| Unique parent/sequence endpoints | 1769 | 1769 |
| Parents / HSSP families | 20 / 8 | 20 / 8 |
| Failures | — | 0 |
| Pairs excluded from the primary endpoint | — | 0 |

ColabFold 1.5.5, `alphafold2_ptm` model_1, 3 recycles, templates off, dropout off,
unrelaxed, seeds 0/1/2, one alignment per parent with the query row substituted.
Full settings and checksums in `provenance/`.

Predictions themselves (16 GB of unrelaxed PDB and confidence JSON) are **not** in
git. `results/cohort_manifest.json` plus `provenance/cohort_checksums.txt` identify
every endpoint; `scripts/verify_predictions.py` re-checks coverage against them.

## Primary result

Spec section 4 primary question: on a shared parent backbone, does frozen ProteinMPNN
prefer the arrangement whose predicted backbone stays closer to the parent around the
two swapped sites?

| Comparison | Concordance | 95% CI | Verdict |
|---|---|---|---|
| AF2 vs **frozen** preference (primary) | 59.24% | [52.02, 67.21] | excludes 50% |
| AF2 vs **measured** stability (error analysis) | 55.79% | [47.94, 65.15] | includes 50% |

Component-block bootstrap, 10,000 draws, seed 137, parent-then-family weighting.
Components map 1:1 to HSSP families in this split, so the block bootstrap is a family
bootstrap. Full per-family denominators and leave-one-family-out in
`results/af2_primary_final.txt`.

So AF2 agrees with the sequence scorer's *direction* above chance, but the agreement
is weak and concentrated: 1E0L 76.0% and 2RU9 75.6% carry it, while 2MKX, 1LP1 and
1K1V sit at ~50% and 2JVD is below chance at 43.7%. Dropping 1E0L alone takes the
primary to 56.99%.

As a *predictor of measured stability* AF2 patch displacement is not distinguishable
from chance, and is ~19 pp below the frozen sequence scorer:

| Arm | Family-balanced test accuracy | vs frozen | 95% CI (pp) |
|---|---|---|---|
| patch_mean | 75.64% ± 0.48 | +1.03 pp | [−3.68, +5.50] |
| whole_chain_mean | 75.06% ± 4.21 | +0.45 pp | [−5.85, +6.37] |
| **frozen** | **74.61%** | — | — |
| local_attention | 72.43% ± 1.33 | −2.18 pp | — |
| **AF2 patch displacement** | **55.79%** | **−18.82 pp** | — |

The patch-aware heads still do not separate from frozen; patch_mean's interval
straddles zero on 5 family wins to 3. The AF2 arm does not rescue the patch
hypothesis.

### 7BPM sensitivity

7BPM has an MSA of depth 3 (query + 2 homologs), so its 209 pairs are functionally
near-single-sequence (median patch pLDDT 73.8, 33% seed sign flips). It is also the
sole parent of family 2MKX and the largest single block in the set — 24% of pairs.
Excluding it (`results/af2_primary_no7bpm.txt`) drops a whole family:

| | All 885 | Excluding 7BPM (676) |
|---|---|---|
| AF2 vs frozen | 59.24%, CI [52.02, 67.21] | 59.71%, CI [51.41, 68.57] |
| AF2 vs measured | 55.79%, CI [47.94, 65.15] | 57.75%, CI [49.44, 67.19] |

The weak-alignment parent was not driving either result. Both conclusions are
unchanged: directional agreement with frozen survives, agreement with measured
stability still includes chance (lower bound −0.56 pp).

## Signal against seed noise

Median between-variant internal-distance change 0.172 Å against median
within-variant (seed-to-seed) change 0.022 Å. **846 / 885 pairs (95.6%)** show a
swap effect exceeding AF2's own seed scatter. 169 / 885 (19%) flip the sign of the
displacement difference across the three seeds. Median patch pLDDT 89.5.

## Analysis-code review against the spec

`scripts/analyze_swaps.py` had no predecessor in the repo and was written from spec
section 3 prose, so it was reviewed line by line against the spec. Findings:

**Fixed — within-variant noise used the wrong ruler.** The noise control compared
seed-to-seed *parent-core-fitted patch RMSD* (a positional quantity) against the
between-variant *internal-distance change RMS*. Spec section 3 says to apply "the
local metric" to different-seed predictions of the same variant, and spec figure 2
plots the two against each other with an equality line — which requires one ruler.
The positional version also carries superposition error the distance metric does not,
inflating noise roughly fourfold (median 0.091 Å vs 0.022 Å). Effect on the headline:
the resolvable fraction was **68.6%**, and is **95.6%** once both sides share the
spec's ruler. It also manufactured a sharp per-parent split that largely disappears
under the fix (2YSB 8%→96%, 2OP7 26%→100%, 5AHT 33%→100%). The primary endpoint is
untouched: median signed displacements and between-variant changes are bit-identical
before and after, so every concordance number above is unaffected. The positional
value is retained as `median_within_variant_patch_rmsd_diagnostic`.

**Verified correct.** Kabsch returns a proper rotation (reflection forbidden via
`diag(1,1,sign(det)))`, `t = cr − cm·R`); the patch RMSD is computed after the core
fit with no refit on the patch, as specified; the core is non-patch Cα only; the
between-variant contrast deduplicates unordered site–neighbour pairs, omits
self-distances, and is superposition-free; signed difference is
patchRMSD(B) − patchRMSD(A) with positive meaning A stays closer; patch size is 10
and swap size 2 for all 885 pairs.

**Inert deviations, documented rather than changed.** (a) Spec section 4 awards half
credit for a displacement tie at ≤ 1e−6 Å, but `local_metrics.TIE_TOLERANCE` is
1e−8; no pair falls in that gap (min |displacement difference| 5.6e−5 Å). (b)
`correctness()` excludes a pair only when the frozen target is exactly 0, where the
spec wants half credit at |frozen| ≤ 1e−8; no pair falls in that gap either (min
|frozen| 9.3e−5). Both would need fixing before this code is reused on data where
near-ties occur.

**Structural caveat, not a code defect.** The parents are released AlphaFold
predictions, so "parent-relative" displacement measures AF2-vs-AF2 geometry, not
deviation from an experimental backbone. A low RMSD supports similarity of the
*modeled* backbone only.

**Not implemented.** Spec section 4 also asks for the wild-type-restoration exclusion
subset, the consistent-nonzero-sign subset as a named sensitivity analysis, the
unsigned contrast split at the pooled median predicted change, and figures 1–3. These
remain open.

## Does the per-parent split indicate overfitting?

No, and the two available tests point the other way.

The resolvable fraction is a property of **AlphaFold2's seed-to-seed reproducibility**
on a given alignment, not of any trained model. AF2 here is a frozen pretrained
checkpoint run in inference only; it never saw this swap data. The frozen ProteinMPNN
arm is likewise untrained on it. Overfitting is a generalization gap between fitted
and held-out data, which this quantity cannot express. Most of the per-parent split
was in any case an artifact of the noise-ruler defect above, and tracks MSA depth and
pLDDT — 7BPM at depth 3 is the only parent still visibly below the rest at 86%.

The arms that *were* trained are the patch heads, and their validation-minus-test gap
is negative for all three — validation is harder than test, the opposite of the
overfitting signature:

| Arm | Validation | Test | Val − Test |
|---|---|---|---|
| patch_mean | 66.78% | 75.64% | −8.86 pp |
| whole_chain_mean | 67.19% | 75.06% | −7.86 pp |
| local_attention | 69.06% | 72.43% | −3.37 pp |

No training-split predictions are published in
`Analysis/local_heads/heldout_predictions.csv` (validation and test only), so a true
train-vs-test gap cannot be computed from the committed data.

One narrower version of the concern does survive: `local_attention` has the best
relative validation standing yet the worst test accuracy of the three, which is what
*selection* overfitting on validation looks like. The spec already flags that the
poster's paired interval applies to validation-selected attention versus frozen. That
is a claim about one arm's model selection, not about the structural signal.

## Reproducing

```bash
# verify coverage against the manifest
python scripts/verify_predictions.py results/cohort_manifest.json <predictions_dir> verification.json

# per-pair structural metrics
python scripts/analyze_swaps.py --manifest results/cohort_manifest.json \
  --inputs ../final_report_reproducibility/inputs \
  --predictions <predictions_dir> --out analysis_corrected.json

# primary endpoint, and the 7BPM sensitivity
python scripts/eval_af2_primary.py <repo_root> analysis_corrected.json
python scripts/eval_af2_primary_drop.py <repo_root> analysis_corrected.json 7BPM.pdb
```

## Interpretation

Per spec section 4: the run resolved a between-variant signal above repeat
variability for 95.6% of pairs, and found directional agreement between AF2 geometry
and the frozen scorer that excludes chance but is driven by two of eight families. It
did **not** resolve an association between AF2 patch displacement and measured
stability. Neither outcome establishes that AlphaFold recovered the variants' true
structures, and no target-binding endpoint was measured, so the application
motivation remains a hypothesis.
