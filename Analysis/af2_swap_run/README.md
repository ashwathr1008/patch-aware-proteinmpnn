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

## Spec section 4 error analysis and sensitivity analyses

`scripts/af2_sensitivity.py`, results in `results/sensitivity.json` and
`results/sensitivity.txt`. Unit tests in `scripts/test_af2_sensitivity.py` (65
assertions, all passing) cover the rules that fail silently: the cross-tabulation's
sign conventions in both frozen-preference directions, every tie label, exact ties to
the lower group, single-group families dropped from the contrast, equal parent
weighting within family, and the tie band on the sign subset.

### Error-analysis cross-tabulation — agreement is independent of correctness

Spec: "cross-tabulate whether the frozen-preferred arrangement is closer to the parent
and whether it is experimentally more stable. Report ties separately. Show counts and
family-balanced concordance in correct and incorrect rankings, including denominators
for represented families."

Both axes are read relative to whichever arrangement frozen prefers, so the sign of
the frozen score sets the reference direction.

| Frozen-preferred arrangement | More stable | Less stable | Row total |
|---|---|---|---|
| **Closer to parent** | 365 | 155 | 520 |
| **Farther from parent** | 258 | 107 | 365 |
| **Column total** | 623 | 262 | 885 |

No ties on any axis (frozen 0, displacement 0, measured 0), so all 885 pairs are
informative.

**This is the most informative result in the run.** Geometry agreement is
statistically independent of whether the frozen ranking was right:

- The frozen-preferred arrangement is closer to the parent in **58.6%** of correctly
  ranked pairs and **59.2%** of incorrectly ranked pairs.
- Odds ratio **0.977** — essentially 1.0.

Family-balanced, per the spec's weighting:

| Stratum | Concordance | 95% CI | n | Verdict |
|---|---|---|---|---|
| Frozen ranking correct | 59.19% | [50.75, 68.87] | 623 | excludes 50% |
| Frozen ranking incorrect | 55.48% | [43.71, 65.43] | 262 | includes 50% |

Correct minus incorrect: **+3.71 pp**, well inside either interval. All 8 families are
represented in both strata; none is confined to one.

This answers the spec's secondary question — "Is agreement with the parent geometry
also present when the experimentally more stable arrangement loses the ProteinMPNN
comparison?" — in the affirmative, and that answer is unwelcome for the hypothesis.
AF2 geometry tracks **what frozen prefers, not what is true**. The agreement persists
undiminished on exactly the pairs where frozen picks the less stable arrangement. The
two models share a signal about the sequence that is not a signal about stability,
which is the straightforward explanation for why AF2-vs-frozen concordance (59.24%)
excludes chance while AF2-vs-measured (55.79%) does not.

Per-family denominators, with the stratum inversion visible:

| Family | Correct stratum | n | Incorrect stratum | n |
|---|---|---|---|---|
| 2RU9 | 80.5% | 41 | 25.0% | 4 |
| 1E0L | 78.5% | 115 | 57.7% | 46 |
| 2LVN | 66.6% | 81 | 60.7% | 68 |
| 2MYX | 55.1% | 69 | 66.7% | 12 |
| 1LP1 | 49.2% | 65 | 56.0% | 25 |
| 2JVD | 48.9% | 45 | 34.6% | 26 |
| 2MKX | 48.6% | 142 | 71.6% | 67 |
| 1K1V | 46.2% | 65 | 71.4% | 14 |

The per-family pattern inverts rather than holding a direction: 2MKX (48.6% → 71.6%)
and 1K1V (46.2% → 71.4%) agree *more* when frozen is wrong, while 2RU9 (80.5% → 25.0%,
on 4 pairs) and 2JVD go the other way. There is no coherent family-level structure
here, consistent with the near-unity odds ratio. Spec section 4's caution applies:
association with predicted geometry cannot identify what caused the model preference.

### Wild-type restoration exclusion — vacuous on this cohort

Spec: "Repeat the primary comparison excluding wild-type restorations, which give one
endpoint the parent sequence." **Zero pairs qualify**, so the analysis is identical to
the primary (59.24% / 55.79%). This is a property of the corrected swap-only split,
established rather than assumed:

- No endpoint's sequence equals its parent `reference_sequence`. Every one of the 1770
  endpoint slots differs at 1 or 2 residues.
- All differences are confined to the two swapped positions (0 endpoints differ
  anywhere else), so the parent reference is the correct background and the zero count
  is not a mapping artifact.
- 160 endpoints are *half* restorations: one of the two swapped residues already
  matches the parent, the other does not. The spec does not ask to exclude these, and
  no pair has an endpoint parental at **both** swap positions.

### Consistent-nonzero-sign subset — signal unchanged

Spec: "report the subset with consistent nonzero signs across all three seeds."
Defined strictly: all three per-seed signed differences exceed the spec's 1e-6 Å tie
tolerance in magnitude and share one sign.

| | n | AF2 vs frozen | AF2 vs measured |
|---|---|---|---|
| All pairs | 885 | 59.24%, CI [52.02, 67.21] | 55.79%, CI [47.94, 65.15] |
| Consistent nonzero sign | 716 (80.9%) | 59.09%, CI [51.34, 67.39] | 56.23%, CI [47.89, 66.25] |

Restricting to the 81% of pairs whose sign is seed-stable does **not** sharpen the
result — the primary moves by −0.15 pp and still excludes chance; agreement with
measured stability still includes chance. The 19% of seed-unstable pairs were
therefore not diluting a stronger underlying signal.

This subset also resolves a concern raised in the review above: the strict definition
and `analyze_swaps.py`'s `sign_flip_across_seeds` flag select the **same 716 pairs**,
so the flag's admission of near-tie seeds is inert here (no pair has a seed inside the
tie band). The strict definition is still the one to use on other data.

### Unsigned median-split contrast — not resolved at the median

Spec: split at the pooled median predicted local change computed without labels, exact
ties to the lower group, frozen error per group with equal protein weighting within
family, contrasted only within families present in both groups and averaged equally.

Pooled median 0.1724 Å; lower 443, higher 442, 1 exact tie to the lower group. All 8
families appear in both groups, none excluded.

| Family | Lower error | Higher error | Higher − lower | Lower n | Higher n |
|---|---|---|---|---|---|
| 1E0L | 21.0% | 37.9% | +16.9 | 102 | 59 |
| 2LVN | 39.1% | 54.4% | +15.4 | 76 | 73 |
| 1LP1 | 25.0% | 31.6% | +6.6 | 52 | 38 |
| 2MYX | 13.0% | 18.5% | +5.6 | 54 | 27 |
| 2JVD | 36.8% | 35.7% | −1.1 | 57 | 14 |
| 2MKX | 36.4% | 31.8% | −4.5 | 11 | 198 |
| 2RU9 | 10.7% | 5.9% | −4.8 | 28 | 17 |
| 1K1V | 22.2% | 0.0% | −22.2 | 63 | 16 |

Family-balanced: lower 25.53%, higher 26.98%, **mean higher − lower = +1.46 pp**, with
4 of 8 family contrasts negative. Per spec section 4's own standard — "a contrast
driven by one family, or predicted changes comparable to repeat variability, warrant a
limited interpretation" — this does **not** resolve an association at the median split.

### Continuous values: the gradient sits in the top quintile

The spec requires the continuous view, and it is where the median split turns out to
be the wrong threshold. Frozen error by quintile of predicted change, pairs weighted
equally:

| Quintile | Change range (Å) | Frozen error | Excluding 2MKX | Change range (Å) | Frozen error |
|---|---|---|---|---|---|
| 1 | 0.014–0.077 | 27.1% | | 0.014–0.066 | 28.9% |
| 2 | 0.078–0.141 | 24.3% | | 0.067–0.107 | 28.1% |
| 3 | 0.141–0.232 | 27.7% | | 0.107–0.164 | 19.3% |
| 4 | 0.232–0.674 | 34.5% | | 0.164–0.270 | 25.2% |
| 5 | 0.677–16.805 | 34.5% | | 0.271–2.574 | **42.6%** |

The median (0.1724 Å) falls inside the flat region spanning quintiles 1–3, so the
spec's median split averages the top-end effect away. 2MKX supplies 198 of the 442
higher-group pairs (45%) because 7BPM's depth-3 MSA produces large apparent
displacements, so the all-pairs column is partly a composition effect — but the
top-quintile jump is **larger**, not smaller, once 2MKX is dropped.

Repeating the same family-balanced contrast at the 80th percentile instead of the
median (`exploratory_top_quintile` in the JSON, clearly beyond spec):

| Split | Cut (Å) | Lower | Higher | Family-balanced difference | Families |
|---|---|---|---|---|---|
| Median (spec) | 0.172 | 25.5% | 27.0% | +1.46 pp | 8, positive in 4/8 |
| 80th pct, all families | 0.677 | 29.1% | 44.2% | **+15.04 pp** | 6, positive in 5/6 |
| 80th pct, excluding 2MKX | 0.271 | 23.3% | 31.4% | **+8.13 pp** | 7, positive in 5/7 |

So the spec's secondary question — "Do ranking errors become more frequent as the
predicted A–B structural difference increases?" — gets a qualified yes, but only above
roughly 0.27 Å, and not as a trend across the range. Excluding 2MKX the contrast is
positive in 5 of 7 families, and the two negatives (2RU9, 1K1V) have 4 higher-group
pairs each. The threshold was chosen after seeing the continuous view, so this is
exploratory and needs a pre-registered cut on fresh data before it carries weight.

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

**Not implemented.** The patch-consistency contrast of spec section 4's final
paragraph (patch-only versus whole-chain-only wins by structural group) and figures
1–3 remain open. The error-analysis cross-tabulation and the three sensitivity
analyses are implemented — see below.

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

# spec section 4 sensitivity analyses, and their unit tests
python scripts/af2_sensitivity.py --repo <repo_root> \
  --manifest results/cohort_manifest.json \
  --analysis analysis_corrected.json --out sensitivity.json
python scripts/test_af2_sensitivity.py <repo_root>
```

## Interpretation

Per spec section 4: the run resolved a between-variant signal above repeat
variability for 95.6% of pairs, and found directional agreement between AF2 geometry
and the frozen scorer that excludes chance but is driven by two of eight families. It
did **not** resolve an association between AF2 patch displacement and measured
stability, and restricting to the seed-stable 81% of pairs does not change that.

On the spec's unsigned question, the median split did not resolve an association
(+1.46 pp family-balanced, 4 of 8 families negative). The continuous view the spec
also requires shows why: the gradient is confined to the top quintile of predicted
change, above roughly 0.27 Å, where frozen error rises to 42.6% against ~25% below it
and the family-balanced contrast is +8.13 pp with 2MKX dropped. Spec section 4's own
guidance applies — this is a post hoc threshold on eight families and is reported as
an effect size and a direction to test, not a result.

The error-analysis cross-tabulation is what most constrains the reading of all of the
above. Geometry agreement is independent of ranking correctness — odds ratio 0.977,
58.6% closer among correct rankings against 59.2% among incorrect ones. The
AF2-vs-frozen concordance that excludes chance therefore reflects something the two
models share about the sequence rather than anything about stability, and it persists
undiminished on the pairs where frozen picks the less stable arrangement. That is
consistent with every other endpoint here: the structural arm agrees with the scorer,
the scorer beats the structural arm on truth, and neither patch pooling nor the
structural evidence separates from the frozen baseline.

Neither outcome establishes that AlphaFold recovered the variants' true structures,
and no target-binding endpoint was measured, so the application motivation remains a
hypothesis.
