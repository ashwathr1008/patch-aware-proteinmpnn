# AlphaFold2 full-test swap run — executed results and analysis review

Executes [`Supplemental/proposed_followups/AlphaFold2_Full_Test_Swap_Experiment_Spec.md`](../../Supplemental/proposed_followups/AlphaFold2_Full_Test_Swap_Experiment_Spec.md)
on all 885 held-out test swaps. The spec was written as an unexecuted proposal; this
directory records what the run actually produced.

This analysis characterizes predicted local backbone geometry for the same swaps
used in the stability benchmark. It complements the stability measurements and
ProteinMPNN scores. Small predicted changes can coexist with measured stability
differences, but do not establish unchanged experimental structures or explain the
physical source of those differences.

The report's descriptive comparison is preserved in
[`results/report_geometry_summary.json`](results/report_geometry_summary.json).
Of the 443 swaps at or below the pooled median predicted internal-distance change,
111 (25.1%) have an absolute measured stability difference of at least 1 kcal/mol.
These are descriptive pair counts on the previously inspected cohort, without a
prespecified structural-similarity cutoff.

Repo pinned at `2100185236152f2d85ab1cf210ac93d2b9fc5f44`. Execution used laboratory GPU compute.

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

Agreement with the frozen scorer varies across families: 76.0% for 1E0L, 75.6%
for 2RU9, 64.2% for 2LVN, 56.8% for 2MYX, 56.0% for 2MKX, 51.1% for 1LP1,
50.6% for 1K1V, and 43.7% for 2JVD. Dropping 1E0L alone takes the primary
concordance to 56.84%.

The rule that prefers the arrangement with smaller parent-relative patch
displacement gives 55.79% agreement with measured stability. Its interval includes
50%, so this analysis does not establish that the rule predicts the more stable
arrangement above chance. This is a geometric diagnostic, with no fitted stability
head. It does not compare AlphaFold2 and ProteinMPNN as general stability predictors
or test whether experimental backbones remain unchanged. The learned-head
comparisons are documented separately in the [main study](../local_heads/README.md).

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

## Spec section 4 sensitivity analyses

`scripts/af2_sensitivity.py`, results in `results/sensitivity.json` and
`results/sensitivity.txt`. Unit tests in `scripts/test_af2_sensitivity.py`
cover exact ties to the lower
group, single-group families dropped from the contrast, equal parent weighting within
family, and the tie band on the sign subset.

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

Restricting to the 81% of pairs whose sign is seed-stable changes the primary
concordance by −0.15 percentage points. Its interval still excludes 50%, while
agreement with measured stability still includes 50%. This sensitivity does not
provide evidence that excluding seed-unstable pairs strengthens either association.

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

### Continuous values and an exploratory top-quintile contrast

The spec also requests the continuous view. Frozen error by quintile of predicted
change, with pairs weighted equally, is:

| Quintile | Change range (Å) | Frozen error | Excluding 2MKX | Change range (Å) | Frozen error |
|---|---|---|---|---|---|
| 1 | 0.014–0.077 | 27.1% | | 0.014–0.066 | 28.9% |
| 2 | 0.078–0.141 | 24.3% | | 0.067–0.107 | 28.1% |
| 3 | 0.141–0.232 | 27.7% | | 0.107–0.164 | 19.3% |
| 4 | 0.232–0.674 | 34.5% | | 0.164–0.270 | 25.2% |
| 5 | 0.677–16.805 | 34.5% | | 0.271–2.574 | **42.6%** |

The first three pooled quintiles have similar error rates, followed by higher
error in the fourth and fifth. Family composition also varies across the range:
2MKX supplies 198 of the 442 pairs above the median (45%) and has large predicted
displacements alongside 7BPM's depth-3 MSA. Excluding this family gives a higher
error rate in the remaining top quintile. This pattern does not identify MSA depth
as its cause or establish an optimal threshold.

Repeating the same family-balanced contrast at the 80th percentile instead of the
median (`exploratory_top_quintile` in the JSON, clearly beyond spec):

| Split | Cut (Å) | Lower | Higher | Family-balanced difference | Families |
|---|---|---|---|---|---|
| Median (spec) | 0.172 | 25.5% | 27.0% | +1.46 pp | 8, positive in 4/8 |
| 80th pct, all families | 0.677 | 29.1% | 44.2% | **+15.04 pp** | 6, positive in 5/6 |
| 80th pct, excluding 2MKX | 0.271 | 23.3% | 31.4% | **+8.13 pp** | 7, positive in 5/7 |

These descriptive contrasts suggest an association to examine on new data.
Excluding 2MKX, the contrast is positive in five of seven families. The two negative
contrasts (2RU9 and 1K1V) each have four higher-group pairs. The 80th-percentile
threshold was chosen after seeing the continuous results, so this exploratory
comparison does not establish a general trend or a validated structural cutoff.

## Signal against seed noise

Median between-variant internal-distance change 0.172 Å against median
within-variant (seed-to-seed) change 0.022 Å. **846 / 885 pairs (95.6%)** have a
predicted between-variant change exceeding AF2's own seed scatter. 169 / 885 (19%) flip the sign of the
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

**Not implemented.** Spec section 4's error-analysis cross-tabulation (frozen-preferred
× closer-to-parent × experimentally-more-stable), the patch-consistency contrast of
section 4's final paragraph, and figures 1–3 remain open. The three sensitivity
analyses are implemented above.

## Seed reproducibility and model generalization

The fraction of pairs with predicted changes above seed variability describes
AlphaFold2's repeatability on the supplied alignments. It does not measure a
training-to-test generalization gap. AlphaFold2 and the frozen ProteinMPNN reference
were not fitted to these swap stability labels in this study. The noise-metric
correction described above reduced the apparent per-parent split, while 7BPM still
has a lower resolvable fraction (86%) and a shallow alignment.

The supervised ranking heads have lower validation than test accuracy:

| Arm | Validation | Test | Val − Test |
|---|---|---|---|
| patch_mean | 66.78% | 75.64% | −8.86 pp |
| whole_chain_mean | 67.19% | 75.06% | −7.86 pp |
| local_attention | 69.06% | 72.43% | −3.37 pp |

These validation and test cohorts contain different proteins and families, so the
gaps may reflect differences in cohort difficulty. They do not rule out overfitting.
No training-split predictions are published in
`Analysis/local_heads/heldout_predictions.csv`, which contains validation and test
only, so a training-to-test gap cannot be computed from this table.

Local attention has the highest validation accuracy and the lowest test accuracy
of these three readouts. That change in ordering does not by itself establish
selection overfitting. The original validation-selected attention head remains the
primary ranking configuration, and its paired comparison with frozen ProteinMPNN
retains the uncertainty from the eight held-out components.

## Reproducing

From the repository root, verify the report's descriptive summary against the saved
structural metrics and original held-out pair table:

```bash
python -B Analysis/af2_swap_run/scripts/summarize_report_geometry.py --check
```

This check uses existing results and performs no model inference. Use `--write` to
regenerate the summary. The following commands run from `Analysis/af2_swap_run`.
Structural recomputation requires the separately archived prediction files.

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

The run provides complementary structural characterization of experimentally
measured swaps. Median between-variant internal-distance change is small (0.172 Å),
although 95.6% of pairs exceed the corresponding same-variant seed variability.
Among the 443 swaps at or below the median change, 111 have measured stability
differences of at least 1 kcal/mol in magnitude. Substantial measured stability
differences can therefore accompany small predicted local backbone changes.
This does not establish experimental backbone invariance or identify a causal
side-chain mechanism.

Parent-relative displacement agrees with frozen ProteinMPNN preference at 59.24%,
with a component-bootstrap interval excluding 50%. Agreement with measured stability
is 55.79%, with an interval including 50%. Restricting to the seed-stable 81% of pairs
leaves those interpretations unchanged. These results concern this displacement
rule, rather than a trained AlphaFold-feature stability model.

The prespecified unsigned median split gives a family-balanced error difference
of +1.46 percentage points, with four of eight family contrasts negative. After
excluding 2MKX, the exploratory top quintile has 42.6% pair-weighted frozen error
and a family-balanced higher-minus-lower contrast of +8.13 points. The 0.271 Å cut
was chosen after inspecting the continuous results and needs evaluation on new
data. Neither analysis establishes that AlphaFold recovered the variants' true
structures. Separate completed follow-ups now compare [shared and variant-specific
ProteinMPNN backbone inputs](../paired_backbone/README.md) and [side-chain
clashes on similar predicted backbones](../sidechain_fit/README.md). Target binding
and prospective design success remain untested.
