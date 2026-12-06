# Side-chain fit on similar backbones — executed results

Executes [`Supplemental/proposed_followups/Side_Chain_Fit_on_Similar_Backbones.md`](../../Supplemental/proposed_followups/Side_Chain_Fit_on_Similar_Backbones.md)
on all 885 held-out swaps, reusing the archived AlphaFold2 predictions from the
[885-swap run](../af2_swap_run/README.md). No new folding or MD.

Branched from `3541b30b7061be135262d9e945dcb81d31f28f07`.

## Headline

Among the 556 swaps meeting the specified predicted-backbone similarity cutoff,
lower-clash preference agreed with measured stability at **50.00%**
parent-then-family-balanced concordance, with a 95% interval of
**[42.78, 57.73]%**. This comparison did not resolve concordance above 50%.
It does not establish equivalence or the absence of a stability association.

The specified sensitivity analyses gave estimates of 0.25 Å (45.78%), 1.0 Å
(51.55%), all-three-seeds (51.47%), parent-like scaffold (49.56%), full cohort
(52.47%), the complementary high-RMSD subset (57.92%), 7BPM excluded (51.95%),
and the seed-consistent subset (50.72%). Every interval includes 50%.

Lower-clash preference agreed with frozen ProteinMPNN at 55.43%
(95% interval [50.12, 60.69]%). This is a secondary, unadjusted comparison.
The archived hydrogen-bond proxy gives 55.37% ([51.50, 59.18]%), but an audit
identified a donor-deduplication defect. It must not be interpreted as the
specified donor–acceptor heavy-atom count. The auxiliary limitations below
also describe an endpoint-RMSF context error. The report uses only the primary
clash comparison from this follow-up.

**Lead limitation.** 175 of 556 low-RMSD pairs (31.5%) are ties, 108 of them
because neither arrangement has any clash at the swapped sites at all. 37.2% of
individual structures have zero clashes there. The clash readout is coarse:
it assigns a direction to 381 of 556 pairs, while the remaining pairs receive
half credit. This limits the resolution of the endpoint.

## Coverage and verification

| Check | Expected | Observed |
|---|---|---|
| Endpoint–seed predictions | 5307 | 5307 |
| Unique endpoints | 1769 | 1769 |
| Swaps | 885 | 885 |
| Contact records (reduce+probe) | 5307 | 5307, 0 errors |
| Structures absent | — | 0 |
| Chain / numbering / sequence problems | — | 0 |
| Pairs failing A/B orientation | — | 0 |
| Swapped sites missing side-chain heavy atoms | — | 0 |
| Pairs excluded from the clash endpoint | — | 0 |

`verify_predictions.py` from the earlier run reproduces 5307/5307 and 885/885.
`verify_sidechain_inputs.py` additionally confirms every structure is chain A
numbered 1..L contiguously with no insertion codes, that the modelled sequence
equals the manifest endpoint sequence, that the two sequences differ only by the
reciprocal exchange, and that both swapped sites carry their full expected
side-chain heavy-atom complement. All 20 standard residue types occur at swapped
sites, glycine included (444 site instances), which is why the glycine rule
below matters for contact selection.

Nothing was scored as zero for want of data: a pair enters the clash endpoint
only when all three matched seeds have a readable contact record for both
arrangements.

## Pinned contact setup

Built from source so the version is a commit, not a label:

| Tool | Version | Commit | Arguments |
|---|---|---|---|
| reduce | 4.17.261012 | `6749e64` (v4.17) | `-NOFLIP -Quiet` |
| probe | 2.26.021123 | `d561a5a` (02.26) | `-unformated -condense -self all -mc -het` |

Hydrogens are added and rotatable OH/SH/NH3 groups optimised by reduce.
Asn/Gln/His heavy-atom flips are **disabled** per spec, and predicted heavy-atom
coordinates are untouched. Binary checksums are in `figures/provenance.json`.

### Counting rules, fixed before any association was inspected

These are not cosmetic. Getting any one wrong changes the answer:

- **Unique unordered atom pairs, not dots.** Probe emits every pair in both
  directions; they collapse to one.
- **A pair's overlap is the deepest record's** `-(gap)`, where probe's field 7
  is `distance − radii_sum`. Validated against coordinates to three decimals
  with probe's explicit-hydrogen radii (C 1.75, H 1.22).
- **Serious clash = overlap > 0.4 Å, excluding donor/acceptor pairs.** Probe
  re-reports the same pair under several classes, so a single record's class
  cannot be used alone. In a representative structure, 17 pairs exceed 0.4 Å and
  **12 of them are hydrogen bonds** — counting naively overstates clashes 3.4×.
  Probe prints gaps to three decimals, so the cutoff is effectively ≥ 0.401 Å.
- **Selection.** Keep a clash when at least one partner is a side-chain atom or
  attached hydrogen at either exchanged site and the other is in a different
  residue. CA and HA are backbone, so **glycine contributes no side-chain
  atoms**. A clash between the two exchanged side chains is counted once.
- **Contrast.** `C(B,s) − C(A,s)`, median of three matched seeds; positive
  favours A. Equal counts are a tie, scored ½; an absent atom is missing data.

A stricter reading of "non-donor/acceptor" — additionally dropping pairs where
both partners are N/O/S — is carried as a prespecified sensitivity and changes
nothing (50.09% vs 50.00%).

## Backbone similarity, and why the direct measure was needed

The spec insists on separating two quantities, and the data justify it. The
parent-relative difference `patchRMSD(A,parent) − patchRMSD(B,parent)` is near
zero whenever A and B are *equally* far from the parent, including when they are
displaced in opposite directions. The direct A–B patch RMSD, computed after
fitting each to the parent on the shared non-patch core with no refit on the
patch, compares the positions occupied in the predicted structures.

**118 pairs have |parent-relative difference| ≤ 0.5 Å but direct A–B RMSD
> 0.5 Å.** The two positional quantities therefore answer different questions.
The earlier report's descriptive 443-pair subset used a third measure:
alignment-free changes in internal distances from swapped sites to patch
residues, split at its median of 0.1724 Å. That subset is distinct from the
556-pair direct-RMSD subset here, and neither cutoff should be substituted for
the other.

| Quantity | Median |
|---|---|
| Direct A–B patch Cα RMSD | 0.331 Å |
| Same-variant seed-to-seed patch RMSD, identical ruler (A / B) | 0.094 / 0.103 Å |
| \|Parent-relative patch difference\| | 0.133 Å |

The ratio of these cohort medians is approximately 3.3. It describes modeled
between-variant change relative to seed scatter and does not establish the
accuracy of either variant's predicted structure or resolve every pair.

Subset sizes: ≤0.5 Å **556** pairs / 20 parents / 8 families; ≤0.25 Å 330; ≤1.0 Å
661; all three seeds ≤0.5 Å 513; parent-like 298 (13 parents, 7 families).

## AF2 seed RMSF

Computed after the same core alignment, per endpoint and residue, A and B
separately — pooling them would mix the swap effect with seed variation.
Labelled **AF2 seed RMSF (Å)**: it describes prediction spread over three seeds
and is **not** thermal flexibility, which would need an equilibrated, replicated
dynamics study or an experimental measurement.

| | Median |
|---|---|
| Patch, A endpoints | 0.048 Å |
| Patch, B endpoints | 0.051 Å |
| Exchanged sites (n=3539) | 0.056 Å |
| Whole chain | 0.043 Å |

χ1 across seeds, within endpoint, circular differences: 15,818 residues scored,
median circular spread **0.33°**, with 4.7% above 30°. These saved quantities
describe repeatability across three predictions, not validated native rotamers
or absence of uncertainty in tied contact counts. The endpoint-context issue
below limits these auxiliary summaries. Atoms and seeds used are recorded in
`results/endpoint_rmsf.csv`.

## Primary endpoint

Clash contrast against measured stability, credit 1 / 0 / ½, averaged within
parent, then parents within family, then families equally; 95% percentile
interval from 10,000 intact-family bootstrap draws, seed 137.

| Subset | n | Family-balanced | 95% CI | Ties (zero–zero) | Informative | Non-tie |
|---|---|---|---|---|---|---|
| **≤0.5 Å (primary)** | 556 | **50.00%** | [42.78, 57.73] | 175 (108) | 381 | 54.9% |
| ≤0.25 Å | 330 | 45.78% | [30.14, 57.38] | 117 | 213 | 54.9% |
| ≤1.0 Å | 661 | 51.55% | [45.07, 58.50] | 191 | 470 | 54.0% |
| All seeds ≤0.5 Å | 513 | 51.47% | [44.92, 58.81] | 168 | 345 | 55.4% |
| Parent-like scaffold | 298 | 49.56% | [42.22, 56.91] | 112 | 186 | 51.6% |
| Full cohort | 885 | 52.47% | [47.06, 58.30] | 226 (126) | 659 | 53.3% |
| Complementary >0.5 Å | 329 | 57.92% | [49.89, 65.96] | 51 | 278 | 51.1% |
| Primary, 7BPM excluded | 545 | 51.95% | [44.68, 59.63] | 175 | 370 | 55.4% |
| Seed-consistent sign | 315 | 50.72% | [39.98, 62.22] | 0 | 315 | 56.8% |

All eight families contribute to the primary subset. Per-family concordance runs
2MYX 67.6% (n=71) → 2MKX 36.4% (n=11) with no coherent direction, and
leave-one-family-out stays in 47.5–52.0%. Figure 2, left panel.

**7BPM separately**: only 11 of its 209 pairs reach the ≤0.5 Å subset. This
parent has an MSA depth of three, but the analysis does not isolate MSA depth
as the cause of its predicted displacements. Those 11 give 36.4%, but with
one parent in one family the family bootstrap is degenerate (CI collapses to the
point estimate). That interval cannot quantify across-family uncertainty and
should not be interpreted as precision.

## Secondary endpoints

| Comparison (primary subset) | Family-balanced | 95% CI | Verdict |
|---|---|---|---|
| Clashes vs **frozen preference** | 55.43% | [50.12, 60.69] | excludes 50% |
| Clashes vs measured, frozen **correct** | 53.90% | [47.43, 61.06] | includes |
| Clashes vs measured, frozen **incorrect** | 44.12% | [26.76, 59.97] | includes |
| Archived **hydrogen-bond proxy** vs measured | 55.37% | [51.50, 59.18] | defective donor deduplication; see below |
| Strict clash definition vs measured | 50.09% | [43.14, 57.39] | includes |

The lower-clash arrangement agrees with frozen preference slightly more often
than 50% under this weighting. Its lower interval bound is only 0.12 percentage
points above 50%, and the interval is pointwise and unadjusted. This association
between two model-derived quantities does not establish why ProteinMPNN prefers
an arrangement. The separate measured-stability interval remains unresolved.

The archived hydrogen-bond proxy is heavily tied: 329 of 556 pairs tie, leaving
227 non-ties with 63.4% pair-weighted concordance. Numerical reproduction of
those counts does not validate the intended chemical measurement. It is
excluded from the report's scientific interpretation pending correction.

## ProteinMPNN's ranking errors

Of the **262** swaps frozen ProteinMPNN ranked incorrectly, **142** enter the
≤0.5 Å subset and **99** remain informative after ties (43 tie).

- **46** favour the experimental winner
- **53** favour ProteinMPNN's choice

In this subset the measured and frozen directions are opposites, so this is one
comparison with two readings. The weighted concordance on this error subset is
44.12% (95% interval 26.76–59.97%), leaving its association with measured
stability unresolved. By family (figure 2, right panel) the raw-count split is
2LVN 20/16, 1E0L 8/8, 1LP1 7/7, 2JVD 3/10, 1K1V 1/7, 2MYX 5/2, 2MKX 0/3,
2RU9 2/0 — the two families leaning toward ProteinMPNN's choice (2JVD, 1K1V)
contribute 17 of the 53.

## Contact prevalence

Mean **3.30** serious clashes per structure at the swapped sites, median 1,
max 39; 37.2% of structures have none. 126 of 885 pairs are zero–zero across all
seeds. 117 pairs reverse the sign of the clash contrast across seeds.

## Validation before scoring

`scripts/test_sidechain_fit.py` — 60 assertions, all passing — covers the
invariants the spec names and the parsing rules that fail silently:

- A/B exchange reverses the signed contrast and the parent-relative difference,
  and leaves the direct RMSD unchanged.
- A common rigid transform leaves direct RMSD, parent-relative RMSD, core-fit
  residual and seed RMSF unchanged (≤1e−7); Kabsch returns det +1.
- Identical coordinate copies give zero RMSD, zero RMSF and zero contrast.
- Both-direction probe records collapse to one pair; a pair with an hb record is
  excluded from clashes; the 0.4 Å cutoff is strict; intra-residue contacts drop.
- Equal counts are a tie earning ½; no seeds means `None`, never 0.
- Glycine has no side chain; CA/HA are backbone; χ1 is absent for Gly/Ala and
  for a missing gamma atom; circular statistics wrap correctly.

## Deliverables

The archived measurements and figures below are preserved. Figure 2's original
title “no family-level signal” should be read as an unresolved association, not
evidence of absence.

```
results/per_pair.csv        885 pairs: RMSDs, AF2 seed RMSF, signed contrasts,
                            assay and frozen preferences, ties, coverage
results/per_seed.csv        2655 pair-seed rows: per-seed geometry and counts
results/endpoint_rmsf.csv   1769 endpoints: per-residue seed RMSF, chi1 spread,
                            atoms and seeds used
results/sidechain_fit.json  every endpoint, subset and per-family block
results/verification.json   step-1 input verification
figures/figure1_*.png       RMSD vs clash advantage, ties and 0.5 A threshold
figures/figure2_*.png       family agreement with denominators; error subset
figures/overlay_*.png/.pdb  two matched overlays, agreement and disagreement
figures/provenance.json     tool versions, commits, binary and input checksums
```

Overlays were selected by smallest pair ID among non-tied, seed-direction-
consistent, low-RMSD pairs in each category; neither category was empty.
Agreement `01c27af0…` (2LVN, parent 4G3O, RMSD 0.373 Å, contrast −4, measured
−0.67). Disagreement `00270e11…` (2LVN, parent 2LVN, RMSD 0.228 Å, contrast −5,
measured +0.93: A has three clashes to B's one, yet A is the more stable). Both
`.pdb` files are two-model overlays fitted on the shared parent core. **Every
structure is an unrelaxed AlphaFold2 prediction, not an experimental model.**

### Not in git

The 44 MB contact cache (`contacts.jsonl`) and 5.1 MB `geometry.json` are
intermediates kept in external laboratory storage, alongside the 1.4 GB
prediction archive. Supply their local paths when reproducing the analysis. Checksums
are in `figures/provenance.json`; both regenerate from the committed scripts.

## Reproducing

The new standard-library downstream verifier independently checks all 885
CSV rows against the result JSON and the frozen test cohort, reconstructs
contrast aggregation from 2,655 pair-seed rows, and reproduces all 60 endpoint
blocks across ten subsets. It does not need the coordinate/contact archive.
From the repository root:

```bash
python Analysis/sidechain_fit/scripts/verify_published.py --check
python Analysis/sidechain_fit/scripts/test_verify_published.py
python Analysis/sidechain_fit/scripts/test_auxiliary_guards.py
```

`--write` regenerates only [saved_verification.json](results/saved_verification.json),
including input and generator checksums. The original 60 geometry/contact
assertions also pass, but do not cover the auxiliary defects described below.
The following upstream commands keep the primary clash workflow available.
Current code disables the invalid hydrogen-bond proxy by default and skips
endpoint-RMSF summaries when the endpoint has incompatible pair-patch contexts.
Skipped auxiliary data are recorded explicitly. Reproducing the historical
hydrogen-bond proxy requires `--include-legacy-hbond-proxy` on `sidechain_fit.py`,
which emits a warning. That flag reproduces the known proxy, not corrected
donor–acceptor counts.

```bash
python scripts/verify_sidechain_inputs.py --manifest <manifest> \
  --predictions <archive> --out verification.json
python scripts/extract_contacts.py --manifest <manifest> \
  --predictions <archive> --out contacts.jsonl --workers 16    # resumable
python scripts/geometry_sidechain.py --manifest <manifest> \
  --inputs <repo>/Analysis/final_report_reproducibility/inputs \
  --predictions <archive> --out geometry.json
python scripts/sidechain_fit.py --repo <repo> --manifest <manifest> \
  --geometry geometry.json --contacts contacts.jsonl \
  --verification verification.json --out sidechain_fit.json \
  --table per_pair.csv --seed-table per_seed.csv
python scripts/test_sidechain_fit.py <repo>
```

## Interpretation

Clash counts measure one aspect of steric fit **in predicted structures**. The
primary comparison and its sensitivities did not resolve concordance above 50%
with measured stability. Their intervals and substantial tie counts do not
establish that the association is absent. The analysis neither confirms nor
rules out a side-chain explanation for measured stability differences. It
leaves underpacking, solvation, backbone strain and other contributions untested.
No target-binding endpoint was measured.

## Auxiliary implementation limitations identified in the audit

These limitations do not change the verified primary clash statistic. They
prevent interpreting two auxiliary outputs as their intended measurements:

1. **Hydrogen-bond donor deduplication.** `select_hbonds()` replaces any hydrogen
   name with `H*` within its residue, rather than identifying its bonded heavy
   donor atom. Distinct donors can therefore collapse. For example, ARG HH11
   and HH21 are attached to NH1 and NH2, respectively, but their contacts to the
   same OD1 acceptor are counted once. The saved 55.37% result reproduces this
   proxy, not a validated donor–acceptor heavy-atom count. Its dataset-level
   effect cannot be recovered from aggregate counts alone. Correction and
   regeneration require the original contact records.
2. **Endpoint RMSF context.** One endpoint is shared by two pairs with different
   patches. `geometry_sidechain.py` uses the first patch and its alignment core
   for the endpoint summary in both contexts. Pair
   `e77831d77f3d581beb6a6ff2d4aac41647d08e8cb14aea5c13b779095946b380`
   consequently has one missing A-side exchanged-site RMSF and mismatched
   endpoint-context summaries. These quantities need a per-pair context or an
   explicitly compatible alignment before reuse. Direct per-pair RMSDs and
   clash counts are computed separately and are unaffected by this issue.

The current code prevents silent reuse: direct calls to the hydrogen-bond
proxy require explicit legacy opt-in and warn, while ambiguous endpoint-patch
RMSF contexts are skipped with an exclusion record and warning. The primary
clash calculation remains available. These guards do not retroactively alter
the saved measurements. The [verification record](results/saved_verification.json)
records these limits and guard-code checksums alongside the reproducible statistics.
Upstream coordinates and
contacts were not regenerated in the audit because the required archives are
not committed. Saved input-coverage checks are historical evidence, not newly
executed coordinate-level validation.
