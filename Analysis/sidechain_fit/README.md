# Side-chain fit on similar backbones — executed results

Executes [`Supplemental/proposed_followups/Side_Chain_Fit_on_Similar_Backbones.md`](../../Supplemental/proposed_followups/Side_Chain_Fit_on_Similar_Backbones.md)
on all 885 held-out swaps, reusing the archived AlphaFold2 predictions from the
[885-swap run](../af2_swap_run/README.md). No new folding or MD.

Branched from `3541b30b7061be135262d9e945dcb81d31f28f07`.

## Headline

**No.** Among swaps whose predicted local backbones stay similar, the
experimentally more stable arrangement does **not** have fewer serious steric
clashes at the exchanged sites. Family-balanced concordance is **50.00%**,
95% CI **[42.78, 57.73]** on 556 pairs — chance, to two decimal places.

The result is flat across every prespecified variation: 0.25 Å (45.78%), 1.0 Å
(51.55%), all-three-seeds (51.47%), parent-like scaffold (49.56%), full cohort
(52.47%), the complementary high-RMSD subset (57.92%), 7BPM excluded (51.95%),
and the seed-consistent subset (50.72%). Every interval includes 50%.

Two secondary findings do separate from chance and are reported with their
caveats below: frozen ProteinMPNN weakly prefers the lower-clash arrangement
(55.43%, CI [50.12, 60.69]) even though clashes do not track stability, and the
exploratory hydrogen-bond count reaches 55.37% (CI [51.50, 59.18]).

**Lead limitation.** 175 of 556 low-RMSD pairs (31.5%) are ties, 108 of them
because neither arrangement has any clash at the swapped sites at all. 37.2% of
individual structures have zero clashes there. The clash readout is coarse:
it resolves a direction for 381 of 556 pairs and says nothing about the rest.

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
below is load-bearing.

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
patch, tests whether they actually occupy the same positions.

**118 pairs have |parent-relative difference| ≤ 0.5 Å but direct A–B RMSD
> 0.5 Å** — they look similar by the earlier run's measure and are not.

| Quantity | Median |
|---|---|
| Direct A–B patch Cα RMSD | 0.331 Å |
| Same-variant seed-to-seed patch RMSD, identical ruler (A / B) | 0.094 / 0.103 Å |
| \|Parent-relative patch difference\| | 0.133 Å |

The A–B difference is ~3.3× the same-variant seed scatter on the same ruler, so
the backbone distinction being tested is resolvable.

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
median circular spread **0.33°**, only 4.7% above 30°. Side-chain placement is
near-identical across seeds, so the ties below are genuine ties rather than
noise. Atoms and seeds used are recorded per endpoint in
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

**7BPM separately**: only 11 of its 209 pairs reach the ≤0.5 Å subset, because
its depth-3 MSA produces large A–B displacements. Those 11 give 36.4%, but with
one parent in one family the family bootstrap is degenerate (CI collapses to the
point estimate) and the number carries no uncertainty — it is reported for
completeness, not as an estimate.

## Secondary endpoints

| Comparison (primary subset) | Family-balanced | 95% CI | Verdict |
|---|---|---|---|
| Clashes vs **frozen preference** | 55.43% | [50.12, 60.69] | excludes 50% |
| Clashes vs measured, frozen **correct** | 53.90% | [47.43, 61.06] | includes |
| Clashes vs measured, frozen **incorrect** | 44.12% | [26.76, 59.97] | includes |
| **Hydrogen bonds** vs measured (exploratory) | 55.37% | [51.50, 59.18] | excludes 50% |
| Strict clash definition vs measured | 50.09% | [43.14, 57.39] | includes |

Frozen ProteinMPNN prefers the lower-clash arrangement slightly more often than
chance while clashes themselves carry no stability signal. That is the same
pattern the [AF2 run's cross-tabulation](../af2_swap_run/README.md) found for
backbone displacement: frozen's preference tracks structural features of the
prediction that are not stability. The lower bound is +0.12 pp, so this is weak.

The hydrogen-bond endpoint is exploratory and heavily tied — 329 of 556 pairs
tie, leaving 227 informative at 63.4% non-tie concordance. More modelled bonds
can accompany desolvation costs, and a clash-free site can still pack poorly, so
this is a lead rather than a result.

## ProteinMPNN's ranking errors

Of the **262** swaps frozen ProteinMPNN ranked incorrectly, **142** enter the
≤0.5 Å subset and **99** remain informative after ties (43 tie).

- **46** favour the experimental winner
- **53** favour ProteinMPNN's choice

In this subset the measured and frozen directions are opposites, so this is one
comparison with two readings. Clashes do not explain the errors: they land
marginally on the wrong side. By family (figure 2, right panel) the split is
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
intermediates kept on lab storage at
`/home/kirti/af2_swap_run/outputs/sidechain` on MAIL-10, alongside the 1.4 GB
prediction archive at `/home/kirti/af2_swap_run/outputs/predictions`. Checksums
are in `figures/provenance.json`; both regenerate from the committed scripts.

## Reproducing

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

Clash counts are one measure of steric fit **in predicted structures**. Within
this cohort the measure is reproducible — seed RMSF ~0.05 Å, χ1 spread ~0.3° —
so the ties are real ties and not noise, and the A–B backbone difference being
conditioned on is itself well above seed scatter. On that basis the run resolves
the clash endpoint and finds no association with measured folding stability, at
the prespecified cutoff or any variation of it.

This does not establish that AlphaFold recovered native rotamers, and it does not
explain why ProteinMPNN chose an arrangement. Failure to resolve the clash
endpoint leaves other mechanisms open, including underpacking, solvation and
backbone strain that a 0.4 Å overlap count cannot see. The weak frozen-preference
and hydrogen-bond associations are the only threads that separated from chance
here, and both are reported with intervals whose lower bounds sit close to 50%.
No target-binding endpoint was measured, so the application motivation in the
spec remains a hypothesis.
