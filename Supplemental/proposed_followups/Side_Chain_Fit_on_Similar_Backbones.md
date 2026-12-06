# Do residue swaps change local side-chain fit on a similar backbone?

**Historical specification.** The primary clash analysis has since been completed. See the [results, verification, and limits](../../Analysis/sidechain_fit/README.md) for the executed study. The proposal below retains its original definitions and future-tense wording.

## Question and decision rule

Among experimentally measured swaps whose predicted local backbones remain similar, does the more stable arrangement have fewer serious side-chain clashes near the exchanged sites? As a secondary question, does frozen ProteinMPNN prefer the arrangement with fewer clashes, including when its stability ranking is wrong?

This is a retrospective follow-up to the [885-swap AlphaFold2 run](../../Analysis/af2_swap_run/README.md). Its primary measure of fit is **steric compatibility**. Hydrogen bonding is a separate exploratory measure. Neither is a folding free energy. Keep all definitions below fixed before inspecting associations with measured stability.

## Inputs and matching

Use the [cohort manifest and corrected run results](../../Analysis/af2_swap_run/results), plus the MAIL lab archive of unrelaxed, all-atom PDBs and confidence files. Git contains the summaries. Atom-level contact analysis requires the archived structures. Reuse the 5,307 predictions for 1,769 endpoints (three seeds each), the original two swapped sites and ten-residue patch, parent PDBs, experimental A-minus-B labels, frozen A-minus-B scores, family and parent IDs. Run the existing coverage verifier. Match endpoint, seed, chain, sequence and residue mapping before measuring. Preserve original pair orientation. Record missing atoms and exclusions per metric. No new folding or MD is required.

## 1. Measure whether the two backbones stay similar

For each matched seed, use the existing [Kabsch implementation](../../Analysis/af2_swap_run/scripts/analyze_swaps.py) to fit A and B separately onto the same parent using corresponding non-patch Cα atoms. Use proper rotations and identical core indices. On those transformed coordinates, calculate **direct A–B Cα RMSD** over the original ten patch positions, without a second fit. Also calculate it over the two swap sites and record the two parent-relative patch RMSDs and core-fit residuals.

A difference between the two parent-relative RMSDs near zero only means that A and B are equally far from the parent. They can move in opposite directions. The direct A–B RMSD tests whether they occupy similar positions. Carry forward both questions separately.

Use median matched-seed patch RMSD ≤ **0.5 Å** to define the primary similar-backbone subset. This is a proposed operational cutoff. Show results across the continuous RMSD range and repeat at 0.25 and 1.0 Å, and with all three seeds individually ≤0.5 Å. Report subgroup sizes, numbers of parents and families, and same-variant seed-to-seed patch RMSDs using the identical ruler. As a sensitivity for an explicitly parent-like scaffold, additionally require that each variant’s median patch RMSD to the parent is ≤0.5 Å.

## 2. Use RMSF to quantify model repeatability

After the same core alignment, for each endpoint and each residue compute Cα RMSF over its three predictions: take the square root of the mean squared distance of the three coordinates from their centroid. Compute A and B separately. Pooling them would mix the swap effect with variation across seeds. Report site-specific RMSF for the exchanged positions, the median across the patch, patch pLDDT, and seed-specific contact results. Mark the atoms and seeds used in every RMSF calculation.

If side-chain placement varies, inspect within-endpoint χ1 angles across seeds for residues with a defined χ1, using circular angle differences. Optional side-chain heavy-atom RMSF is meaningful **within the same endpoint** with fixed atom identities and symmetry-aware matching. Avoid whole-side-chain A–B RMSD at a swapped position: e.g., Leu in A and Val in B have different atom sets. A chemically meaningful contact can still be compared across the pair.

Label the three-seed quantity **AF2 seed RMSF (Å)**. It describes prediction spread. Thermal flexibility would require a separately designed, equilibrated and replicated dynamics study or an appropriate experimental measurement. Three predictions provide only a limited estimate of structural uncertainty.

## 3. Quantify local fit in each variant

**Primary measurement — serious steric clashes.** Use the same pinned local Reduce/Probe or MolProbity implementation, hydrogen placement, protonation convention, and flip settings for all endpoints. Preserve predicted heavy-atom positions for the primary comparison; disable optional Asn/Gln/His heavy-atom flips and record how hydrogen optimization was performed. Use Probe’s serious-clash classification (non-donor/acceptor overlaps greater than 0.4 Å). Count unique unordered atom pairs, not contact dots. Keep a clash if at least one partner is a side-chain atom, or its attached hydrogen, at either exchanged site and the other belongs to a different residue anywhere in the chain. Respect Probe’s covalent exclusions; count a contact between the two exchanged side chains once. Score both sites together to preserve amino-acid composition. Treat glycine as having no side-chain heavy atoms or attached side-chain hydrogens. Preserve a true zero; mark missing required coordinates separately. No superposition is needed to count contacts within a structure. [MolProbity method](https://pmc.ncbi.nlm.nih.gov/articles/PMC2803126/)

For seed s calculate **C(B,s) − C(A,s)** and take the median of the three matched-seed differences. Positive favors A (fewer clashes). Retain the atom/residue identities, overlap depths, per-site counts and all three seed contrasts. Summarize zero–zero comparisons, other median ties, and reversals across seeds. If clashes are rare, report the limited coverage and precision of this readout.

**Exploratory measurement — hydrogen bonds.** From the same prepared structures, count distinct Probe-classified side-chain-to-environment hydrogen bonds involving either swapped side chain, deduplicated by donor–acceptor heavy-atom pair. Positive A-minus-B means more modeled hydrogen bonds in A. Record the partner, donor, acceptor, distance and angle where available. Inspect a lost contact alongside any replacement contact. Report this endpoint separately. More bonds can accompany desolvation costs, and a clash-free site can still pack poorly.

## 4. Test the hypothesis against the assay

- **Primary endpoint.** In the similar-backbone subset, compare the sign of the median clash advantage with the sign of measured G(A) − G(B). Score agreement as 1, disagreement as 0 and a predicted tie as ½. Average within parent, then equally over represented parents within family, then equally over represented families. Report the percentage-point difference from 50%, a 95% percentile interval from 10,000 intact-family bootstrap draws (seed 137), leave-one-family-out estimates, raw counts, fraction tied, and non-tie concordance with its denominator. State how many of the eight families contribute. Sparse family coverage limits interval interpretation.
- **Secondary endpoints.** Apply the same comparison to frozen ProteinMPNN preference, both overall and stratified by experimentally correct versus incorrect frozen rankings. In the error subset the measured and frozen directions are opposites: agreement with one on a non-tie necessarily means disagreement with the other. Treat this as one comparison with two interpretations. Repeat descriptively for hydrogen bonds, and for pairs where the three clash contrasts have the same nonzero sign. Report each subset’s own denominators.
- **Controls.** Show the full cohort and the complementary higher-RMSD subset using the same contact definition. Stratify by parent/family and inspect the shallow-MSA parent 7BPM separately. Record seed RMSF and confidence alongside effects. Check the invariants before scoring: exchanging A/B reverses signed contrasts and preserves unsigned RMSD; a common rigid transform leaves all metrics unchanged; identical coordinate copies give zero RMSD, RMSF and contact differences.
- **Interpretation.** Reproducible contact changes with small backbone RMSD support a structural observation in these AF2 models. Concordance with measured stability would further support an association with folding stability. Neither establishes causation, native rotamers, binding affinity, or why ProteinMPNN chose an arrangement. Failure to resolve the clash endpoint leaves other mechanisms, including underpacking and solvation, open.

## Deliverables

1. Per-seed and per-pair tables keyed to the original manifest, including RMSD, seed RMSF, signed contact differences, assay and frozen preferences, coverage and exclusion reasons. Archive software versions, settings and input checksums.
2. A plot of backbone RMSD versus clash advantage oriented toward the experimentally more stable variant. Show tied counts at zero and the predefined RMSD threshold. Add family-level agreement with denominators for the low-RMSD subset and for incorrectly ranked swaps.
3. Two matched structural overlays with both swapped sites and contact partners labeled. Select one agreement and one disagreement by the smallest pair ID among non-tied, seed-direction-consistent low-RMSD pairs in each category. If a category is empty, report it. Label all structures as predictions.
