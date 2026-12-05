# Proposed AlphaFold2 follow-up — not executed in the final report

Unexecuted proposal. No variant-specific AlphaFold results from this plan are part of the final report. Its application motivation is a hypothesis, not a demonstrated binding, function, or design outcome.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

ProteinMPNN benchmark and proposed AlphaFold2 structural analysis

## Biological motivation and scope

A protein therapeutic must present its binding residues in a geometry its target recognizes. Once a binding scaffold has been identified, a design team may want to stabilize it while retaining that geometry. Exchanging two amino acids offers a controlled design choice: composition stays fixed while each residue encounters a different local environment.

Our testable question is narrower. Given two arrangements on one reference backbone, how often does a scorer prefer the experimentally more stable variant? The assay measures folding stability for whole protein variants. The patch defines which residues the scorer reads. The benchmark lacks a measured target-binding endpoint; even a conserved backbone can present different side-chain contacts.

## What the completed benchmark establishes

Across 885 held-out swaps from 20 proteins in eight families, frozen ProteinMPNN achieved 74.6% family-balanced ranking accuracy, whole-chain mean 75.1%, and patch mean 75.6%. Local pooling showed no clear ranking advantage. The paired interval on the poster applies to validation-selected attention versus frozen. It cannot be used as the interval for patch mean versus frozen.

Whole-chain and patch mean used the same pretrained residue features. Their comparison tests whether focusing the readout around a swap improves ranking. It leaves open whether the variants themselves adopt different local geometries. The team presentation records the completed benchmark and its limitations.

## What the AlphaFold2 run will test

Primary question. Do fixed-backbone ProteinMPNN ranking errors occur more often when the two variants are predicted to differ in local backbone geometry? Secondary question. On the same pairs, does patch mean improve on whole-chain mean when the predicted local change is larger? A structural difference is unsigned. Use experimental folding stability to determine the winning arrangement.

### 1. Freeze the full 885-swap test manifest

Use all 885 held-out swaps from the corrected swap-only split, covering 20 proteins and eight families. Freeze the original pair IDs and cached scoring predictions before inference. Confirm 885 distinct pair IDs and preserve each original family and parent assignment. Retain all pairs in the manifest, including mapping failures, so coverage can be reported against the full test set.

Record family, parent, pair ID, reference structure and chain, both complete variant sequences, swapped positions, assay units and sign convention. Map assay positions to reference coordinates by sequence alignment. Verify the two sequences differ only by the reciprocal exchange, and that each swapped position maps uniquely. Record mapping failures and exclusions. Use archived pairwise model scores in the original A/B orientation and confirm which sign denotes an A win.

### 2. Predict A and B with matched settings

Use [ColabFold](https://www.nature.com/articles/s41592-022-01488-1) with one pinned AlphaFold2 monomer pTM checkpoint, three recycles, templates off, dropout off, and unrelaxed output. Build one alignment of homologs per parent. For each variant, substitute its sequence as the query row and keep the other aligned rows, order, and depth fixed. Run the same settings and seeds (0, 1, 2) for both variants. Archive the ColabFold version, weight identifier, alignment source, exact command, seeds and GPU model. Match predictions by checkpoint and seed.

Count unique sequence–alignment combinations before launching. The full run has at most 5,310 variant predictions before reuse (885 swaps × 2 arrangements × 3 seeds). Benchmark one short and one long parent to estimate GPU time and memory, then run all remaining inputs using the same settings. Cache predictions by sequence, alignment, checkpoint, settings and seed. Resume missing jobs after interruption and record unresolved failures against the original pair IDs.

### 3. Measure backbone change and prediction variability

Local change (primary). Use the original patch definition on the reference backbone. For each swapped site and each of its original patch neighbors, measure the Cα–Cα distance in A and B. Deduplicate unordered pairs and omit self-distances. Compute the root-mean-square of the A–B distance changes in ångströms, then take the median over matched seeds. Fixed reference contacts give A and B the same ruler, and internal distances avoid dependence on superposition.

Scaffold change (secondary). Align each predicted variant to the reference using corresponding Cα atoms outside the patch. Report the core RMSD and patch RMSD after that same alignment. Flag cases with fewer than three noncollinear core atoms or ambiguous mapping. Report patch pLDDT alongside the metrics as confidence in predicted coordinates. A low RMSD supports similarity of the modeled backbone only.

Noise control. Apply the local metric to different-seed predictions of the same variant. For each swap, report both the A–B change and the median within-variant change pooled across A and B. If all seed repeats are identical under the chosen settings, say so: those repeats give no independent estimate of prediction uncertainty. [McBride and colleagues](https://pubmed.ncbi.nlm.nih.gov/38072605/) provide precedent for examining localized deformation across closely related sequences.

### 4. Join structural measurements to the stability benchmark

Report attempted and fully modeled pairs out of 885, including counts by family and parent. Require predictions for both arrangements in all three matched seeds for the primary AlphaFold comparison. Recompute frozen, whole-chain mean, and patch-mean accuracy on those exact pairs using the original decoding-order aggregation, training-seed aggregation, tie handling and protein-then-family weighting. Show the original full-test scores alongside the paired analysis to make any effect of missing predictions visible.

For a simple primary contrast, split pairs at the pooled median predicted local change, computed without labels. Put exact ties in the lower group. Report frozen ranking error in each group and the higher-minus-lower difference. Compute each group’s error with equal protein weighting within family, then compare within families represented in both groups and average those contrasts equally. Report denominators and excluded families. Show continuous values as well; the median is a display threshold, not a biological cutoff.

For patch consistency, count patch-only wins and whole-chain-only wins on the same swaps, then report the paired accuracy difference overall and in each structural group. Resample held-out families as blocks for exploratory 95% intervals and report leave-one-family-out sensitivity. With at most eight families, emphasize effect sizes and counts. Sparse coverage, a contrast driven by one family, or predicted changes comparable to repeat variability all warrant a limited interpretation.

## What goes into the final report

Methods and run log. Report attempted and completed pairs, unique predictions, coverage by family, excluded IDs and reasons, actual compute time, software and settings. Save the manifest, alignment files, predictions, per-pair metrics and analysis script. Record failed or partial runs as attempts.

Figure 1. Plot each swap’s between-variant local change against its within-variant repeat variability, in ångströms. Add an equality line and distinguish correct versus incorrect frozen rankings. Figure 2. Show frozen error and the paired patch-minus-whole-chain accuracy difference by structural group, with family counts and intervals.

Interpretation. If frozen ranking errors increase with predicted local change above repeat variability, the result supports investigating sensitivity to the fixed-backbone assumption. If there is little separation, report that the run did not resolve an association at this scale. Neither outcome establishes that AlphaFold recovered the variants’ true structures or that a target interaction survived.

Drug-design follow-up. Select a protein binder with a known target complex, test candidate swaps from both model-agreement and disagreement groups, and measure folding stability and target affinity for the same variants. This would directly test whether selecting a more stable arrangement can preserve binding.

Status at drafting. ProteinMPNN benchmark results are available. AlphaFold2 inference on all 885 held-out test swaps is planned. Report actual coverage, runtime and structural results after execution.
