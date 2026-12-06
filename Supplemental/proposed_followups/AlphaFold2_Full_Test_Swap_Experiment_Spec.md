# AlphaFold2 full-test follow-up — original proposal

This document preserves the original proposal and its prospective wording. Variant-specific inference and the reported geometry analyses have since been completed for all 885 swaps and are included in the final report. The [executed-run record](../../Analysis/af2_swap_run/README.md) identifies completed endpoints, sensitivities, and remaining analyses. An AlphaFold-feature stability head remains untrained. The application motivation is a hypothesis, not a demonstrated binding, function, or design outcome.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

ProteinMPNN benchmark and proposed AlphaFold2 structural analysis

## Biological motivation and scope

A protein therapeutic must present its binding residues in a geometry its target recognizes. Once a binding scaffold has been identified, a design team may want to stabilize it while retaining that geometry. Exchanging two amino acids offers a controlled design choice: composition stays fixed while each residue encounters a different local environment.

Our testable question is narrower. Given two arrangements on one reference backbone, how often does a scorer prefer the experimentally more stable variant? The assay measures folding stability for whole protein variants. The patch defines which residues the scorer reads. The benchmark lacks a measured target-binding endpoint; even a conserved backbone can present different side-chain contacts.

## What the completed benchmark establishes

Across 885 held-out swaps from 20 proteins in eight families, frozen ProteinMPNN achieved 74.6% family-balanced ranking accuracy, whole-chain mean 75.1%, and patch mean 75.6%. Local pooling showed no clear ranking advantage. The paired interval on the poster applies to validation-selected attention versus frozen. It cannot be used as the interval for patch mean versus frozen.

Whole-chain and patch mean used the same pretrained residue features. Their comparison tests whether focusing the readout around a swap improves ranking. It leaves open whether the variants themselves adopt different local geometries. The team presentation records the completed benchmark and its limitations.

## What the AlphaFold2 run will test

Primary question. On a shared parent backbone, does frozen ProteinMPNN prefer the arrangement whose predicted backbone stays closer to the parent around the two swapped sites? The parent is the exact structure supplied to ProteinMPNN for both arrangements. Either endpoint can be a mutant of that parent.

Secondary questions. Is agreement with the parent geometry also present when the experimentally more stable arrangement loses the ProteinMPNN comparison? Do ranking errors become more frequent as the predicted A–B structural difference increases? Does patch mean improve on whole-chain mean on those same pairs?

### 1. Freeze the full 885-swap test manifest

Use all 885 held-out swaps from the corrected swap-only split, covering 20 proteins and eight families. Freeze the original pair IDs and cached scoring predictions before inference. Confirm 885 distinct pair IDs and preserve each original family and parent assignment. Retain all pairs in the manifest, including mapping failures, so coverage can be reported against the full test set.

Record family, parent, pair ID, reference structure and chain, both complete variant sequences, swapped positions, assay units and sign convention. Map assay positions to reference coordinates by sequence alignment. Verify the two sequences differ only by the reciprocal exchange, and that each swapped position maps uniquely. Record mapping failures and exclusions. Use archived pairwise model scores in the original A/B orientation and confirm which sign denotes an A win.

### 2. Predict A and B with matched settings

Use [ColabFold](https://www.nature.com/articles/s41592-022-01488-1) with one pinned AlphaFold2 monomer pTM checkpoint, three recycles, templates off, dropout off, and unrelaxed output. Build one alignment of homologs per parent. For each variant, substitute its sequence as the query row and keep the other aligned rows, order, and depth fixed. Run the same settings and seeds (0, 1, 2) for both variants. Archive the ColabFold version, weight identifier, alignment source, exact command, seeds and GPU model. Match predictions by checkpoint and seed.

Run `python Supplemental/proposed_followups/prepare_af2_swaps.py PATH_TO_NEW_DIRECTORY` from the repository root to verify and stage the input. The resulting manifest joins the 885 unique pairs to frozen scores and measured targets, verifies the parent structure checksums, and identifies 1,769 unique parent/sequence endpoints. This gives 5,307 endpoint–seed predictions with one alignment per parent. Use parents.fasta to build the 20 homolog alignments; variants.fasta is a query inventory and does not supply those alignments. The full run has at most 5,310 variant predictions before reuse (885 swaps × 2 arrangements × 3 seeds). Benchmark one short and one long parent to estimate GPU time and memory, then run all remaining inputs using the same settings. Cache predictions by sequence, alignment, checkpoint, settings and seed. Resume missing jobs after interruption and record unresolved failures against the original pair IDs.

For the production campaign, pin ColabFold 1.5.5 and model_1_ptm. The example commands below assume the staged directory is called `cohort`. Build or supply the 20 parent MSAs from a permitted alignment source and archive the database/version or service provenance. Use a fresh run directory for this configuration.

```bash
colabfold_batch --msa-only cohort/parents.fasta parent_msas
python Supplemental/proposed_followups/prepare_af2_alignments.py cohort/manifest.json parent_msas variant_msas
colabfold_batch --model-type alphafold2_ptm --model-order 1 --num-models 1 --num-recycle 3 --recycle-early-stop-tolerance 0 --random-seed 0 --num-seeds 3 variant_msas predictions
```

For the two timing checks, pass a single endpoint A3M in place of the input directory, keeping the same output directory and flags. Before declaring completion, verify one readable unrelaxed structure and confidence output for every expected endpoint and seed; a zero batch exit code alone does not establish coverage. Archive input/output checksums, including the checkpoint checksum, before analysis.

### 3. Measure backbone change and prediction variability

Between-variant change (secondary). Use the original patch definition on the reference backbone. For each swapped site and each of its original patch neighbors, measure the Cα–Cα distance in A and B. Deduplicate unordered pairs and omit self-distances. Compute the root-mean-square of the A–B distance changes in ångströms, then take the median over matched seeds. Fixed reference contacts give A and B the same ruler, and internal distances avoid dependence on superposition.

Parent-relative patch displacement (primary). Freeze the original ten patch indices on the parent. For each seed, select the same corresponding non-patch Cα atoms resolved in A, B and the parent. Fit A and B separately to the parent on this common core using a proper rigid rotation and translation. After each core fit, compute the ten-residue patch Cα RMSD against the parent in ångströms, without refitting on the patch. Record both core fit RMSDs. Exclude a pair from this endpoint if any seed lacks a uniquely mapped patch Cα or at least three noncollinear common core points in each structure. Retain its ID and reason.

For each matched seed calculate the signed difference, patch RMSD(B, parent) minus patch RMSD(A, parent). Take the median of the three paired differences. Positive means A stays closer. Store all three values and flag changes of sign across seeds. Report patch pLDDT alongside the metrics as confidence in predicted coordinates. A low RMSD supports similarity of the modeled backbone only.

Noise control. Apply the local metric to different-seed predictions of the same variant. For each swap, report both the A–B change and the median within-variant change pooled across A and B. If all seed repeats are identical under the chosen settings, say so: those repeats give no independent estimate of prediction uncertainty. [McBride and colleagues](https://pubmed.ncbi.nlm.nih.gov/38072605/) provide precedent for examining localized deformation across closely related sequences.

### 4. Join structural measurements to the stability benchmark

Report attempted and fully modeled pairs out of 885, including counts by family and parent. Require predictions for both arrangements in all three matched seeds for the primary AlphaFold comparison. Recompute frozen, whole-chain mean, and patch-mean accuracy on those exact pairs using the original decoding-order aggregation, training-seed aggregation, tie handling and protein-then-family weighting. Show the original full-test scores alongside the paired analysis to make any effect of missing predictions visible.

For the primary directional comparison, join the signed median displacement difference to the frozen canonical A-minus-B score by pair ID. Matching signs earn one point and opposite signs earn zero. Award half credit for a tie in either comparison (absolute frozen score ≤ 1e−8 or absolute displacement difference ≤ 1e−6 Å, a numerical tolerance). Report both tie counts, the number of informative pairs, and concordance among informative pairs separately. Average credit over pairs within parent, parents within family, then equally over families. Report concordance and its percentage-point difference from 50%, a 95% paired family-block bootstrap interval (10,000 draws, seed 137), per-family denominators and leave-one-family-out estimates. A predominance of ties or sign changes across seeds weakens interpretability.

For the error analysis, cross-tabulate whether the frozen-preferred arrangement is closer to the parent and whether it is experimentally more stable. Report ties separately. Show counts and family-balanced concordance in correct and incorrect rankings, including denominators for represented families. Repeat the primary comparison excluding wild-type restorations, which give one endpoint the parent sequence, and report the subset with consistent nonzero signs across all three seeds. Interpret these as sensitivity analyses. Association with predicted geometry cannot identify what caused the model preference.

For the secondary unsigned contrast, split pairs at the pooled median predicted local change, computed without labels. Put exact ties in the lower group. Report frozen ranking error in each group and the higher-minus-lower difference. Compute each group’s error with equal protein weighting within family, then compare within families represented in both groups and average those contrasts equally. Report denominators and excluded families. Show continuous values as well; the median is a display threshold, not a biological cutoff.

For patch consistency, count patch-only wins and whole-chain-only wins on the same swaps, then report the paired accuracy difference overall and in each structural group. Resample held-out families as blocks for exploratory 95% intervals and report leave-one-family-out sensitivity. With at most eight families, emphasize effect sizes and counts. Sparse coverage, a contrast driven by one family, or predicted changes comparable to repeat variability all warrant a limited interpretation.

## What goes into the final report

Methods and run log. Report attempted and completed pairs, unique predictions, coverage by family, excluded IDs and reasons, actual compute time, software and settings. Save the manifest, alignment files, predictions, per-pair metrics and analysis script. Record failed or partial runs as attempts.

Figure 1. Plot family-level directional concordance versus 50%, with counts, and show the signed displacement differences for experimentally correct and incorrect preferences. Figure 2. Plot each swap’s between-variant local change against its within-variant repeat variability, in ångströms. Add an equality line and distinguish correct versus incorrect frozen rankings. Figure 3. Show frozen error and the paired patch-minus-whole-chain accuracy difference by structural group, with family counts and intervals.

Interpretation. If frozen ranking errors increase with predicted local change above repeat variability, the result supports investigating sensitivity to the fixed-backbone assumption. If there is little separation, report that the run did not resolve an association at this scale. Neither outcome establishes that AlphaFold recovered the variants’ true structures or that a target interaction survived.

Drug-design follow-up. Select a protein binder with a known target complex, test candidate swaps from both model-agreement and disagreement groups, and measure folding stability and target affinity for the same variants. This would directly test whether selecting a more stable arrangement can preserve binding.

Status at drafting. ProteinMPNN benchmark results are available. AlphaFold2 inference on all 885 held-out test swaps is planned. Report actual coverage, runtime and structural results after execution.
