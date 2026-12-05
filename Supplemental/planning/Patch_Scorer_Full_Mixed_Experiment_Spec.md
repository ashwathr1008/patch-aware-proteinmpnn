# Archived document: Can patch-local scoring outperform frozen ProteinMPNN on held-out residue swaps?

Historical record. Statements about current status, remaining work, deadlines, and proposed methods refer to the original project stage. They are not current instructions or evidence that proposed work was completed.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

## Scope and evidence

Run the final combined-intervention experiment on the corrected original split: train with the complete 173-channel feature representation and the full audited mixed pool. Use the same 173 channels for the small mixed-pool control and every learned head and objective. The primary question is whether the patch-local mean head, trained on the full eligible mixed pool, ranks two arrangements of the same residues more accurately than frozen ProteinMPNN on held-out families. A matched whole-chain mean head measures the incremental value of reading the changed sites and their neighbors.

The pilot matched training counts. Its mixed arm used 26,408 comparisons, including 6,347 swaps, drawn from 111,900 uncertainty-screened candidates among 224,010 source comparisons on the corrected training parents. The extra rows broaden mutation supervision within those parents. They add no independent training families. Report the exact mutation mix of the expansion after structural checks. The pilot mixed whole-chain ranking head reached 76.68% versus 75.06% for swap-only whole-chain and 74.61% for frozen. The mixed-versus-swap accuracy contrast was inconclusive. A separate full-cohort regression experiment favored swap-only training for energy error. Improvement from additional data is an open question. The pilot results continue to describe the training regimes actually tested.

## Final feature choice for the 112K run

Use 173 features per residue for all 24 fits. The original 149 channels comprise the 128-dimensional decoder state and 21 one-hot indicators of the residue actually present. The engineered block adds the 21 log probabilities produced by frozen ProteinMPNN and three summaries of that distribution: the log probability of the placed residue, entropy, and the top-two margin.

In the separate family-held-out swap rerun, adding the 21 log probabilities to the three summaries yielded a paired whole-chain Spearman difference of −0.0026 (95% interval −0.0091 to +0.0038). The summaries captured most of the observed benefit on that cohort. For the final mixed-pool experiment, retain the complete engineered representation in both the 26,408-pair control and the full pool of up to 111,900 candidates. This tests whether access to additional mixed training pairs helps at fixed input features. The comparison with frozen ProteinMPNN evaluates the resulting scorer on the same held-out swaps.

## Cohorts and fit matrix

Retain the corrected train, validation and test assignments. Preserve the exact pilot validation and test pair IDs (952 and 885 resolved swaps, respectively). Evaluate all arms on identical examples. The historical test includes eight previously inspected families and supports a retrospective internal comparison.

| Training pool | Whole-chain mean | Patch-local mean |
|---|---|---|
| Existing 26,408 mixed subset | Refit under step-based validation | Fit under the same schedule |
| Full eligible mixed pool | Fit under the same schedule | Fit under the same schedule |

Run the four cells above under both ranking and regression with seeds 137, 271 and 409: 12 ranking fits and 12 regression fits. All 24 fits share the audited pools, 952 validation swaps and 885 test swaps. Refit the small arms under the common step-based schedule. The earlier swap-trained local fits remain historical context. Score frozen ProteinMPNN once as the ranking reference and use a constant zero-ΔΔG predictor as the energy reference.

## Data and patch audit before fitting

1. Regenerate the complete accepted mixed training manifest from the corrected training parents. Reproduce the pilot reconciliation of endpoint measurements, replicate handling and operational uncertainty threshold. Check label direction against the raw endpoint difference. Verify that the exact historical small mixed subset is nested inside the candidate pool.
2. For each pair, identify changed positions by comparing aligned endpoints on the parent backbone. Include every changed position and fill to ten valid same-chain positions (complete finite N, Cα, C and O coordinates and a verified sequence-to-model index mapping) by minimum Cα distance to any changed site. Break ties by model index. A single substitution gets nine neighbors and a two-site swap gets eight. Use all valid positions for chains shorter than ten. The same mask applies to both endpoints and depends only on sequence differences and parent geometry.
3. Check alignment, coordinate coverage, duplicate pair IDs, endpoint sequence overlap across partitions and component isolation. Flag zero or more than ten changed positions and unmappable sites. Apply structural exclusions identically to both learned arms. Verify exact mask membership and deterministic ordering against the original swap implementation on every available pilot swap. Preserve the exact held-out IDs, endpoint orientation and masks, including short-chain and distance-tie cases. Investigate discrepancies before comparing against historical results.
4. Publish candidate, accepted and excluded counts by pool, parent, family, mutation type and number of changed sites. Record unique endpoints, pool overlap and the mutation mix of added rows. If exclusions affect the small pool, label it as the audited subset and report its exact size. The figure 111,900 denotes label eligibility on the original split. Use the audited count for training.

## Training and comparable validation

Use frozen vanilla ProteinMPNN and eight fixed decoding orders. Supply the full b173 representation per residue: 128 decoder channels, 21 identity indicators, 21 amino-acid log probabilities, log probability of the placed residue, entropy and top-two margin. Reproduce the clean rerun’s exact channel ordering, transformations and normalization convention; fit any learned preprocessing on training data only and share it across matched heads. Verify feature parity on shared inputs under matched decoding orders. A 149-channel cache alone is insufficient: reuse verified matching channels and compute the missing output features for each endpoint and order. Assert 173 finite inputs at every valid residue and record checkpoint, extractor, preprocessing, decoding orders and cache fingerprints. Apply the same residue scorer, with whole-chain or local averaging. Match seeded initial weights, sampled pair IDs, endpoint orientations and decoding orders across heads within each pool, seed and objective. Train with one shared order per pair; average endpoint predictions across all eight orders before scoring validation or test pairs. Verify frozen decisions against the published reference.

| Pilot setting | Ranking | Regression |
|---|---|---|
| Target and loss | Signed preference; mean hinge loss with margin equal to absolute measured difference in kcal/mol divided by 1 kcal/mol and clipped to [0.1, 2] | Measured reference minus variant ΔG in kcal/mol; minimize pair-mean squared error |
| Sampling | Draw parent uniformly, then pair uniformly within parent, with replacement | Shuffle training pairs without replacement each pass |
| AdamW, batch size 64 | Learning rate 0.001, weight decay 0.0001 | Learning rate 0.001, weight decay 0.01 |

**Matched maximum updates and validation cadence.** Use a maximum of 41,300 optimizer updates per fit. Record step zero as a diagnostic only. Evaluate at updates 100, 200, 300, 400, 500, then 900 and every 400 thereafter through the cap. Use cumulative completed optimizer steps across epoch boundaries and resumes. With nominal pools an epoch has 413 or 1,749 updates. Report actual selected and stopping steps, equivalent epochs, unique pairs seen, update-indexed validation curves and elapsed time.

**Checkpointing and patience.** Initialize best values and patience references at the first eligible validation (step 100). Check for improvement before applying stopping at each scheduled validation. Retain the earlier checkpoint on exact ties. Reject nonfinite endpoints.

- Ranking: save and reset patience when family-weighted accuracy increases by more than 1e-12, or when accuracy is within 1e-12 of the incumbent and pair-weighted mean validation hinge loss is strictly lower. Stop at the first check at least 4,000 updates after the most recent reset.
- Regression: save every strictly lower pair-weighted validation MAE. Reset patience only when MAE falls by more than 0.001 kcal/mol below the MAE at the last reset, then replace that reference. Stop at the first check at least 3,200 updates after the last reset. This proposed update-based analogue preserves the pilot distinction between saving a checkpoint and resetting patience.

**Implementation gates.** Before launching the fits, implement and test mixed-mutation masks, update-indexed validation and resumable sampling. Test single substitutions, swaps, short chains, missing atoms, indexing and distance ties. Replay synthetic validation traces for both objectives, including accuracy ties, small MAE improvements, initialization exclusion and cap boundaries. Compare uninterrupted and interrupted/resumed short runs across a validation boundary and mid-pass: verify pair/order schedule hashes, optimizer step, checkpoint choice and predictions. Persist RNG, sampler permutation or draw state and cursor, optimizer/model states, best checkpoint and patience reference. Log actual exposure by family and mutation class.

Finish all 24 fits, freeze the validation-selected checkpoint hashes and verify their completeness and input manifests before scoring the 885 test swaps. Test scores cannot select a seed, checkpoint or architecture.

## Endpoints, inference and figure

**Primary:** patch-local mean trained on the full audited pool minus frozen ProteinMPNN in held-out swap-ranking accuracy, expressed in percentage points. Score each correctly preferred endpoint as one, an incorrect preference as zero and a predicted tie within the pilot tolerance as one half. Average within parent, equally over parents within HSSP family, and equally over test families. Average seed-specific accuracies for learned heads.

**Combined intervention and attribution.** The primary contrast establishes how the full-data, 173-channel patch scorer performs against frozen ProteinMPNN. Compare full versus small within b173 to isolate the effect of expanded pool access at fixed representation and maximum update budget. Historical 149-channel scores and the separate clean-rerun feature ablation provide context. A feature-by-data interaction or an isolated feature effect on this mixed cohort requires matched 149-channel controls under the same split, pools and training schedule. Neither is a prespecified claim of this 24-fit run.

**Key secondary:** full-pool local minus full-pool whole-chain (locality effect). **Supporting:** full-pool whole-chain minus frozen, full minus small mixed pool within each head, and the difference between those two size gains (does local pooling benefit more from expansion?). The architecture-by-pool contrast is exploratory. Keep all paired differences signed and state which direction favors local pooling.

Use 10,000 paired bootstrap draws of intact corrected components, retaining their families, all models and all seeds. Report the equal-family mean and pointwise 95% interval, median family difference, and family win/tie/loss counts. An interval above zero supports a positive average primary effect conditional on these fitted models and eight components. An interval spanning zero leaves superiority unresolved. Report effect magnitudes and intervals for secondary contrasts. A negative or inconclusive outcome limits claims about this specific training strategy.

**Prespecified regression endpoint.** Compute pair-weighted test MAE as the mean absolute error across the common 885 swaps in kcal/mol within each seed, then average across the three seeds. The main contrast is full-pool local minus full-pool whole-chain MAE; a negative value favors locality. For each head report the small-to-full reduction (small MAE minus full MAE; positive favors expansion). Report each regression head’s absolute MAE and its paired difference from zero-ΔΔG MAE, plus its family-weighted ranking accuracy versus frozen using the common endpoint orientation and tie rule. Compute kcal/mol MAE only for calibrated regression predictions and the zero predictor. Report family-specific pair-weighted MAEs, counts and seed summaries. Use the same paired component bootstrap, recomputing pair-weighted MAE in every resample so larger families contribute their actual pair counts. Keep the primary ranking endpoint and main regression contrast separately labeled.

**Required family plot.** Use one row per test family, sorted by full-pool local minus frozen. Panel A shows connected points for local minus frozen and whole-chain minus frozen, with a vertical zero line and an overall row for the primary estimate and interval. Panel B shows local minus whole-chain in the same order, with seed-specific marks and their mean. Label each family with its parent and swap counts. Include a companion table of small-to-full gains for both heads. Export PDF, PNG and the exact plotting CSV. Provide absolute accuracies so baseline difficulty is visible.

## Broader family evaluation

The original-split experiment tests access to more supervision at fixed family coverage. Preserve the separate five-fold grouped cross-validation plan for assessing generalization across approximately 56 development families in 55 corrected components. Freeze folds and protocols before examining outer predictions. Keep components intact, reserve inner validation components for checkpoint selection, rebuild the eligible mixed pool from corrected training parents eligible for each fold, and score all models on the same outer-fold swaps. Each family receives out-of-fold predictions exactly once. Produce the same two-panel plot with an explicit out-of-fold label and a separate summary. Keep the eight historical families separate. Decide whether to run this broader study based on the generalization question, independently of the direction of the bounded experiment.

## Deliverables

Publish separate tables for ranking accuracy (both supervised objectives and frozen) and energy error (regression and zero). Publish split and cohort audits, mask checks, protocol and seeds, step-indexed training histories, checkpoint metadata, exposure and compute summaries, pair-level predictions, per-parent and per-family metrics, paired intervals and the family plot. Report separately whether the patch scorer beat frozen ProteinMPNN, whether locality helped at the same training size, and whether expanding the mixed pool benefited either head.

## Repository references

- [Pilot results and metric definitions](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/README.md)
- [Cohort reconciliation](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/cohort_audit.json)
- [Pilot training protocol](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/protocol.json)
- [Original split](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/family_retraining/split_summary.json)
- [Epoch-one checkpoint audit](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/training_diagnostics/README.md)
