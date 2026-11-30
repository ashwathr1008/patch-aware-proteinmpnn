# Can patch-local scoring outperform frozen ProteinMPNN on held-out residue swaps?

## Scope and evidence

Run one bounded maximum-data experiment on the corrected original split. The primary question is whether the patch-local mean head, trained on the full eligible mixed pool, ranks two arrangements of the same residues more accurately than frozen ProteinMPNN on held-out families. A matched whole-chain mean head measures the incremental value of reading the changed sites and their neighbors.

The pilot matched training counts. Its mixed arm used 26,408 comparisons, including 6,347 swaps, drawn from 111,900 uncertainty-screened candidates among 224,010 source comparisons on the original training parents. The extra rows broaden mutation supervision within those parents. They add no independent training families. Report the exact mutation mix of the expansion after structural checks. The pilot mixed whole-chain ranking head reached 76.68% versus 75.06% for swap-only whole-chain and 74.61% for frozen. The mixed-versus-swap accuracy contrast was inconclusive. A separate full-cohort regression experiment favored swap-only training for energy error. Improvement from additional data is an open question. The pilot results continue to describe the training regimes actually tested.

## Cohorts and fit matrix

Retain the corrected train, validation and test assignments. Preserve the exact pilot validation and test pair IDs (952 and 885 resolved swaps, respectively). Evaluate all arms on identical examples. The historical test includes eight previously inspected families and supports a retrospective internal comparison.

| Training pool | Whole-chain mean | Patch-local mean |
|---|---|---|
| Existing 26,408 mixed subset | Refit under step-based validation | Fit under the same schedule |
| Full eligible mixed pool | Fit under the same schedule | Fit under the same schedule |

Run seeds 137, 271 and 409 for each cell (12 learned fits), plus one deterministic frozen reference. Refit the small whole-chain arm because its published checkpoint was chosen at epoch boundaries. Preserve its published result as historical context. The earlier swap-trained local heads remain informative about swap-only supervision. The small mixed local arm is necessary for attributing a change to expanding the mixed pool.

## Data and patch audit before fitting

1. Regenerate the complete accepted mixed training manifest from the corrected original training parents. Reproduce the pilot reconciliation of endpoint measurements, replicate handling and operational uncertainty threshold. Check label direction against the raw endpoint difference. Verify that the exact historical small mixed subset is nested inside the candidate pool.
2. For each pair, identify changed positions by comparing aligned endpoints on the parent backbone. Include every changed position and fill to ten valid same-chain positions by minimum Cα distance to any changed site. Break ties by model index. A single substitution gets nine neighbors and a two-site swap gets eight. Use all valid positions for chains shorter than ten. The same mask applies to both endpoints and depends only on sequence differences and parent geometry.
3. Check alignment, coordinate coverage, duplicate pair IDs, endpoint sequence overlap across partitions and component isolation. Flag zero or more than ten changed positions and unmappable sites. Apply structural exclusions identically to both learned arms. Verify the held-out pilot masks and pair counts. Investigate discrepancies before comparing against historical results.
4. Publish candidate, accepted and excluded counts by pool, parent, family, mutation type and number of changed sites. Record unique endpoints, pool overlap and the mutation mix of added rows. If exclusions affect the small pool, label it as the audited subset and report its exact size. The figure 111,900 denotes label eligibility on the original split. Use the audited count for training.

## Training and comparable validation

Use the frozen vanilla ProteinMPNN checkpoint and the pilot's 149-channel features, eight decoding orders, shared residue scorer, batch size 64, margin-ranking objective, parent-balanced sampling with replacement, and AdamW settings (learning rate 0.001, weight decay 0.0001). Whole-chain mean pools over all valid positions. Local mean pools over the audited neighborhood. Match initial weights, sampled pair IDs, endpoint orientations and order schedules across heads within each seed and pool. Record sampling schedules. Keep the published frozen full-chain likelihood convention and verify parity with pilot reference decisions.

**Validation cadence is measured in optimizer updates.** With the nominal counts, one pilot epoch takes 413 updates and one expanded epoch takes 1,749 (4.23×). Proposed common schedule: record initialization, evaluate every 100 updates through step 500 to capture early optima, then every 400 updates starting at step 900. Evaluate at the shared final cap as well. Use the pilot selection criterion of maximum family-weighted validation ranking accuracy, breaking ties by lower validation hinge loss and then earliest step. Training loss and epoch counts alone cannot identify the best checkpoint.

Use identical update budgets across pool sizes: proposed cap 41,300 updates (100 small-pool epochs) and patience 4,000 updates since the last validation improvement. Early stopping is checked at scheduled evaluations. Save validation curves indexed by update, selected and stopping updates, learning rate, pairs drawn, unique pairs seen, equivalent epochs and elapsed time. Parent-balanced sampling with replacement means full-pool training makes every eligible comparison available but can leave some unseen. Report actual coverage by family and mutation class. Compare validation trajectories at common completed updates. Interpret a gain as the effect of access to the expanded mixed pool under this training protocol. Mutation proportions, sampled example diversity and selected stopping steps may also differ.

## Endpoints, inference and figure

**Primary:** patch-local mean trained on the full audited pool minus frozen ProteinMPNN in held-out swap-ranking accuracy, expressed in percentage points. Score each correctly preferred endpoint as one, an incorrect preference as zero and a predicted tie within the pilot tolerance as one half. Average within parent, equally over parents within HSSP family, and equally over test families. Average seed-specific accuracies for learned heads.

**Key secondary:** full-pool local minus full-pool whole-chain (locality effect). **Supporting:** full-pool whole-chain minus frozen, full minus small mixed pool within each head, and the difference between those two size gains (does local pooling benefit more from expansion?). The architecture-by-pool contrast is exploratory. Keep all paired differences signed and state which direction favors local pooling.

Use 10,000 paired bootstrap draws of intact corrected components, retaining their families, all models and all seeds. Report the equal-family mean and pointwise 95% interval, median family difference, and family win/tie/loss counts. An interval above zero supports a positive average primary effect conditional on these fitted models and eight components. An interval spanning zero leaves superiority unresolved. Report effect magnitudes and intervals for secondary contrasts. A negative or inconclusive outcome limits claims about this specific training strategy.

**Required family plot.** Use one row per test family, sorted by full-pool local minus frozen. Panel A shows connected points for local minus frozen and whole-chain minus frozen, with a vertical zero line and an overall row for the primary estimate and interval. Panel B shows local minus whole-chain in the same order, with seed-specific marks and their mean. Label each family with its parent and swap counts. Include a companion table of small-to-full gains for both heads. Export PDF, PNG and the exact plotting CSV. Provide absolute accuracies so baseline difficulty is visible.

## Broader family evaluation

The original-split experiment tests access to more supervision at fixed family coverage. Preserve the separate five-fold grouped cross-validation plan for assessing generalization across approximately 56 development families in 55 corrected components. Freeze folds and protocols before examining outer predictions. Keep components intact, reserve inner validation components for checkpoint selection, rebuild the eligible mixed pool from training parents for each fold, and score all models on the same outer-fold swaps. Each family receives out-of-fold predictions exactly once. Produce the same two-panel plot with an explicit out-of-fold label and a separate summary. Keep the eight historical families separate. Decide whether to run this broader study based on the generalization question, independently of the direction of the bounded experiment.

## Deliverables

Publish split and cohort audits, mask checks, protocol and seeds, step-indexed training histories, checkpoint metadata, exposure and compute summaries, pair-level predictions, per-parent and per-family metrics, paired intervals and the family plot. Report separately whether the patch scorer beat frozen ProteinMPNN, whether locality helped at the same training size, and whether expanding the mixed pool benefited either head.

## Repository references

- [Pilot results and metric definitions](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/README.md)
- [Cohort reconciliation](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/cohort_audit.json)
- [Pilot training protocol](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/local_heads/protocol.json)
- [Original split](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/family_retraining/split_summary.json)
- [Epoch-one checkpoint audit](https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/ashwath/family-retrain-20261128/Analysis/training_diagnostics/README.md)
