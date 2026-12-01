# Standardization coverage and remaining handoff

Status: December 1, 2026. The agreed corrected swap-only comparison is complete, including regression MAE/RMSE, ranking metrics, paired uncertainty, all 12 new fits and their selected/resume checkpoints. **No additional training or model scoring is necessary for that question.**

The central registry has a common schema for reporting results. This does not make different datasets, feature construction, objectives or seed aggregation interchangeable. The 149/173 whole-chain/local-mean comparison is matched within the corrected pipeline; Kirti's CV and mixed-data campaigns retain their own protocol labels and matching baselines.

## The canonical corrected comparison

The dataset is **26,408 training swaps, 952 validation swaps and 885 test swaps**. Reconciliation checks source measurements, collapses exact repeats, excludes conflicting replicates and applies the resolved-difference eligibility rule. Known related parents/families are assigned through connected components without crossing train/validation/test splits. The test set contains 20 parents, eight HSSP families and eight components. The larger 68,273-row historical CV cohort is a different preparation, not the training size of this experiment.

| Item | Fixed convention and evidence |
| --- | --- |
| Inputs | Exact corrected swap manifest SHA256; same pair IDs, labels and structural regions as the historical 149-feature comparison. |
| Features | 149 = 128 decoder channels + 21 amino-acid identity channels. 173 adds **21** log probabilities (including X), placed-residue log probability, entropy and placed-minus-best log-probability margin. The extra block is 24 channels. Raw float32 inputs; no input scaling. |
| Frozen model/orders | Same pinned ProteinMPNN source/weight identity; eight fixed `stability_orders_v1` orders. Extra features are reconstructed separately for each order. Training samples one order per pair; evaluation averages eight head predictions. |
| Fit matrix | Whole-chain mean/local mean × regression/ranking × seeds 137/271/409. Twelve new 173-feature fits are compared with twelve existing 149-feature fits, not relabeled as 24 new fits. Shared code/settings and common-epoch pair/order sampling match. |
| Selection | Each fit selects its checkpoint on validation. The local-mean ranking-versus-frozen primary contrast was fixed before new test evaluation. All 12 fits and selected hashes passed the completion gate before test scoring. |
| Regression | MAE/RMSE in kcal/mol, plus ranking accuracy and within-parent Spearman. Zero-predicted-ddG is the calibrated constant reference. |
| Ranking | Parent-then-family accuracy, ties worth one-half, and median within-parent Spearman among eligible parents. Raw ranking/frozen scores have no energy MAE/RMSE. |
| Seeds/uncertainty | Score each seed separately, then report metric mean/SD. Paired intervals resample intact corrected components using the same draws across models; these are not metrics of an averaged-prediction ensemble. |
| Evidence | [Protocol](../swap173/protocol.json), [predictions](../swap173/heldout_predictions.csv), [contrasts](../swap173/contrasts.csv), [checkpoint registry](../swap173/checkpoint_registry.json), [verification](../swap173/verification.json). Source revision: `1d996b5c357eabf17cbed37d222ffdf3122f2ac9`. |

This remains a retrospective internal test with eight corrected resampling components. Changing the input width also changes the first layer's parameter count and initialization. The comparison measures the effect of this representation within the chosen architecture/training recipe; it does not isolate information content from capacity. Exploratory contrasts are not multiplicity-adjusted equivalence tests.

## Which tests are ready to use?

| Intended question/test | Status | Required action before making a broader claim |
| --- | --- | --- |
| Corrected 149 vs 173 whole-chain/local-mean ranking and regression, including MAE | **Complete and registered**, same 885 held-out swaps. | None for the agreed comparison. Report the paired intervals and limitations. |
| 173 local vs whole-chain, frozen ranking and zero-ddG regression reference | **Complete**, in the new paired-contrast analysis. | None. The primary ranking result does not establish improvement over frozen. |
| Corrected 149 local attention and swap/mixed training | **Complete**, in [screened local heads](../local_heads/README.md). | Keep the feature width and training pool explicit; these are not 173-feature experiments. |
| All-measured 149 regression, 1,500 test swaps | **Complete**, in [full local heads](../full_local_heads/README.md). | Keep a separate cohort section. Its 40,492 training swaps and unscreened labels define a different question from the resolved 885 test. |
| Released ThermoMPNN comparison | **Completed predictions and metrics** on both corrected cohorts, in [ThermoMPNN](../thermompnn_corrected/README.md). | If claiming a paired 173-vs-Thermo difference, join the existing saved predictions and compute paired intervals. No training/inference is needed. Retain the [published-source overlap limitation](../thermompnn_overlap/README.md); these checkpoints cannot establish clean unseen-protein performance here. |
| Kirti's ten CV campaigns on 68,273 contrasts | **Verified published predictions and fit records**, separate [CV protocol](kirti_latest_20261130/cv/README.md). Individual-seed summaries also exist. | Keep its cohort, feature/order/scaling and aggregation conventions explicit. Exact prepared inputs/tensor lineage remain a [handoff gap](ARTIFACT_REQUEST.md). Changing table formatting cannot make this the corrected training pipeline. |
| Kirti's 173-feature mixed-pool study | **Verified predictions**, separate [mixed protocol](kirti_latest_20261130/mixed/README.md), same 885 test IDs. | Retain its matching frozen reference (72.87%, versus 74.61% for our order convention). Same test IDs alone do not justify substituting baselines or claiming a matched training-protocol comparison. |
| Native-versus-permuted compatibility and decomposition controls | **Complete**, including [seven-source clustered uncertainty](native_patch_audit/README.md). | Keep separate from measured stability, solubility and learned-head benefit. Overlapping patches are not independent biological samples. |
| Thirty-epoch continuation and legacy 10K experiments | **Completed historical diagnostics**, separately labeled. | Continuations are validation-only and do not add independent fits/test evidence. Legacy test cohorts cannot be pooled with corrected cohorts. |
| Historical frozen swap/coupling analyses | Existing exploratory outputs in `Analysis/stability_swaps/`. | If used, retain their own eligibility, units and grouping: they are not the corrected 885 benchmark. Check the linked source/provenance before making cross-study comparisons. |
| 173 attention, summaries-only/C152/S3/S24, capacity/data-size ablations under our pipeline | **Not part of the agreed 12-fit run.** Kirti's related experiments use separate protocols. | New matched fits are needed only if the report asks these additional questions. Their absence does not invalidate the completed comparison. |
| Matched 173 mixed training or all-measured 1,500-test experiment under our pipeline | **Not run.** | Only needed for a feature-by-training-pool or feature-by-eligibility claim. User narrowed the current rerun to the resolved swap-only dataset. |
| eSOL/solubility or prospective design/reranking improvement | Cohort/feasibility work is not a completed standardized head evaluation. | Explicitly defer such improvement claims unless a separate measured-outcome evaluation is performed. Stability and native compatibility do not establish solubility improvement. |

A calibrated frozen-score energy baseline is optional, not missing from the declared ranking experiment. If the report wants a frozen ProteinMPNN **MAE** comparison, fit its calibration using training data only and freeze it before held-out evaluation; do not attach kcal/mol errors directly to likelihood scores.

## Portable reproduction handoff

Published prediction/truth tables already support numerical metric replay without training or a GPU. The new 173-feature selected and resume checkpoints are published. A fresh-machine training/inference archive for all corrected studies is not yet complete:

1. **Package the older selected checkpoints.** All 37 local historical selected weights match their published registry hashes: 25 screened 149-feature files (24 primary fits plus the control) and 12 all-measured files, about 7.79 MB total. Resume states are optional for inference and also exist locally.
2. **Package the four exact dataset manifests and the 140 unique backbones.** The manifests total about 23.82 MB when compressed; the PDBs total about 2.55 MB. Preserve the original manifest bytes/hashes. They contain absolute Windows paths, so add a documented import/path resolver that verifies structure hashes rather than silently rewriting the pinned scientific inputs. Exercise that resolver in a clean checkout before claiming portable training replay.
3. **Pin runtime/source/weight retrieval.** Keep existing configurations, masks, code hashes and frozen checkpoint identities together. Reference the pinned upstream ProteinMPNN/Thermo weights; the 33.6 GB feature cache need not be uploaded because features can be regenerated. Include the extra `cohort.json` mask audit if desired; it has no endpoint sequences or labels and cannot substitute for a training manifest.
4. **Integrate the reviewed branch and use the current report index.** The artifacts are on `ashwath/swap173-20261201`; a push is not a merge into `main`. Historical source bundles and dated reports must retain their existing paths/bytes. Final tables should come from this registry and the appropriate paired-contrast bundles.

Exact local manifest identities checked during the inventory:

| Preparation | SHA256 of original manifest |
| --- | --- |
| Screened swap | `dcce1c66391aa0bef7cd36403c7301ee28f5b320d074f4e67f6e192d72db7a2d` |
| Screened mixed | `94e013d9be98422729a568ad0ededfadb1dc13e0824dddce892705cba825551f` |
| All-measured swap | `4fcb22caffb354da332155c40d70093476a19b4ee6ab9a7ae8ea32f81b79b853` |
| All-measured mixed | `a85062d2066afdf2ea51e5d8bc6007437b09da470fac101b88a587aa95883fd5` |

These are packaging and portability tasks. None requires leaving another training job running. Missing historical Kirti inputs/checkpoints remain a separate provenance request; numerical comparisons from her published predictions can be reported with their stated limits.
