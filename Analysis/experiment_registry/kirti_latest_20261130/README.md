# Current conclusions, completed tests, and remaining work

Evidence cutoff: Kirti commit `a846b4c5b0c6c111878afd35f88524e9a0a34a4a` on November 30, 2026. This update includes all ten CV prediction tables and the newly published **24 mixed-pool ranking/regression fits**. The 111,900-pair experiment is now a completed reported experiment, not merely a proposal. Earlier audit folders are retained as dated snapshots.

**The local-mean and local-attention heads are the patch scorers. They were trained and tested.** The whole-chain head is the control for locality; frozen ProteinMPNN is the reference for added learned ranking value. Feature engineering changes the inputs supplied to any of these heads, so an improvement from those inputs does not establish an improvement from patch pooling.

The central conclusion is: **the learned heads can predict stability, and the input representation matters, but these experiments have not established a consistent added benefit from patch-local readout over whole-chain scoring or an improvement over frozen ProteinMPNN's ranking.** This is not the same as saying nothing changed, the models never learned, or a patch benefit is mathematically impossible.

## What each completed experiment tells us

| Question and experiment | Relevant result | Supported interpretation |
| --- | --- | --- |
| Does local scoring improve full-cohort energy regression? Corrected 40,492 training-pair comparison, 12 fits including six reused originals | Local mean MAE 0.5418 versus whole-chain 0.5486 kcal/mol; difference −0.0068, 95% interval [−0.0450, +0.0216] | Small numerical improvement, without a resolved locality benefit. Validation selected whole-chain. |
| Does the same conclusion hold on uncertainty-screened examples? 24 corrected ranking/regression fits | Validation-selected ranking attention 72.43% versus frozen 74.61%; difference −2.18 percentage points [−10.06, +5.45]. Regression local mean 0.6505 versus whole-chain 0.6684; difference −0.01795 [−0.05081, +0.00084] | Neither primary ranking nor the local regression comparison establishes a patch advantage. Do not select a winner after inspecting test results. |
| Did training data composition matter? Original corrected whole-chain regression | Swap training MAE 0.5486 versus count-matched mixed training 0.6095; swap-minus-mixed −0.0609 [−0.0971, −0.0248] | A supported difference favoring swap-specific training on this swap test set. More mutation types are not automatically helpful. |
| Did stopping early cause the original negative result? Six exact continuations through epoch 30 | Every best validation checkpoint remained epoch 1; training MSE fell while validation did not improve | Training did occur. Continuing the same schedule through epoch 30 did not recover a better checkpoint. This does not test every possible optimizer schedule. |
| Does the input representation matter? Ten CV arms over 68,273 contrasts/84 families | Whole-chain A149 64.12% versus B173 70.27%; +6.144 percentage points [4.908, 7.471]. All nine B173/C152/S3 versus A149 matched-head comparisons favor the output-derived representation on both accuracy and Spearman | The reported probability-derived representations substantially improve the learned readout compared with A149. Actual cache identity/provenance still limits a strict single-feature causal interpretation. |
| Does that better learned representation beat frozen ProteinMPNN? Same CV cohort | Frozen 69.73%, B173 whole-chain 70.27%, S3 whole-chain 70.11%. No favorable accuracy or Spearman interval excludes zero among 25 learned settings versus frozen | The improved learned heads recover similar observed ranking performance to the frozen reference; superiority and equivalence are both unestablished. Three summaries alone suffice for similar observed performance in S3. |
| Does locality help in the CV comparison? | B173 local mean minus whole-chain −1.388 percentage points [−2.530, −0.262]; attention −2.616 [−3.999, −1.258]. No favorable locality interval excludes zero | Some local restrictions are measurably worse in exploratory comparisons. There is no consistent positive locality effect. |
| Does expanding mixed training from 26,408 to 111,900 pairs help? Newly published 24 fits | Local ranking 72.94% → 73.06%; +0.121 percentage points [−2.235, +2.577]. Local regression MAE 0.6789 → 0.6714; −0.0075 [−0.0213, +0.0102] | The larger pool gives small point improvements without a resolved benefit on the eight-component test. Neither more data nor locality establishes improvement over the appropriate controls. |
| Do the energy-regression heads learn useful predictions at all? New mixed-pool experiment | Full-pool local MAE 0.6714 versus zero predictor 0.8248; difference −0.1534 [−0.2101, −0.0893]. All four regression settings beat zero MAE | Yes, the models learn useful energy predictions. This does not show that the patch is responsible: whole-chain also beats zero. It does not establish an MAE gain over an uncalibrated frozen likelihood score. |
| How do the heads compare with ThermoMPNN-D? Corrected full-cohort benchmark | ThermoMPNN-D MAE 0.4997 versus selected whole-chain 0.5486; difference favoring ThermoMPNN-D 0.0488 [0.0067, 0.1081] | Better observed energy error for this released model, but all test parents overlap published author train/validation sources. This is not a clean unseen-protein comparison. |

The original 84/85 native-versus-permuted benchmark remains a compatibility control. Its domain bootstrap and decomposition checks are complete, but native preference is aligned with ProteinMPNN's training objective and is not independent evidence of measured stability improvement. None of these studies creates new proteins or demonstrates experimentally improved physical stability.

## How strong are these conclusions?

All intervals above are paired, cluster-aware, pointwise 95% intervals. The latest CV report includes 67 exploratory contrasts and a separate 83-known-component sensitivity; they are not a multiplicity-adjusted confirmatory family of tests. The representation effects remain positive under that sensitivity. The corrected held-out cohorts contain only eight components, which gives broad intervals for many locality/data-size effects. An interval containing zero means the comparison did not resolve a benefit; it is not proof that the true effect is exactly zero.

The latest mixed experiment uses the exact same 885 test IDs and targets as the corrected pilot, but its feature/order implementation differs. Its own frozen reference is **72.87%**, whereas the earlier pilot reference is **74.61%**. Use the matching reference for each campaign. CV scores average three seed predictions before computing metrics; corrected and new mixed primary scores average three separately computed seed metrics. These remain separate comparison groups in the [68-entry results table](../RESULTS.md).

The big-run counts were 111,900 versus 26,408, with two heads and three seeds under each objective. The larger pool mostly expands mutation supervision from the same training parents. A nominal epoch is a capped update budget in these runs, not necessarily a pass over the full dataset. The full-versus-small comparison should not be described as simply giving the same model four times as many optimizer updates.

Detailed evidence: [all-ten-arm CV audit](cv/README.md), [24-fit mixed audit](mixed/README.md), [actual mixed cohort audit](cohort/README.md), [corrected local-head study](../../local_heads/README.md), [full regression extension](../../full_local_heads/README.md), [30-epoch continuation](../../training_duration/README.md), and [ThermoMPNN limitations](../../thermompnn_corrected/README.md).

## What still needs doing

**No additional training is required to report the conclusions above.** The proposed large mixed-pool test has now been run and analyzed. A new 55-component study, new architectures, hyperparameter searches or independent experimental validation would be additional research, not a prerequisite to completing this project.

Before final submission, consolidate the final report/poster around the separate experiment groups and these qualified conclusions. Replace old “missing S3 results,” “missing nine prediction tables,” and “large run not completed” wording with this update. Use the registry as the source of truth and keep historical bundles linked rather than moving/deleting their evidence.

The remaining reproducibility handoff is narrow: exact historical CV prepared inputs and endpoint mappings; the new small training manifest (`contrasts_small.csv`); feature-generation/normalization provenance and checkpoint manifests if weight-level claims are needed. All ten CV prediction tables and all four fixed-split test prediction tables are now available and verified. Missing provenance should be disclosed if it cannot be supplied; it does not require rerunning models merely to calculate their existing test metrics.

If the report wants to claim an MAE improvement over frozen ProteinMPNN itself, it would need a training-only calibrated frozen-score regression baseline. The present raw frozen likelihoods have no kcal/mol scale, so that claim is outside the completed comparisons. It is optional if the report confines itself to ranking comparisons with frozen and regression comparisons with whole-chain/zero/ThermoMPNN controls.

## Mask-command fix

The active [mask builder](../../../Code/scorer/build_masks.py) now loads the validated manifest before using parents/pairs. The fix also requires complete pool masks and complete, unique, matching acceptance rows, with 30,082 recorded rows by default and an explicit override for another audited cohort. The geometry rule and output schema are unchanged. Thirty-four tests passed, including real subprocess/PDB/manifest checks. The fix is available in [PR #8 targeting Kirti's branch](https://github.com/ashwathr1008/patch-aware-proteinmpnn/pull/8) and on the existing analysis branch. Earlier source snapshots retain the originally observed bug.

## Reproduce the latest analyses

The 33 exact Git source blobs and LFS pointer identities are recorded in [sources/manifest.json](sources/manifest.json). Upstream `.gitattributes` is archived as inert text, so its rules cannot silently change snapshot storage. Hydrated prediction/cohort payloads remain Git LFS objects; they are not duplicated as large ordinary Git files in this audit.

From a clone with Git LFS installed, fetch only the needed source objects:

```powershell
git fetch origin kirti/three-heads-impl
git lfs fetch origin a846b4c5b0c6c111878afd35f88524e9a0a34a4a --include="Analysis/three_heads_rerun/runs/*/predictions.csv.gz,Analysis/three_heads_rerun/cohort/*" --exclude=""
python -S -B Analysis/experiment_registry/kirti_latest_20261130/artifacts.py --materialize
python -S -B Analysis/experiment_registry/kirti_latest_20261130/cv/analyze.py
python -S -B Analysis/experiment_registry/kirti_latest_20261130/mixed/analyze.py --check
python -S -B Analysis/experiment_registry/build_registry.py --check
```

The cohort folder provides its replay command. All scientific analysis uses saved predictions and Python's standard library; no GPU, model inference or new training is needed. Verifying the compact registry requires its published audit outputs, while recomputing CV/cohort audits requires the actual LFS payloads, not their pointer files.

Final verification replayed the exact staged files in a separate directory without site packages. All **53 tests** passed (34 mask-command, eight registry, seven CV-analysis and four mixed-analysis tests). Source checksums, the 68-entry registry, all ten CV tables/600 fit records/67 contrasts, all 24 mixed fits, and the 113,737-row mixed cohort reproduced their published audit outputs using the verified LFS payloads.
