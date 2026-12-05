# Epoch-one checkpoint audit

**November 29 follow-up:** the separate [fixed thirty-epoch continuation](../training_duration/README.md)
tests recovery after the original stop by restoring all six epoch-nine
optimizer/RNG states. This page and its underlying audit records preserve the
November 28 evidence; the follow-up reports the added validation-only epochs.
All six continuations completed epoch 30 and retained their original epoch-one
checkpoints. No epoch in the added window improved on the original best
validation MAE; this finding is limited to the unchanged training schedule and
the fixed thirty-epoch window.

The six corrected heads trained. Their selected epoch-one checkpoints follow **633 optimizer updates**, and all **13,824 head parameters** differ from seeded initialization. Saved optimizer states confirm **5,697 updates** by the end of epoch nine. ProteinMPNN remains frozen intentionally.

| Run | Training pairs | Updates per epoch | Selected checkpoint | Total updates |
| --- | ---: | ---: | ---: | ---: |
| Legacy swap | 7,000 | 110 | Epoch 11: 1,210 updates | 3,300 |
| Legacy mixed | 7,000 | 110 | Epoch 24: 2,640 updates | 3,300 |
| Corrected, each of six | 40,492 | 633 | Epoch 1: 633 updates | 5,697 |

Both trainers record one-based epochs **after** optimization. Legacy update counts follow the actual training loop and batch size; corrected counts additionally match every saved optimizer step counter. Legacy optimizer states are unavailable in this checkout.

For corrected seed 137, swap training MSE falls from **.629 to .289**, while validation MAE rises from **.532 to .570**. Mixed training MSE falls from **1.615 to .482**, while validation MAE rises from **.558 to .592**. The heads learn the training data while validation performance deteriorates. Every selected validation MAE also beats the **.6204** zero-prediction MAE on the shared validation set.

The early-stopping rule behaved as declared: retain every strictly better validation checkpoint, reset patience for improvement exceeding .001 kcal/mol, and stop after eight unsuccessful epochs. This establishes that epoch one was best **among the original recorded checkpoints**. Recovery after epoch nine had not yet been tested in this November 28 audit; it is addressed by the separate continuation linked above. Mixed seed 271 improves at epochs seven through nine (.59194 → .58599 → .57396), but stays worse than epoch one (.56428).

We also replayed the exact corrected `EarlyStopping(8, .001)` class against Vani's saved validation histories. This is a **counterfactual replay**: both legacy runs actually completed 30 epochs without early stopping.

| Legacy history | Best retained by replay | Simulated stopping outcome | Last patience reset |
| --- | --- | --- | --- |
| Swap | Epoch 11, MAE .574440 | Stops at epoch 16 | Epoch 8 |
| Mixed | Epoch 24, MAE .662315 | Does not stop within the available 30 epochs; six stale epochs at 30 | Epoch 24 |

The replay preserves both best checkpoints observed in the full legacy histories. Swap epoch 11 improves over the epoch-eight patience reference by only .0000674 kcal/mol: the checkpoint updates, but patience does not reset. The replay demonstrates that the rule has no fixed nine-epoch cap. It does **not** establish that recovery after epoch nine is impossible for the corrected models.

Legacy curves are not directly comparable. One corrected epoch has 5.75 times as many updates, and the cohorts and folds changed. Legacy mixed validation contained **198 swaps and 1,302 ordinary mutations**; corrected mixed validation contains the **same 1,500 swaps** used for corrected swap validation. Legacy training also seeds Torch before backbone construction, which consumes random numbers before head initialization; corrected training seeds immediately before head construction. A shared numerical seed therefore does not imply the same legacy initialization. CPU/GPU execution and feature extraction batch size also differ. The backbone weights, 149-channel head architecture, MSE, AdamW learning rate .001, weight decay .01, and batch size 64 agree.

The separate [epoch-zero validation diagnostic](corrected_epoch_zero_validation.json) reconstructs the three seeded, untrained heads on the same 1,500 validation pairs and eight decoding orders. Mean validation MAE across seeds falls from **.620398 before training** to **.531139 after the selected swap epoch one** and **.562011 after the selected mixed epoch one**. Every individual seed improves. The mean reductions are **.089259** and **.058388 kcal/mol**, respectively. Initialized heads are shared across the two training conditions for each seed; the selected MAEs are independently recomputed from the saved validation predictions. This diagnostic opens the frozen feature cache read-only and scores no test predictions.

Evidence is in [audit_summary.json](audit_summary.json), with source paths and SHA-256 hashes, and the independently reproducible [weight audit](corrected_epoch_one_weights.json). [audit_epoch_one.py](audit_epoch_one.py) checks checkpoints and reconstructs epoch-zero validation using existing frozen features. The original logs contain no initialized-head validation; the reconstructed initialized-head MAE and the **.620389** zero-prediction MAE are separate, numerically similar baselines.

To regenerate the weight audit, use a fresh output path because the script refuses to overwrite an existing diagnostic:

```powershell
python Analysis/training_diagnostics/audit_epoch_one.py weights --source ../Project-family-retrain-20261128/Results/family-retrain-20261128 --output Results/epoch-audit-repeat.json
```

To regenerate this compact summary from the preserved weights report and histories:

```powershell
python Analysis/training_diagnostics/build_audit_summary.py
```

Source paths in the JSON are relative to the declared `source_trees`. The original corrected run artifacts remain in the sibling worktree; published history and protocol copies are under `Analysis/family_retraining`. No original run, checkpoint, frozen training source, or split was changed for this audit. Existing test results were already inspected before the expanded experiment, so follow-on comparisons remain exploratory internal evaluation.
