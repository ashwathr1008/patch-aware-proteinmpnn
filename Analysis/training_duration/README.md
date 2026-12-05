# Fixed thirty-epoch validation continuation

**All six runs completed epoch 30; none improved on its original epoch-one validation checkpoint.** The selected learned tensors are exactly equal to the original selected tensors for all six runs. Mean selected validation MAE remains **0.531139 for swap training** and **0.562011 for mixed training**. At epoch 30, mean MAE is 0.575895 and 0.609614, respectively. No test predictions were read or scored.

The [verified report](published/report.json) and [full-precision per-seed CSV](published/summary.csv) give the following validation MAEs in kcal/mol:

| Training condition | Seed | Best in epochs 10–30 (epoch) | Original and overall best (epoch) | Epoch 30 | Selected learned state changed |
| --- | ---: | ---: | ---: | ---: | --- |
| Swap | 137 | 0.567582 (10) | 0.532381 (1) | 0.578276 | No |
| Swap | 271 | 0.578199 (12) | 0.532895 (1) | 0.578220 | No |
| Swap | 409 | 0.553301 (10) | 0.528142 (1) | 0.571190 | No |
| Mixed | 137 | 0.587053 (18) | 0.558460 (1) | 0.617788 | No |
| Mixed | 271 | 0.580596 (26) | 0.564282 (1) | 0.590231 | No |
| Mixed | 409 | 0.600611 (26) | 0.563290 (1) | 0.620823 | No |

Training MSE decreased in every run while the best validation checkpoint stayed unchanged:

| Training condition | Seed | Training MSE at epoch 9 | Training MSE at epoch 30 |
| --- | ---: | ---: | ---: |
| Swap | 137 | 0.288589 | 0.224403 |
| Swap | 271 | 0.282471 | 0.224971 |
| Swap | 409 | 0.287804 | 0.227177 |
| Mixed | 137 | 0.481907 | 0.372138 |
| Mixed | 271 | 0.485979 | 0.375732 |
| Mixed | 409 | 0.494311 | 0.380549 |

Thus, additional optimization improved the fit to the training data without producing a better validation checkpoint through epoch 30. The old patience rule did not miss a better checkpoint within this tested window. These results apply to continuing the **same AdamW schedule at learning rate 0.001 and weight decay 0.01**; other learning-rate schedules and recovery beyond epoch 30 remain untested. Checkpoint-change flags compare the selected epoch and actual learned tensor states. Serialized checkpoint files have different metadata and may have different hashes even when their learned tensors are identical.

This separate experiment resumes the six original corrected whole-chain MSE fits from their saved epoch-nine head, AdamW and random-number-generator states. It runs epochs 10–30 regardless of the old patience counter and retains the best validation checkpoint across epochs 1–30. Original artifacts remain unchanged. See [protocol.json](protocol.json) for the prespecified endpoint and interpretation.

Each condition retains its original 40,492 training pairs and uses the same 1,500 swap validation pairs. Each epoch contains 633 optimizer updates: the original nine epochs contain 5,697 updates, the continuation adds 13,293, and epoch 30 reaches 18,990. The cached ProteinMPNN features, decoding orders, source row order, head architecture, MSE, optimizer, learning rate and batch size remain unchanged.

This experiment answers whether validation performance recovers within a fixed thirty-epoch window. It does not evaluate test predictions. Existing test results were inspected previously, and selecting the best of thirty epochs uses more validation observations; these results remain exploratory internal analysis.

Check original evidence and continue in separate output directories:

```powershell
python Code/scorer/continue_family_heads.py check --config Code/scorer/run_family_continuation.json
python Code/scorer/continue_family_heads.py train --config Code/scorer/run_family_continuation.json
```

After interruption, add `--resume` to the train command. Completed runs are verified and skipped. The read-only feature cache rejects missing entries instead of extracting or changing original features.

All six completed fits were published and verified. The existing bundle can be verified without Torch or private run directories:

```powershell
python -S Analysis/training_duration/published/verify_published.py Analysis/training_duration/published
```

To regenerate from the local raw artifacts, run `python Analysis/training_duration/publish_duration_results.py --output <fresh-directory>`; the collector refuses to overwrite an existing publication.

Publication includes all thirty history rows, the unchanged nine-row original prefix, original and selected validation predictions, compact configuration, source/checkpoint checksums, and a per-seed/condition summary. Raw best-head and final optimizer/RNG checkpoints remain in the ignored Results directory. The collector checked each final optimizer state at 18,990 updates and compared the selected learned tensors to their originals before publication. Public text uses LF line endings; raw source hashes and normalized public hashes are recorded separately. The portable verifier uses the Python standard library and recomputes the reported MAEs and checkpoint selection without requiring binary checkpoints or private source directories.
