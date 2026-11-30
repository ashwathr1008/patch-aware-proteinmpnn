# Fixed thirty-epoch validation continuation

This separate experiment resumes the six original corrected whole-chain MSE fits from their saved epoch-nine head, AdamW and random-number-generator states. It runs epochs 10–30 regardless of the old patience counter and retains the best validation checkpoint across epochs 1–30. Original artifacts remain unchanged. See [protocol.json](protocol.json) for the prespecified endpoint and interpretation.

Each condition retains its original 40,492 training pairs and uses the same 1,500 swap validation pairs. Each epoch contains 633 optimizer updates: the original nine epochs contain 5,697 updates, the continuation adds 13,293, and epoch 30 reaches 18,990. The cached ProteinMPNN features, decoding orders, source row order, head architecture, MSE, optimizer, learning rate and batch size remain unchanged.

This experiment answers whether validation performance recovers within a fixed thirty-epoch window. It does not evaluate test predictions. Existing test results were inspected previously, and selecting the best of thirty epochs uses more validation observations; these results remain exploratory internal analysis.

Check original evidence and continue in separate output directories:

```powershell
python Code/scorer/continue_family_heads.py check --config Code/scorer/run_family_continuation.json
python Code/scorer/continue_family_heads.py train --config Code/scorer/run_family_continuation.json
```

After interruption, add `--resume` to the train command. Completed runs are verified and skipped. The read-only feature cache rejects missing entries instead of extracting or changing original features.

Once all six fits finish, publish and independently verify the portable validation report:

```powershell
python Analysis/training_duration/publish_duration_results.py
python Analysis/training_duration/verify_published.py
```

Publication includes all thirty history rows, the unchanged nine-row original prefix, original and selected validation predictions, configuration, checksums, best-head and final optimizer/RNG checkpoints, and a per-seed/condition summary. The portable verifier uses the Python standard library and recomputes the reported MAEs and checkpoint selection from the saved validation data.
