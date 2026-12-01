# Corrected swap-only 173-feature rerun

Status: implementation and checks complete; scientific fits pending launch.

This experiment uses the exact existing 26,408 training, 952 validation and 885 test swaps. The 68,273 resolved swaps in Kirti's separate 84-family cross-validation cohort are not the training count for this corrected fixed split. No training, validation or test pair is reassigned or added.

The 12 fits comprise whole-chain mean and patch-local mean, ranking and regression, and seeds 137/271/409. The only input change from the matched historical mean heads is the addition of 21 ProteinMPNN log probabilities (including X), placed-residue log probability, entropy and placed-minus-best margin. Raw float32 channels, eight separate decoding orders and prediction-level evaluation averaging preserve the original corrected pipeline. No feature standardization is introduced.

The primary ranking contrast is fixed patch-local mean versus the same frozen ProteinMPNN reference. Local versus whole-chain measures locality. Regression reports MAE and RMSE in kcal/mol, including comparisons against zero DDG and matched historical 149-input heads. Both objectives report ranking accuracy and Spearman. Paired component intervals use 10,000 draws; the eight historical test components are a retrospective internal comparison.

See [protocol.json](protocol.json), [configuration](../../Code/scorer/run_swap173.json), and [upstream feature parity](../../Results/swap173-20261201/feature_parity.json). All 24 reconstructed features matched upstream exactly on a training pair under all eight orders. Tests cover masks, gradients, interrupted/resumed training, the complete-fit test gate, publication boundaries and analysis integrity.

The supervised runner is `Code/scorer/run_swap173_pipeline.py`. Each completed fit pushes `head.pt`, resumable `last.pt`, validation predictions, configurations, history and checksum manifests on this dedicated branch. All 12 fits must finish and have their selected checkpoint hashes frozen before test evaluation. Final analysis replaces this pending-status README after successful verification. The original 149-input runs remain unchanged.
