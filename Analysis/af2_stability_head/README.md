# Predict measured stability differences from frozen AlphaFold2 features

**Status:** cohort preparation verified on all published swaps; fitting code exercised with synthetic features. Production feature extraction and experimental results are pending.

Use the ColabFold 1.5.5 monomer Evoformer final single representation (384 values per residue, before the structure module), evaluated separately for A and B. Append the same 21-symbol placed-residue identity encoding used by the ProteinMPNN study. Freeze AF2. Reuse the repository’s shared residue MLP, whole-chain mean and scalar readout. A prediction is score(A) minus score(B), in kcal/mol after training; a positive value favors A. Swapping A and B reverses the sign. Train on squared error against measured G(A) minus G(B).

Primary metric: held-out pair-weighted MAE. Secondary: family-balanced accuracy of the predicted sign. The comparison head is the published 149-input swap-trained whole-chain ProteinMPNN regression head (MAE 0.668 kcal/mol); a zero-change predictor has MAE 0.825. AF2’s head uses 405 input values versus 149, hence more first-layer parameters at the same 64-unit hidden width. The two feature sources also have different inputs and native inference protocols. Interpret this as a practical pipeline comparison.

## Run on MAIL

From the repository root, use an isolated persistent working directory. The preparation interpreter requires Python 3.11+; extraction uses the lab's pinned ColabFold environment. Training requires NumPy and PyTorch (tested with torch 2.7.0 on CPU). Set WORK to an absolute directory.

```bash
export WORK=/path/to/persistent/af2-stability-head
mkdir -p "$WORK"
git lfs pull --include='Data/raw/megascale/Processed_K50_dG_datasets.zip'
python Analysis/af2_stability_head/prepare.py Data/raw/megascale/Processed_K50_dG_datasets.zip "$WORK/cohort"
```

The script joins the frozen pair IDs to original source rows, verifies the archive hash and A/B orientation, and checks that parents, families, components and identical endpoint sequences stay within one partition.

| Partition | Pairs | Unique parent/sequence inputs |
| --- | ---: | ---: |
| Training | 26,408 | 52,703 |
| Validation | 952 | 1,904 |
| Test | 885 | 1,769 |

Generate missing **parent** MSAs from a permitted source, retaining database/service provenance. Reuse archived parent A3Ms wherever possible. Place all 139 in `$WORK/parent_msas` under the exact parent ID plus `.a3m`, for example `7BPM.pdb.a3m`. For a completely fresh alignment directory:

```bash
colabfold_batch --msa-only "$WORK/cohort/parents.fasta" "$WORK/parent_msas"
```

For production use the archived model_1_ptm weights and record their checksum, environment, and GPU. The prior PDB and confidence outputs cannot be converted back to the hidden representations. This protocol prespecifies a single matched AF2 inference seed (0), three recycles, no templates, no dropout, and no relaxation. The parent homolog rows stay fixed when each query sequence replaces the parent row. Launch one coordinator per output directory. Each worker claims a separate batch and pins ColabFold to one allocated GPU. Each batch is restricted to one parent, and completed endpoints are reused when restarting.

```bash
python Analysis/af2_stability_head/extract.py "$WORK/cohort/manifest.json" "$WORK/parent_msas" "$WORK/repr" --gpus 0,1,2 --batch 32 --benchmark-batches 3
python Analysis/af2_stability_head/train.py "$WORK/cohort/manifest.json" "$WORK/repr" "$WORK/fits" --device cuda
```

Allocate all three GPUs to one job. GPU indices are relative to the allocation when `CUDA_VISIBLE_DEVICES` is set. Omitting `--gpus` retains single-worker behavior. Launch the training command only after extraction exits successfully.

After each GPU completes at least three batches, `repr/benchmark.json` captures the aggregate throughput, per-worker batch counts and durations, remaining endpoints, and projected extraction finish in UTC. Workers continue immediately. `repr/progress.json` refreshes after each batch. The estimate includes ColabFold startup and output writes and excludes parent MSA preparation and head training. Parents rotate between batches, but length and MSA depth can still shift the estimate. Per-worker ColabFold output is in `repr/worker-*.log`. To resume, rerun the same extraction command against the same directory. The rate and benchmark restart with the pending work.

Allow time for **56,376 AF2 forward passes**. Post-extraction, the trainer verifies sequence identity from the associated PDB, crops compile padding and checks finite 384-dimensional representations. The CPU feature bank alone is about 5.16 GiB, plus runtime overhead. Keep the large intermediates on lab storage.

Training uses seeds 137, 271 and 409, AdamW (learning rate 0.001, weight decay 0.01), shuffled batches of 64 and up to 100 epochs. Validation MAE determines checkpoints (minimum improvement 0.001, patience 8). Fix all three checkpoints before test scoring. `metrics.json` contains per-seed metrics and paired 95% component-bootstrap intervals relative to the published ProteinMPNN head and zero baseline. A negative AF2-minus-ProteinMPNN MAE difference favors AF2. `predictions.csv` retains the sign, measured target and predictions for each test pair and training seed. Report incomplete feature coverage explicitly if extraction is interrupted.
