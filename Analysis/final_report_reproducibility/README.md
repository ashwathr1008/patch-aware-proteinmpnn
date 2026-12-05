# Final-report held-out inference repeat

This bundle repeats the **main 149-feature experiment** from evidence snapshot
`1ee46abf130c03ba5278aea6da155162c168a45c`. It contains the 24 original selected
head checkpoints, the complete 885-pair test cohort, and its 20 parent structures.
The 173-feature experiment is exploratory and is not part of this inference
repeat. The earlier generated-sequence pilot is a separate historical experiment.

No model was trained or selected again. The report PDF and canonical prediction
tables were not changed. AlphaFold-generated parent structures are reused as
inputs, and no new AlphaFold inference was performed.

## What the fresh repeat established

On December 5, 2026, we recomputed all **14,152 frozen feature tensors** for 1,769
unique parent/sequence endpoints across eight decoding orders. We then ran all
24 saved heads and the matched frozen output projection, producing **22,125
predictions**. Fresh feature extraction took 21.28 seconds, and the complete
repeat took 53.66 seconds on an RTX 4090 Laptop GPU.

The first-run acceptance thresholds were fixed before inference and recorded in
`started.json`. Prediction comparisons used Python `math.isclose` with absolute
and relative tolerances of `1e-5`. Continuous metric differences were allowed up
to `1e-6`. Accuracy and arrangement preferences had to remain unchanged.

| Check | Observed result |
| --- | --- |
| Complete cohort and model coverage | 885 pairs for each of 24 heads and frozen |
| Arrangement preferences and accuracy | Exactly unchanged for all 25 configurations |
| Signed within-parent Spearman | Exactly unchanged for all 25 configurations |
| Every recomputed metric within its fixed tolerance | 25 of 25 configurations |
| Every prediction within the fixed score tolerance | 20 of 25 configurations |
| Largest absolute prediction difference | `1.7642974853515625e-5` |
| Largest absolute regression MAE difference | `7.866466111838832e-8` kcal/mol |
| Largest absolute difference in any recomputed metric | `2.132633986073884e-7` |

Five whole-chain ranking fits exceeded the strict per-prediction tolerance.
Consequently, the fresh run's recorded strict status is **`failed`**, despite all
metric checks passing. The tolerance was not relaxed. This is not a claim of
bitwise or exact-score reproduction. The differences do not change the report's
displayed results or any arrangement decision.

The [per-configuration comparison](evidence/fresh_gpu_20261205/comparison.csv)
and [complete run record](evidence/fresh_gpu_20261205/repeat.json) preserve both
successful checks and strict failures. The
[compressed predictions](evidence/fresh_gpu_20261205/predictions.csv.gz) retain
every repeated score, original score, and difference. Decompression reproduces
the exact original repeat CSV bytes. The actual executed source is preserved
as [executed_replay.py](evidence/fresh_gpu_20261205/executed_replay.py). The current
entrypoint adds a threshold-manifest consistency assertion and corrects a code
comment, without changing inference or acceptance calculations.

## Repeat inference from a fresh checkout

The replay needs PyTorch, NumPy, and the pinned upstream ProteinMPNN code and
weights. It does **not** need the original 31 GiB feature cache, full training
datasets, Git LFS downloads, or a training run. All 24 head checkpoints are
ordinary repository files, totaling 5,079,402 bytes. These original checkpoint
bytes retain historical metadata, including paths, but replay does not use those
paths to locate inputs.

The recorded environment was Python 3.12, PyTorch `2.7.0+cu128`, CUDA runtime 12.8,
NumPy `2.0.2`, and NVIDIA driver 621.47. The original experiment used the same
PyTorch/CUDA versions with driver 621.01. CUDA deterministic algorithms were
enabled, TF32 was disabled, and the CUBLAS workspace setting was `:4096:8`.
The repeat also records its feature extraction batch size through the executed
script. Hardware, driver, and batch-shape effects can prevent exact float32
reproduction. CPU execution is supported by `--device cpu` but was not tested
in this repeat.

Obtain the upstream source and its supplied weights at the recorded revision:

```sh
git clone https://github.com/dauparas/ProteinMPNN.git /path/to/ProteinMPNN
git -C /path/to/ProteinMPNN checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
```

Use an environment with the recorded dependencies. For a CUDA 12.8 PyTorch wheel,
the installation commands are:

```sh
python -m pip install numpy==2.0.2
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

From this repository's root, choose a new output directory:

```sh
python -B Analysis/final_report_reproducibility/replay.py --mpnn-dir /path/to/ProteinMPNN --device cuda --output /path/to/new-repeat
```

The script verifies the source, backbone weights, bundled structures, compact
cohort, head checkpoints, and canonical reference files against recorded hashes.
It refuses to overwrite an existing output directory. It never updates original
inputs, published results, model parameters, or a feature cache. It writes
`started.json`, `predictions.csv`, and `repeat.json` into the new directory.
An exit status of 1 means at least one fixed strict comparison failed. Inspect
the per-run score and metric checks rather than treating that status as a new
scientific result or silently increasing the thresholds.

`--checkpoint` can specify the same recorded backbone checkpoint at another
location. Its required SHA-256 is
`c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd`.
The [input manifest](inputs/manifest.json) identifies the original full-cohort
hash, selected-checkpoint hashes, all canonical code hashes, and the compact
test-only derivation. The compact dataset preserves original test-pair order,
endpoint sequences, targets, families, components, and structure bytes. Only
unused parents/pairs are omitted and structure paths are made relative.

## Diagnostic using the recorded features

A separate 43.63-second diagnostic opened the original SQLite feature cache in
read-only mode and repeated the same 24 heads and frozen projection. **All 22,125
predictions and all metrics matched exactly.** Each of the 14,152 used cache rows
passed its stored checksum, and the complete selected feature tensor stream was
hashed. This identifies fresh feature extraction as the source of the score
differences, rather than changed head weights or head execution. It does not
identify which upstream numerical operation caused them.

The [diagnostic record](evidence/recorded_cache_gpu_20261205/diagnostic.json)
preserves the scope, environment, command, source hashes, and all 25 comparisons.
The selected cached feature stream and fresh feature stream have different
hashes. The full 31 GiB database was neither modified nor copied, and unused
database rows were not hashed. The published cache metadata and selected-row
stream hash identify exactly the part used by this diagnostic.

This optional diagnostic requires the historical local cache. It is not required
for a fresh checkout's end-to-end replay:

```sh
python -B Analysis/final_report_reproducibility/diagnose_recorded_cache.py --mpnn-dir /path/to/ProteinMPNN --cache /path/to/namespace/features.sqlite --output /path/to/new-cache-diagnostic
```

## Verify the published repeat without a GPU

```sh
python -B Analysis/final_report_reproducibility/verify.py
```

This standard-library verifier checks the published artifact hashes, decompresses
the complete prediction table, checks all 22,125 rows against canonical scores,
and independently recomputes errors, metrics, and strict statuses. A successful
verification means the evidence is consistent, not that the fresh run passed
every strict comparison. Its output explicitly retains the fresh run's `failed`
strict status, the 20-of-25 score result, and the 25-of-25 metric result.

The final-report baseline intervals remain supported by the separate
[saved-prediction audit](../final_report_audit/README.md). This repeat checks
inference and point metrics, not training reproducibility, uncertainty
re-estimation, new-family generalization, or prospective design performance.
