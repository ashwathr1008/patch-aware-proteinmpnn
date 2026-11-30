# Common swap benchmark: our heads and ThermoMPNN-D

**November 29 follow-up:** this folder preserves the earlier 23-parent benchmark.
The separate [corrected-cohort comparison](../thermompnn_corrected/README.md)
evaluates the fixed released models on the corrected 21-parent test cohort.
Its [overlap audit](../thermompnn_overlap/README.md) finds every corrected test
parent in the authors' published training/validation partitions, while exact
checkpoint-specific membership remains unverified. That audit covers the
corrected cohort; it does not certify the complete older cohort below.

## Goal and current status

Compare predictions against **experimental DDG**, on identical composition-preserving sequence pairs and reference backbones. ThermoMPNN-D predictions are a baseline, not experimental ground truth. This folder includes a CPU-only native-model loader and parent-anchored adapter. Both the smoke check and full member-1 run completed without failures; the full run covers 1,500 pairs per mode in 351.55 seconds. The checkpoint-specific overlap audit is still outstanding, so all comparisons remain descriptive. No ThermoMPNN retraining has been performed.

## Full CPU member-1 results

Score the saved full predictions without rerunning inference:

```powershell
py -3.12 -B Analysis/comparison/score_results.py --run Analysis/comparison/results/full_cpu_member1
```

The scorer verifies exact shared pair coverage and experimental targets, and recomputes our head metrics to check agreement with the original results. It writes `metrics.json` and `metrics_summary.csv` into the run folder. MAE/RMSE are in kcal/mol; ranking is median within-protein Spearman.

| Model | MAE | RMSE | Ranking | Preference accuracy |
| --- | ---: | ---: | ---: | ---: |
| Our swap-only 10k | 0.5368 | 0.6917 | 0.5070 | 65.73% |
| Our mixed 10k | 0.5745 | 0.7399 | 0.4488 | 63.80% |
| ThermoMPNN-D epistatic, member 1 | 0.5226 | 0.6753 | 0.5441 | 68.33% |
| ThermoMPNN additive, member 1 | 0.6612 | 0.8732 | 0.5082 | 65.73% |
| Always predict zero DDG | 0.6145 | 0.8139 | undefined | 50.00% tie credit |

The paired bootstrap resamples the 19 inherited homology groups 5,000 times with seed 137. Our swap-only MAE minus epistatic MAE is +0.0142 kcal/mol, with a 95% percentile interval of [-0.0155, +0.0497]; it crosses zero. This supports similar performance on this benchmark rather than a clear separation. Our swap-only MAE minus additive MAE is -0.1244, interval [-0.1901, -0.0604]. Bootstrap uncertainty does not resolve possible training overlap or training-seed variability. Preference accuracy excludes exactly zero experimental effects and awards half credit to exactly zero predictions; the saved report gives the eligible count.

The existing common test contains **1,500 swaps from 23 held-out parents**. Its labels have already been inspected when comparing our two heads, so it is an existing benchmark, not a fresh blind final test. Do not tune models or thresholds on it. A new independently held-out protein/family set is required for a fresh confirmation after model selection.

## What is already available

| Item | File |
| --- | --- |
| Frozen comparison rules and outstanding gates | [protocol.json](protocol.json) |
| Reproducible input exporter | [prepare_inputs.py](prepare_inputs.py) |
| All common sequence pairs, experimental labels, mutation codes, and current head predictions | `inputs/common_swap_test.csv` |
| Original parent sequences, residue mappings, structure paths and hashes | `inputs/parents.json` |
| Exact backbones copied from the prepared 10k dataset | `inputs/structures/*.pdb` |
| Source data/result hashes and model registry | `inputs/provenance.json` |
| One row per parent to fill during the checkpoint-specific overlap audit | `audit/thermompnn_overlap.csv` |
| Existing heads' metrics on these same examples | `results/current_heads.json` |
| CPU loader, alignment checks and native mutation predictions | [cpu_adapter.py](cpu_adapter.py) |
| Explicitly bounded CPU inference runner | [infer_cpu.py](infer_cpu.py) |
| Dependency setup and installed versions/paths | [setup_cpu.py](setup_cpu.py), `runtime/dependency_report.json` |
| Native-equivalence and label-independence tests | [test_cpu_adapter.py](test_cpu_adapter.py) |
| Verified four-pair run, checkpoint hashes and predictions | `results/cpu_smoke/run_record.json`, `results/cpu_smoke/predictions.csv` |

Generate or verify these files from the repository root:

```powershell
py -3.12 Analysis/comparison/prepare_inputs.py
```

Re-running the exporter checks existing artifacts against their sources. It refuses to overwrite a conflicting edited overlap audit or other generated file. Keep completed external audit work in a separate versioned file or choose a new output folder with `--output`.

## Inputs we still need before a defensible ThermoMPNN-D comparison

1. **Checkpoint training-recipe evidence.** Source revision `df9a75aaddb674a7c4c193005031fc0536d325fb` and released member-1 checkpoints are now configured and hash-recorded in `results/cpu_smoke/run_record.json`. All six released files passed safe checkpoint deserialization checks. The exact supervised split/augmentation provenance for these released weights remains to be verified. Choose member 1 or a declared 1/2/3 ensemble before full evaluation; do not select members on test performance.
2. **Checkpoint-specific split evidence.** Obtain its supervised training and validation parent sequences and split membership, including source sequences used in augmentation or earlier supervised stages. An author's generic dataset split is insufficient if the downloaded checkpoint used another fold or training recipe.
3. **Overlap audit.** Match our parents and both pair sequences against those supervised sets, and check homologues with a named alignment method and explicit identity/similarity and coverage thresholds. Record exact-overlap and homology-overlap evidence in the audit. `unknown` is not evidence of no overlap. Our inherited global edit-similarity groups cannot automatically certify novelty relative to another model's training set.
4. **Verified prediction adapter.** Check the selected checkpoint's vocabulary, residue indexing, WT sequence, chain mapping, single/double-mutant support, units and sign. Produce the two parent-anchored predictions needed for every row, without changing the experimental labels.
5. **One complete prediction file per model.** Required columns: `pair_id`, `model_id`, `predicted_ddg_kcal_mol`, `status`, `failure_reason`. Record failed/unsupported predictions explicitly. Do not replace failures with zeros. Also retain the two native parent-anchored scores for ThermoMPNN-D so subtraction can be audited.
6. **Coverage-aware scoring and uncertainty.** Join by pair ID, require identical targets, and report total attempted/succeeded/failed counts. Compare models on the same complete-case set, with exclusions and full-set coverage disclosed. Report MAE, RMSE, per-protein Spearman and its median, and sign preference accuracy. Use paired bootstrap resampling of parent/homology groups for uncertainty in between-model differences; pairs from a protein are correlated. Our multi-seed repeats and that uncertainty analysis remain outstanding.

## Match the swap prediction target

Many rows compare mutant arrangement A with mutant arrangement B, while the PDB sequence is their original parent W. `wt_to_reference` and `wt_to_variant` list actual one-based observed-sequence substitutions relative to W; `WT` means no substitution and has anchored DDG exactly zero. The parent file includes explicit PDB residue mappings; do not assume those sequence indices equal PDB residue IDs.

When the baseline reports positive-destabilizing native effects relative to W, adapt it as:

```text
DDG(A -> B) = predicted_DDG(W -> B) - predicted_DDG(W -> A)
experimental target = measured_dG(A) - measured_dG(B)
```

Use the same original parent backbone for both baseline predictions, and use zero for W itself. In epistatic mode, two-mutation endpoints use the native Siamese double-mutant forward; one-mutation endpoints use that same checkpoint's native single-mutation path with a zero second embedding. This avoids mixing two differently calibrated checkpoints inside one anchored difference. In additive mode, the single-mutant checkpoint predicts each constituent effect and these are summed. Do not pass an A-to-B mutation string to a WT-PDB parser if its reference identities do not match that PDB. Document this as a **parent-anchored difference adaptation**, rather than claiming it is the model's native prediction conditional on the mutant A background. The two-site swap task and interaction/epistasis prediction are related but not identical; a good swap ranking alone does not establish accurate epistatic coupling.

## CPU setup and inference commands

All commands run from the project root. New code, small installed dependencies, runtime reports and inference outputs stay under `Analysis/comparison/`. The cloned `ThermoMPNN-D/` checkout is read-only and remains unmodified. PyTorch and NumPy are reused from the existing environment/local package cache; OmegaConf, PyYAML and their small dependency are installed under `.deps/`. No CUDA packages, Lightning trainer, W&B, pandas, BioPython or full training environment are required for this inference path.

```powershell
py -3.12 -B Analysis/comparison/setup_cpu.py --install --inspect-checkpoints
py -3.12 -B Analysis/comparison/test_cpu_adapter.py -v
```

The loader imports the native model classes directly and extracts the exact upstream `parse_cfg` function without importing its training entry point. Checkpoints use `torch.load(..., weights_only=True, map_location="cpu")`, followed by strict model-state loading. Models run frozen, in evaluation mode, under `torch.no_grad()`, with zero coordinate noise. Native all-visible decoder context is preserved; our head's eight autoregressive orders are not imposed on this different baseline. The native forward's required DDG argument is filled with zeros, never experimental labels; a test checks that neither native forward reads it.

For another small smoke run, use a fresh output directory:

```powershell
py -3.12 -B Analysis/comparison/infer_cpu.py --limit 4 --mode both --members 1 --output Analysis/comparison/results/cpu_smoke_repeat
```

To explicitly run all frozen test pairs later, with the published script's default member 1:

```powershell
py -3.12 -B Analysis/comparison/infer_cpu.py --all --mode both --members 1 --output Analysis/comparison/results/cpu_full_member1
```

Alternatively, declare an ensemble with `--members 1 2 3` and a separate output folder. Predictions are averaged across the declared members. The CLI requires either `--limit N` or `--all`; it never starts the full benchmark implicitly. Unknown overlap is recorded as **descriptive only** in every run. Numerical checks cover the native fast double-mutant helper, native single-mutant table, zero/single/double endpoints, batching tolerance, A/B sign reversal, label independence and unchanged weights.

Each run saves `predictions.csv` with both parent-anchored scores, their difference and individual ensemble predictions; `failures.json` with explicit failures; and `run_record.json` with source/checkpoint/input hashes, CPU settings, runtime and verification flags. No stability-threshold, residue-distance or optional disulfide-penalty postprocessing is applied. `--batch-size` and `--threads` control CPU resource use. No model metrics are computed automatically by this adapter; coverage, overlap and final scoring remain separate benchmark work.

## Preserve the test set and published model behavior

The official inference script defaults to retaining stabilizing predictions and uses a distance filter for double-mutant modes. Configure inference or the adapter to attempt **every required test member**, including destabilizing changes and more distant site pairs; never silently alter the cohort using those defaults. Audit supported cases and failures. Use the published checkpoint in evaluation mode, preserve its documented inference protocol, record any randomness, and do not transplant our autoregressive decoding-order implementation into the baseline.

We already have a CPU-device patch helper at [Code/baseline/patch_thermompnn_device.py](../../Code/baseline/patch_thermompnn_device.py). It checks expected source text and records a patch hash. Verify it against the selected upstream revision; do not assume it applies or run it blindly. A device-only patch must not change predictions, weights or mutation mapping.

## Choose the claim before running

| Comparison | Required condition | Defensible interpretation |
| --- | --- | --- |
| Existing pretrained checkpoint, overlaps unknown | Record unknown overlap honestly | Descriptive baseline only; cannot claim unseen-protein superiority. |
| Existing pretrained checkpoint, shared unseen cohort | Audit the checkpoint-specific train/validation sets and exclude overlapping proteins/families using a declared policy | Off-the-shelf prediction benchmark; training data and budgets still differ. |
| Architecture/training-strategy comparison | Retrain under matched permitted parent/family partitions, comparable supervision and tuning budgets; validate only on validation groups | Controlled comparison of the declared recipes. A native WT-mutant loss versus our pair-difference loss must be documented or matched explicitly. |

If overlap exclusions reduce the 1,500-row test, freeze a new eligible ID list, report why every row was excluded, and rescore **all** models on that same list. Do not pick the easiest subset based on predictions. Prefer a new external cohort unseen by both methods for confirmation; arbitrary new swaps need actual experimental labels to support accuracy claims.

## Primary sources

- [Official ThermoMPNN-D repository and inference instructions](https://github.com/Kuhlman-Lab/ThermoMPNN-D): checkpoints/configuration, inference modes and output filtering.
- [Dieckhaus and Kuhlman, Protein Science, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11659742/): MegaScale double-mutant training, augmentation, split variants and evaluation limitations.
- [Authors' released study data](https://zenodo.org/records/13345274): starting point for split evidence; verify correspondence to the exact downloaded checkpoint.
# Expanded swap-only training experiments

For 29,631 training swaps, fixed prior validation/test examples, early stopping and validation-only hyperparameter selection, see [training_experiments/README.md](training_experiments/README.md). This workflow is separate from ThermoMPNN inference and keeps new code, data and outputs under this comparison directory.

