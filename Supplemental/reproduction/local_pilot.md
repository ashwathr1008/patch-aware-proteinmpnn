# Historical local generation and compatibility commands

Historical or separate workflow. Its cohort, checkpoints, schedules, and validation claims do not describe the final report's main 149-feature experiment. Commands assume execution from the repository root with the stated inputs restored. Dated deadlines, paths, allocations, and software availability are historical records.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

## Historical generation and patch-compatibility pilot

The [baseline runner](../../Code/baseline/README.md) generates sequences using pinned vanilla and soluble ProteinMPNN checkpoints. The [patch builder](../../Code/patches/README.md) constructs composition-preserving permutations, and the [controlled scorer](../../Code/scoring/README.md) compares supplied arrangements with shared decoding orders. These are historical compatibility diagnostics, not the supervised stability experiment.

The original preparation and demonstration commands remain:

```powershell
.\.venv\Scripts\python.exe Code/prepare_development_data.py --data-dir Data --fetch-only
.\.venv\Scripts\python.exe Compute/psc/prepare_smoke.py --output Runs/local-vendor
.\.venv\Scripts\python.exe Code/baseline/run_baseline.py --manifest Data/development_manifest.json --mpnn-dir Runs/local-vendor/vendor/ProteinMPNN --output Results/my-baseline --samples 8 --seed 37 --temperature 0.1 --device cuda
.\.venv\Scripts\python.exe Code/patches/starter.py --pdb Data/raw/1UBQ.pdb --chain A --output Results/my-patch --seed 7 --min-patch-size 8
.\.venv\Scripts\python.exe Code/patches/visualize.py --manifest Results/my-patch/manifest.json --output Results/my-patch-figure
.\.venv\Scripts\python.exe Analysis/summarize_baseline.py --run-dir Results/my-baseline --output Results/my-baseline-summary
```

Preparation downloads and verifies inputs but does not submit a job. The baseline command performs model inference. Use new output directories. Baseline generation redesigns the selected chain without fixing residue identities or disulfides. The [expanded-patch instructions](../../Code/patches/DATASET.md) and [PSC utilities](../../Compute/psc/README.md) retain their original settings.

Focused implementation checks are documented beside the relevant module. The historical archive-transfer check is:

```powershell
python -m unittest discover -s Compute/psc -p test_bundle.py
```
