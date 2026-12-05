# Implementation and reproduction

The final report's main experiment trains small **149-feature stability heads on frozen ProteinMPNN**. Start with the [report evidence guide](../Documentation/Final_Report/README.md), [main results](../Analysis/local_heads/README.md), and [matched-head training instructions](scorer/README.md#matched-local-heads-with-ranking-and-regression).

## Main implementation

| Component | Source |
| --- | --- |
| Frozen decoder extraction and shared residue MLP | [scorer/predictor.py](scorer/predictor.py) |
| Whole-chain mean, ten-residue local mean, and four-head local attention | [scorer/local_heads.py](scorer/local_heads.py) |
| Corrected family split and uncertainty-screened cohort | [prepare_family_split.py](scorer/prepare_family_split.py), [prepare_local_cohort.py](scorer/prepare_local_cohort.py) |
| Main ranking/regression training and selection | [train_local_heads.py](scorer/train_local_heads.py), [portable example configuration](scorer/run_local_heads.example.json) |
| Frozen full-chain likelihood comparator | [frozen_local_baseline.py](scorer/frozen_local_baseline.py) |
| Exploratory 173-feature training | [train_swap173.py](scorer/train_swap173.py), [study protocol and results](../Analysis/swap173/README.md) |
| Published numerical verification | [Main verifier](../Analysis/local_heads/verify_published.py), [complete baseline audit](../Analysis/final_report_audit/README.md) |

The main input is 128 decoder values plus 21 residue-identity indicators. Local attention uses four heads of width 16, a residual connection, layer normalization, and local mean pooling after the shared 149→64→64 residue MLP. Ranking and regression have separate training protocols. The 173-feature extension adds output log probabilities and three distribution summaries.

Actual run configurations retain their original workstation paths. Adapt the example configuration to restored data, upstream ProteinMPNN weights, and a new output directory before retraining. The [data guide](../Data/README.md) distinguishes published evidence from files that require restoration or preparation.

## Verify without running a model

From the repository root:

```powershell
python -S -B Analysis/local_heads/verify_published.py
python -S -B Analysis/experiment_registry/build_registry.py --check
```

These checks use published tables and provenance. They do not require a GPU or download model weights. See each study's README for its verification scope.

## Recorded local environment

The historical local environment used Python 3.12.6, PyTorch 2.7.0+cu128, NumPy 2.0.2, and Matplotlib 3.9.4 on an RTX 4090 Laptop GPU. The following preserves that setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the recorded CPU alternative, install `torch==2.7.0` from `https://download.pytorch.org/whl/cpu`. Other hardware needs a compatible build. Linux/macOS environments use `.venv/bin/python`. Data preparation has [additional requirements](scorer/requirements-preparation.txt). Model setup and feature extraction are separate from the lightweight numerical checks above.

## Historical generation and patch-compatibility pilot

The [baseline runner](baseline/README.md) generates sequences using pinned vanilla and soluble ProteinMPNN checkpoints. The [patch builder](patches/README.md) constructs composition-preserving permutations, and the [controlled scorer](scoring/README.md) compares supplied arrangements with shared decoding orders. These are historical compatibility diagnostics, not the supervised stability experiment.

The original preparation and demonstration commands remain:

```powershell
.\.venv\Scripts\python.exe Code/prepare_development_data.py --data-dir Data --fetch-only
.\.venv\Scripts\python.exe Compute/psc/prepare_smoke.py --output Runs/local-vendor
.\.venv\Scripts\python.exe Code/baseline/run_baseline.py --manifest Data/development_manifest.json --mpnn-dir Runs/local-vendor/vendor/ProteinMPNN --output Results/my-baseline --samples 8 --seed 37 --temperature 0.1 --device cuda
.\.venv\Scripts\python.exe Code/patches/starter.py --pdb Data/raw/1UBQ.pdb --chain A --output Results/my-patch --seed 7 --min-patch-size 8
.\.venv\Scripts\python.exe Code/patches/visualize.py --manifest Results/my-patch/manifest.json --output Results/my-patch-figure
.\.venv\Scripts\python.exe Analysis/summarize_baseline.py --run-dir Results/my-baseline --output Results/my-baseline-summary
```

Preparation downloads and verifies inputs but does not submit a job. The baseline command performs model inference. Use new output directories. Baseline generation redesigns the selected chain without fixing residue identities or disulfides. The [expanded-patch instructions](patches/DATASET.md) and [PSC utilities](../Compute/psc/README.md) retain their original settings.

Focused implementation checks are documented beside the relevant module. The historical archive-transfer check is:

```powershell
python -m unittest discover -s Compute/psc -p test_bundle.py
```
