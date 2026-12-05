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

## Repeat model inference

The [main 149-feature inference replay](../Analysis/final_report_reproducibility/) bundles the held-out inputs and 24 selected heads. Its workflow re-extracts ProteinMPNN features and evaluates every head plus frozen ProteinMPNN on the same 885 test pairs. This checks inference from saved weights, separately from numerical table verification and retraining. The bundle records its environment, tolerances, provenance, and outcome.

## Recorded local environment

The historical local environment used Python 3.12.6, PyTorch 2.7.0+cu128, NumPy 2.0.2, and Matplotlib 3.9.4 on an RTX 4090 Laptop GPU. The following preserves that setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the recorded CPU alternative, install `torch==2.7.0` from `https://download.pytorch.org/whl/cpu`. Other hardware needs a compatible build. Linux/macOS environments use `.venv/bin/python`. Data preparation has [additional requirements](scorer/requirements-preparation.txt). Model setup and feature extraction are separate from the lightweight numerical checks above.

## Supplemental workflows

The [supplemental reproduction index](../Supplemental/README.md#reproduction-records) retains historical pilot, V2/10k, all-measured, and expanded mixed-training instructions. They use different cohorts or address engineering checks and are not current verification of the final experiment. Their implementation paths remain intact because the main scorer reuses parsing and scoring utilities.
