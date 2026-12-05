# Compute preparation and archive utilities

The final report's local stability experiments are documented in [Code/scorer](../../Code/scorer/README.md) and the [report evidence guide](../../Documentation/Final_Report/README.md). This directory retains preparation and transfer utilities at their original paths.

| Utility | Purpose |
| --- | --- |
| [prepare_smoke.py](prepare_smoke.py) | Stage pinned upstream ProteinMPNN files, weights, and a small engineering input |
| [run_smoke.py](run_smoke.py) and [smoke.sbatch](smoke.sbatch) | Historical local/Slurm engineering-run entry points |
| [prepare_swaps.py](prepare_swaps.py) and [swaps.sbatch](swaps.sbatch) | Stage the separate frozen swap-scoring workflow |
| [bundle.py](bundle.py) | Pack, verify, and extract run archives with file hashes |
| [Collect-PscRun.ps1](Collect-PscRun.ps1) | Retrieve a terminal PSC run and verify its archive |
| [test_bundle.py](test_bundle.py) | Archive integrity and extraction checks |

The Slurm templates and collector retain historical account, path, and deadline settings. Inspect and configure them before reuse. Their presence does not establish current cluster availability or access. Preparation, model execution, job submission, and archive verification are separate operations.

Run the archive utility checks from the repository root:

```powershell
python -m unittest discover -s Compute/psc -p test_bundle.py
```

These tests check archive behavior, not the final model's scientific reproducibility. The [November 4 PSC record](../../Supplemental/compute/psc_20261104.md) preserves the original jobs, failures, hardware observations, and retrieval history. Historical generation-repeat claims are confined to that archive and the archived midreport.
