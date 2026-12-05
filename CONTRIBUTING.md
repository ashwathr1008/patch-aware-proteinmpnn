# Team workflow

Start each work session from an updated `main`, then create a branch:

```bash
git switch main
git pull --ff-only
git switch -c kirti/patch-controls
```

Choose your own branch name. Stage the intended files, inspect the changes, and push:

```bash
git status --short
git add Code/ Data/ Analysis/
git diff --cached
git commit -m "Describe the concrete change"
git push -u origin HEAD
```

Open a pull request into `main` and have another teammate review it when possible. Write what changed, how it was checked, and any remaining limitation. Avoid force-pushing shared branches and coordinate before editing the same report section.

For each experiment, record input identifiers, protein/homology grouping, code/model versions, configuration, seeds, outputs, failures and runtime. Keep related patches/variants in the same split. Label exploratory results and distinguish predicted compatibility from measured biological outcomes.

Large inputs, downloaded model weights, raw output folders and private local configuration are generally ignored or managed through Git LFS. Reviewed experiment bundles, including the published `Results/swap173-20261201` checkpoints, are deliberate exceptions. Put reviewed figures and tables in `Analysis/` with their generating code and provenance. Stage specific experiment files rather than entire `Runs/` or `Results/` trees.

For changes to report navigation or saved stability results, run the numerical checks from the repository root:

```bash
python -B Analysis/local_heads/verify_published.py
python -B Analysis/final_report_audit/verify_published.py
python -B Analysis/final_report_reproducibility/verify.py
```

The [current reproducibility guide](Analysis/final_report_reproducibility/README.md) distinguishes these numerical checks from model inference and full retraining. Historical pilot checks must not be presented as evidence that the final-report models were reproduced.

These checks use published predictions and Python's standard library. They do not train models or require GPU access. The [report guide](Documentation/Final_Report/README.md) distinguishes the main 149-feature study from the exploratory 173-feature extension and separate cohorts.

Keep hash-pinned experiment artifacts and source snapshots at their recorded paths. Add dated follow-up analyses alongside them, with a source manifest, rather than silently rewriting historical protocols or changing reported model selection. Update the report manifest when a delivered PDF, source archive, or referenced evidence file changes.

The historical infrastructure check is:

```bash
python -m unittest discover -s Compute/psc -p test_bundle.py
```

The archive source-symlink test may skip on Windows without symlink privileges. Model execution is a separate check and requires a compatible PyTorch environment.
