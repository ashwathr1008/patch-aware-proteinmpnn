# Supplemental expanded mixed-pool reproduction

Historical or separate workflow. Its cohort, checkpoints, schedules, and validation claims do not describe the final report's main 149-feature experiment. Commands assume execution from the repository root with the stated inputs restored. Dated deadlines, paths, allocations, and software availability are historical records.

For current findings and verification, use the [final report evidence guide](../../Documentation/Final_Report/README.md). See the [supplemental index](../README.md) for context.

## Separate expanded mixed-pool workflow

The [mixed-pool mask command](../../Code/scorer/build_masks.py) now loads the validated dataset and
requires complete pool/recorded-mask coverage before writing output. Its default
acceptance count is 30,082; another audited cohort must explicitly set
`--expected-recorded-masks`. The neighborhood rule is unchanged. Run the 34
geometry and real command-line regression tests with:
`python -S -B -m unittest discover -s Code/scorer -p "test_build_masks*.py"`.
See the [separate mixed-study conclusions](../../Analysis/experiment_registry/kirti_latest_20261130/README.md)
for the completed larger mixed-pool experiment and its remaining provenance limits.
