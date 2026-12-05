# Historical result archive

These six result directories preserve earlier development and separate solubility
investigations. They are outside the final-report entrypoint. Every archived result
file is byte-identical to its pre-move copy, including historical provenance paths.
The [archive manifest](archive_manifest.json) maps each old path to its new location
and records SHA-256 values, size, reason, and dependency-review findings.

| Directory | Historical role |
| --- | --- |
| [baseline_pilot](baseline_pilot/) | November development-only sequence generation. |
| [handoff_20261104](handoff_20261104/) | Initial patch illustration and development handoff. |
| [paired_first](paired_first/) | First controlled single-pair scoring analysis. |
| [esol_cohort](esol_cohort/) | Separate solubility-cohort investigation. |
| [structure_filter](structure_filter/) | Structure filtering for that solubility investigation. |
| [v3_family_audit](v3_family_audit/) | Earlier family-audit record. |

The midreport's same-machine sequence-repeat result is historical evidence only.
Current numerical reproducibility is documented with the final-report experiment
in [Analysis/local_heads](../../Analysis/local_heads/) and
[Analysis/final_report_audit](../../Analysis/final_report_audit/).
The expanded paired analysis and other hash-pinned dependencies remain in their
existing locations so current scientific verification continues to work.
