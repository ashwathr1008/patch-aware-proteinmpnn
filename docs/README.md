# Proposed follow-up experiments

[AlphaFold2 full-test swap specification](AlphaFold2_Full_Test_Swap_Experiment_Spec.md) is a retained proposal for structural analysis of the 885 held-out swaps. It describes variant-specific predictions and tests of local backbone change.

**No AlphaFold2 inference results from this proposal are included in the final report.** The report uses dataset-supplied AlphaFold parent backbones as shared inputs to ProteinMPNN. That use is distinct from predicting each variant or training a stability head on AlphaFold representations.

Use the [final report](../Documentation/Final_Report/Final_Report.pdf) and [evidence guide](../Documentation/Final_Report/README.md) for completed findings. The [main 149-feature experiment](../Analysis/local_heads/README.md) and [complete frozen-baseline comparisons](../Analysis/final_report_audit/README.md) provide the numerical evidence. Other historical plans are indexed in [Planning](../Planning/README.md).

The proposal's therapeutic motivation is an application hypothesis. The completed assay evaluates folding stability, without testing target binding, preserved function, or prospective design success.
