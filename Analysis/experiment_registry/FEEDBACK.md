# Midreport feedback: coverage and final-report actions

Audit date: November 30, 2026. This checklist distinguishes work completed after the midreport from limitations that remain. It links the frozen compatibility pilot and experimentally supervised stability studies without treating them as the same task.

| Feedback | Current status | Evidence and final-report action |
| --- | --- | --- |
| Train a patch scorer; Tables 1 and 2 only describe a frozen baseline | **Addressed by completed experiments** | The [screened comparison](../local_heads/README.md) trained 24 primary ranking/regression fits. The [all-measured comparison](../full_local_heads/README.md) contains 12 regression fits, including the six original whole-chain fits and six new local fits. These are 36 distinct primary corrected-split fits, not 42. Kirti's separately reported CV includes learned heads as well. Present these supervised results as the main stability evidence; training was completed, but a consistent local-readout advantage was not established. |
| Temper the 84/85 native-preference framing | **Addressed in the current analysis index and reporting guidance; historical drafts remain archived** | Native preference aligns with ProteinMPNN's sequence-prediction training objective. The 85-pair study is a compatibility control, not independent proof of experimental stability, solubility or added scorer benefit. Keep its descriptive result and explicitly state this limitation. Do not describe backbone-only score terms as measured burial energy or the residual as isolated physical coupling. |
| Handle overlapping patches with domain-level bootstrap | **New analysis added from saved predictions** | The [native patch audit](native_patch_audit/README.md) resamples seven intact source domains, retaining their patches, shuffles, decoding orders and both checkpoints together. It adds clustered intervals without new model scoring. The later stability component bootstraps are separate analyses and did not previously resolve this request. |
| Preserve reproducibility hygiene | **Retained and extended** | Existing numerical bundles and pinned protocols remain unchanged. The registry adds exact source snapshots, artifact status, hashes and portable verification. Missing Kirti raw run artifacts remain explicit rather than being reconstructed as if observed. |
| Preserve decomposition and zero-contribution checks | **Verified on saved outputs** | All 170 checkpoint/pair decomposition rows satisfy ΔF−ΔU−R = 0 and zero outside-patch unconditional contribution. These establish arithmetic/control consistency, not a physical interpretation of the residual. |

## New uncertainty result for the original compatibility benchmark

Both checkpoints prefer the original in **84/85 pairs (98.8235%)** using order-averaged full-chain NLL gaps. The pair-weighted preference interval from 10,000 domain-bootstrap draws (seed 137) is **[95.3846%, 100%]**. This ratio gives domains with more recorded pairs more weight.

Giving each source domain equal weight instead yields **97.1429%**, with interval **[91.4286%, 100%]**. These are distinct estimands, not competing calculations of one statistic. Both keep dependent pairs together. Only seven domains support these intervals, and the near-ceiling preference limits what the resampling distribution can reveal. Neither interval is a confidence interval for experimental stability prediction.

The current score/summary tables contain **seven source domains and seven groups**, one per source. The historical run record and some prose say six groups. The audit records the discrepancy and explicitly resamples the seven observed source domains; it does not rewrite the old run record or pretend the metadata always agreed.

## What remains before final submission

1. Replace the midreport's frozen-only main results with the completed supervised experiments, while retaining the compatibility controls as context.
2. Use the [central results table](RESULTS.md) to keep cohorts, feature definitions, objectives, metrics and seed aggregation distinct. Do not combine differently defined accuracy/Spearman intervals.
3. Incorporate the [latest conclusions](kirti_latest_20261130/README.md): all ten CV tables now have verified predictions and matching paired uncertainty; the larger mixed experiment also has 24 completed reported fits with verified test results. Obtain the [remaining provenance](ARTIFACT_REQUEST.md) or explicitly disclose its limits. This does not require new training.
4. Assemble the final report/poster around the measured outcomes: output-derived features help relative to A149, but patch locality and the larger mixed pool do not establish consistent advantages. The mask command is fixed and tested on the analysis branch, with [PR #8](https://github.com/ashwathr1008/patch-aware-proteinmpnn/pull/8) targeting Kirti's branch.

Repository cleanup begins with the current index and explicit historical labels. Keep source bundles, frozen protocols and original result paths stable so existing hashes and reproduction commands remain meaningful.
