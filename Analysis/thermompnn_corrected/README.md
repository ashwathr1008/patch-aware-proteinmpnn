# ThermoMPNN on the corrected test cohorts

**Status: completed and independently verified from published tables.** Both
fixed member-1 models produced all 1,500 predictions, with no mapping or inference
failures (3,000 rows total; 297.641 seconds on CPU). This benchmark leaves
all existing head experiments and the earlier ThermoMPNN comparison unchanged.
The [protocol](protocol.json) and test inputs were frozen before this inference.
No ThermoMPNN model is retrained, and no ensemble member is selected using test
performance.

The primary cohort is the original corrected **1,500 test swaps from 21 parents
in eight HSSP families/components**. The screened **885 swaps from 20 parents**
are an exact subset, with identical sequence pairs and experimental targets.
One inference pass on the larger set therefore supplies both comparisons.
The full-cohort table compares the twelve regression fits (six original
whole-chain fits and six local fits). The screened table compares all 24
resolved-cohort fits and their frozen ProteinMPNN reference. These two training
cohorts remain distinct.

**Interpretation is descriptive.** The [overlap audit](../thermompnn_overlap/README.md)
found all 21 full-cohort parents in the authors' published partitions: 15 in
`train_ptmul` and six in validation, covering 1,311 and 189 test pairs respectively.
For the screened subset the corresponding counts are 15/5 parents and 780/105
pairs. Both measured endpoint sequences occur in the published archive for
1,473/1,500 full pairs and 876/885 screened pairs. These are published-source
matches, not proof of the exact released checkpoint's training membership:
checkpoint-specific split manifests and augmentation provenance remain
unverified. A clean external or unseen-protein claim is unsupported.

The full-cohort results below reproduce every existing head metric. Head MAE
is mean ± sample SD over the three prespecified seeds; each released baseline
is one fixed checkpoint. The displayed RMSE, accuracy and Spearman values are
also means across seeds for fitted heads.

| Model, full cohort | MAE (kcal/mol) | RMSE | Family accuracy | Median parent Spearman |
| --- | ---: | ---: | ---: | ---: |
| Swap whole-chain, validation selected | 0.5486 ± 0.0031 | 0.7186 | 66.54% | 0.343 |
| Swap local mean | 0.5418 ± 0.0082 | 0.7187 | 67.73% | 0.427 |
| Swap local attention | 0.5589 ± 0.0232 | 0.7332 | 65.85% | 0.353 |
| Mixed whole-chain | 0.6095 ± 0.0130 | 0.8084 | 65.61% | 0.369 |
| ThermoMPNN-D, member 1 | 0.4997 | 0.6598 | 72.78% | 0.590 |
| Additive ThermoMPNN, member 1 | 0.6320 | 0.8530 | 72.28% | 0.530 |
| Zero ΔΔG | 0.5958 | 0.7866 | 50.00% | undefined |

The predeclared primary contrast, validation-selected whole-chain MAE minus
ThermoMPNN-D MAE, is **+0.04883 kcal/mol**, paired 95% interval
**[+0.00673, +0.10812]**. ThermoMPNN-D has the smaller error in this comparison;
the interval does not resolve the supervision-overlap limitation above.
Local mean has a smaller observed test MAE than whole-chain but was not the
validation-selected architecture.

On the screened 885-pair subset, ThermoMPNN-D has MAE **0.5696** and family
accuracy **77.95%**; additive ThermoMPNN has **0.6747** and **76.78%**.
The screened validation-selected regression whole-chain head has MAE
**0.6684 ± 0.0040** (difference from ThermoMPNN-D **+0.09880**, pointwise 95%
interval **[+0.05077, +0.17022]**). The validation-selected ranking local-attention
head has accuracy **72.43% ± 1.33 percentage points**; its accuracy difference
from ThermoMPNN-D is **−5.51 percentage points**, interval **[−11.66, +0.40]**.
The frozen ProteinMPNN reference has accuracy **74.61%**. Full results for all
24 screened fits, including other ranking architectures, remain in
[metrics_summary.csv](metrics_summary.csv), with every planned comparison in
[contrasts.csv](contrasts.csv) and full precision in
[results_summary.json](results_summary.json). These are separate cohorts and
training experiments; their raw MAEs are not a controlled comparison of filtering.

Both released member-1 models are fixed in advance: the ThermoMPNN-D epistatic
checkpoint and the single-mutant ThermoMPNN additive comparator, at upstream
revision `df9a75aaddb674a7c4c193005031fc0536d325fb`. The same original parent
backbone and sequence W anchor each endpoint:

```text
prediction(A → B) = predicted_DDG(W → B) − predicted_DDG(W → A)
experimental target = measured_dG(A) − measured_dG(B)
```

This parent-anchored subtraction is not the native prediction conditional on a
mutant A background. The epistatic checkpoint uses its native double-mutant
forward and its native single-endpoint path; the additive comparator sums its
native single-mutant effects. The original [CPU adapter](../comparison/cpu_adapter.py)
is imported unchanged. Models remain frozen, with native decoder masks and zero
coordinate noise. Experimental labels are stripped from adapter inputs. No
stability threshold, distance cutoff, or disulfide penalty filters the test set.

Every pair is attempted in both modes. Mapping or inference failures remain
explicit in `failures.json`; they are never replaced by zero. If failures occur,
all models are compared on the same intersection of successful predictions,
with exclusions and intended/full coverage disclosed.

MAE/RMSE use kcal/mol and are available only for calibrated regression and
ThermoMPNN predictions. Ranking-head scores and frozen ProteinMPNN log
probabilities have no energy-calibrated MAE. Ranking accuracy averages pairs
within parents, parents within HSSP families, then families equally, with half
credit for prediction ties within `1e-8`. Within-parent Spearman requires at
least 20 contrasts and nonconstant values. All three head seeds are reported
and averaged; the one released member has no fitted-seed standard deviation.

The primary contrast is full-cohort validation-selected regression MAE minus
ThermoMPNN-D MAE. Paired intervals resample eight corrected components, retain
all model/seed predictions and nested families, and use 10,000 draws with seed
137. The 95% intervals are pointwise, with no multiple-comparison adjustment.
They are conditional on these fits and member-1 checkpoints, not full
uncertainty over training or released ensemble members.

Twelve pairs from one parent are shared with the older benchmark. All 24
mode/pair rows pass the predeclared `1e-6` absolute/relative comparison for both
endpoint scores and final differences. No complete endpoint/pair row is bitwise
identical; the maximum difference in a final prediction is `7.75e-7` kcal/mol.
This runtime uses PyTorch 2.7.0 on CPU; the older run used PyTorch 2.15.0 on CPU.
The differences are recorded explicitly, and the old results remain unchanged.
The existing five real-checkpoint adapter tests passed before inference,
including parity with official double-mutant and single-mutant helpers; four
new data tests check anchoring, truth validation, label independence and failure
coverage. [native_validation.json](native_validation.json) records the native
test evidence, and [verification.json](verification.json) records the successful
portable verification.

Checkpoint-specific overlap evidence is maintained separately under
[`Analysis/thermompnn_overlap`](../thermompnn_overlap/). Unknown means unknown.
The final report snapshots that audit, including known overlap or unresolved
checkpoint links. These already inspected data and differing supervised
training histories do **not** support a clean external-validation claim.

To reproduce after restoring the pinned source/checkpoints and the indicated
small dependency directory, use a fresh run output:

```powershell
python -B Analysis/thermompnn_corrected/prepare_inputs.py
python -B -m unittest discover -s Analysis/thermompnn_corrected -p "test_*.py" -v
python -B Analysis/thermompnn_corrected/infer_cpu.py --repo Runs/vendor/ThermoMPNN-D --deps Runs/thermompnn-runtime-20261129/deps --all --output Analysis/thermompnn_corrected/results/member1_repeat
python -B Analysis/thermompnn_corrected/publish_results.py --run Analysis/thermompnn_corrected/results/member1_repeat --overlap-summary Analysis/thermompnn_overlap/summary.json
```

Publication preserves anchored predictions, failures, input/structure mappings,
source/checkpoint hashes, metrics and paired comparisons. Its verification needs
only the committed input/prediction tables, the preserved prior result bundles,
and Python's standard library:

```powershell
python -B Analysis/thermompnn_corrected/verify_published.py
```

It does not require Torch, model checkpoints, the upstream checkout, full raw
datasets, or GPU access. JSON and the new CSVs use LF line endings before hashing.
