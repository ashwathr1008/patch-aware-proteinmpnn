# Figures

The spec's required family plot, in four instances. Each ships `.pdf`, `.png`, the exact
plotting `.csv`, and a `.json` of the bootstrap summaries. Built by `../family_plot.py`.

Panel A: one row per test family or component, sorted by the full-pool local effect, both
heads against their reference as connected points with a zero line. Panel B: the locality
contrast in the same row order, each seed marked and their mean. An overall row carries the
primary estimate and its paired family-bootstrap interval (10,000 draws, resampling whole
families). Absolute references and pair/parent counts sit alongside each row, because a
two-point gain means something different at 55% than at 91%.

| File | Cohort | Objective | Reference |
|---|---|---|---|
| `bounded_rank` | pilot's 885 held-out swaps, 8 families | ranking | frozen ProteinMPNN |
| `bounded_mae` | same | regression | zero-ΔΔG predictor |
| `cv55_rank` | 55-component grouped CV, out-of-fold | ranking | frozen ProteinMPNN |
| `cv55_mae` | same | regression | zero-ΔΔG predictor |

## What they show

| Contrast | 8 families | 55 components |
|---|---|---|
| local − whole (ranking) | **+0.0140** CI [−0.0403, +0.0643] | **−0.0024** CI [−0.0118, +0.0088] |
| local − whole (MAE, kcal/mol) | +0.0241 CI [−0.0444, +0.1010] | +0.0180 CI [−0.0083, +0.0455] |
| local − frozen (ranking) | +0.0018 CI [−0.0700, +0.0744] | −0.0050 CI [−0.0134, +0.0031] |
| local − zero (MAE) | +0.1536 CI [+0.1052, +0.2001] | +0.4836 CI [+0.3846, +0.5822] |

The locality interval is **five times tighter** on 55 components than on 8 families
(0.021 against 0.105), and the eight-family point estimate of +0.0140 falls outside it. The
sign flip between the two is what an underpowered design looks like from the inside, not a
disagreement between cohorts.

Both heads beat the zero-ΔΔG predictor by a wide margin on energy and neither beats frozen
ProteinMPNN on ranking. Whether the readout pools the patch or the whole chain does not
matter either way.

## Conventions

Higher is better in both metrics: MAE differences are inverted once, in `gain()` and
`locality()`, so "right is better" holds in every panel. Colours are slots 1 and 2 of the
validated categorical theme in fixed order — CVD separation ΔE 26.6 (protan), normal-vision
ΔE 35.2. The orange slot sits at 2.88:1 against white, below the 3:1 line, so identity is
also carried by marker shape and every row is directly labelled, with the plotting CSV as
the table view.
