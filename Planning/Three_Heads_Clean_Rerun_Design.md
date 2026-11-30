# Clean re-run of the three readout heads: design

**Status:** design, approved 2026-11-29. Supersedes the bounded design in
`Patch_Scorer_Full_Mixed_Experiment_Spec.md` as the project's primary experiment.
Target: final report, 2026-12-06.

## Intent

Two campaigns already ran the three readout heads across the full 84-family cohort
with grouped cross-validation (`~/work/runs/th-cv`, `~/work/runs/th-cv-nested`,
25 November). Between them they answer every question the project set out to ask.
The problem is not the result. It is that neither campaign left a provenance record,
so nothing on disk proves which feature tensor or which flags produced which number,
and the most interesting finding rests on the difference between two runs whose only
documented distinction is a filename.

This re-run fits nothing new. It re-executes both campaigns under one driver
invocation per width, with a recorded configuration, so that three findings become
citable instead of inferred.

### What the existing runs found

Median per-domain Spearman over 199 eligible domains, out-of-fold, three seeds:

| Head | 149 channels | 173 channels |
| --- | ---: | ---: |
| Frozen ProteinMPNN (no fit) | 0.5010 | 0.5010 |
| `whole_chain_mean` | 0.3554 | 0.4839 |
| `local_mean` | 0.3361 | 0.4816 |
| `local_attention` | 0.3224 | 0.4552 |

Prespecified contrasts at 173 channels, family bootstrap over 84 families,
10,000 draws:

| Contrast | Difference | 95% CI | Sign test |
| --- | ---: | --- | ---: |
| `whole_chain_mean` vs frozen | +0.0051 | [−0.0047, +0.0147] | p = 0.78 |
| `local_mean` vs `whole_chain_mean` | **−0.0230** | **[−0.0335, −0.0130]** | **p = 6.5e−05** |
| `local_attention` vs `local_mean` | +0.0050 | [−0.0058, +0.0164] | p = 0.48 |

1. **Locality does not help.** Restricting the readout to the patch and its eight
   nearest neighbours is flat at 149 channels (−0.0032, CI spanning zero) and
   significantly harmful at 173 (−0.0230, 61 of 84 families worse). This is the
   contrast the project exists to test, and it is the best-powered one available:
   both arms share identical features, folds, seeds and parameter count, differing
   only in a pooling mask, which `test_three_heads.py` asserts.
2. **Attention adds nothing.** Both CIs span zero.
3. **Sequence-conditioned log-probability channels are worth +0.128 Spearman** on
   `whole_chain_mean` — an order of magnitude more than locality (0.02) or
   attention (0.005), and the largest effect measured anywhere in this project.

## Correction: the existing campaigns do not need re-running

**This section supersedes an earlier draft of this document, which claimed the two
campaigns lacked provenance. They do not.** `run()` writes
`summary["config"] = vars(args)` and `summary["runs"] = records`, so every flag and
every per-fit record was captured. Diffing the two `summary.json` config blocks shows
they differ in exactly four keys, all of them paths:

| Flag | `th-cv` | `th-cv-nested` |
| --- | --- | --- |
| `states` | `runs/fullchain/decoder_states.npy` | `runs/fullchain2/decoder_states.npy` |
| `lengths` | `runs/fullchain/lengths.npy` | `runs/fullchain2/lengths.npy` |
| `contrasts` | `runs/fullchain/contrasts.csv` | `runs/fullchain2/contrasts.csv` |
| `output` | `runs/th-cv` | `runs/th-cv-nested` |

Every hyperparameter is identical: `epochs` 60, `max_steps` 400, `patience` 10, `lr`
0.001, `weight_decay` 1e-4, `batch_size` 64, `hidden` 64, `folds` 8, `fold_seed` 7,
`seeds` 7,17,27, `max_length` 72, `bootstrap` 10000, `bootstrap_seed` 7. The
`lengths.npy` and `contrasts.csv` files are byte-identical across the two directories
(md5 `8cf424b8` and `e4db7ee1`), so the only substantive difference is the feature
tensor.

**The +0.128 channel effect is therefore already a clean within-design contrast**, and
the `B173`/`A149` re-run would reproduce numbers that already exist. It is cancelled.

What is genuinely missing is small and needs no GPU:

- **Input hashes and driver commit.** Paths were recorded, not SHA-256 digests, and
  the driver commit was not recorded. Both are recoverable now: the files are on disk
  and `train_three_heads.py` is at `eb106f7`.
- **Fold-to-family assignment.** Not written out, but deterministic from
  `fold_seed = 7` and the cohort, so it can be reproduced exactly.
- **The subgroup endpoints.** `summary.json` has no WT-restoring versus
  genuine-double split, although `predictions.csv` carries `restores_wild_type` on
  every row, so the split is recomputable offline. This matters because
  ProteinMPNN's native-sequence training makes the 14,481 WT-restoring contrasts its
  structural easy wins, and an aggregate mixing them with the 53,792 genuine doubles
  overstates every arm equally.

The remaining arms — `D-curve`, `E-capacity`, `C152` — are untouched by this
correction. They answer questions no run has answered, and they are now the whole of
the compute budget.

## Goals

- Reproduce both campaigns under one driver, one flag set, with a per-campaign
  `run_record.json` recording the feature tensor path and SHA-256, every flag, the
  fold assignment, and per-fit selected step and steps run.
- Hold everything except feature width identical across the two campaigns, so the
  value of the 24 sequence-conditioned channels becomes a measured within-design
  ablation rather than a cross-run comparison. The team already established that
  these channels help; the goal is to quantify it citably, not to retest it.
- Emit the WT-restoring and genuine-double subgroups per head alongside the
  aggregate endpoints.
- Record the decoding-order count explicitly, so the difference from the
  Ashwath protocol is documented rather than inferred.
- Produce a bridge evaluation on the 885-pair cohort so the report can explain why
  the two bundles disagree.
- Measure the data-scaling leg of the report's thesis, which no run to date supplies,
  and bound it against head capacity so a flat curve is not mistaken for a statement
  about data when it is a statement about parameters.

## Non-goals

- **The 111,900-row mixed pool.** It was the only proposed arm that varied training
  size, but it confounds size with composition — single mutants are not swaps — and
  it is the only thing here that would require Ashwath's eight-order cache. The
  `D-curve` arm answers the data question strictly better, by varying size while
  holding composition, features, folds and seeds fixed.
- **Rebuilding the 149-channel eight-order cache.** Roughly 40–50 GB; see
  Constraints.
- **Ashwath's 26,408/952/885 split as a training cohort.** 64 families against 84,
  and an 8-component bootstrap against an 84-family one. It appears only as the
  bridge evaluation below.
- New architectures, new feature definitions, or training Vani's whole-chain head.

## Anti-goals

Outcomes that would make this a failure even if every fit completes:

- A reported number that cannot be traced to a feature file hash and a flag set.
- Claiming the +0.128 channel effect from two campaigns that still differ in an
  unrecorded flag.
- Any write to `~/projects` on mail10, or filling the shared filesystem.

## Constraints

- **Compute:** mail10, three RTX 6000 Ada (48 GB each). GPU 0 was idle at design
  time; GPUs 1–2 are shared. Use `CUDA_VISIBLE_DEVICES=0`.
- **Disk:** `/` is 1.8 TB at 97%, **60 GB free and shared**. `~/projects` (223 GB)
  is off limits by instruction and must not be touched, read for space, or moved.
  The two feature tensors already exist (4.0 GB and 4.6 GB) and are reused as they
  stand, so this design adds no extraction and only megabytes of output.
- **Environment:** `~/miniconda3/envs/pampnn/bin/python` (3.12.6, numpy 2.0.2,
  torch 2.7.1+cu126), conda-forge channels only. Do not accept Anaconda ToS.
- **PSC/Bridges-2** has been in migration outage since 9 November with no return
  date inside the deadline. There is no cluster fallback; mail10 is the only
  compute.
- **Single decoding order.** Both feature tensors have 197,010 rows, which is
  2 × 98,505 contrasts — one arrangement per row, so one order. Ashwath's protocol
  averages head predictions over eight orders at evaluation. This design keeps the
  single order, because re-extracting eight would need the cache that does not fit,
  and discloses it.

## Approaches considered

1. **Reconcile by reading, then report.** Establish from source what differs
   between the two campaigns and publish with the existing numbers. No compute.
   Rejected: it leaves finding 3 resting on two unrecorded invocations, which is
   the specific weakness the re-run exists to remove.
2. **One clean re-run of both widths under one audited driver. Chosen.** A few
   GPU-hours converts the headline from inferred to measured and produces the
   provenance that a reviewer will ask for first.
3. **Verify only the 173-channel campaign** and present 149 as an unquantified
   ablation. Rejected: it discards the project's largest effect to save an evening.

Approach 2 was chosen because compute is not the binding constraint — the
25 November session completed feature extraction plus four CV campaigns in under
six hours — while provenance is the binding weakness.

## Design

### Cohort

`~/work/runs/fullchain/contrasts.csv` — **not** `~/work/inputs/swap_contrasts.csv`,
which is the upstream contrast list and carries no `d`, `row_a`/`row_b`, `family`,
`region` or `restores_wild_type` columns the driver requires. The prepared file is
byte-identical between the two campaigns (md5 `e4db7ee1`), which already establishes
that they shared a cohort; the same holds for `lengths.npy` (md5 `8cf424b8`).

`load_cohort` keeps rows with `resolved == True` and `d != 0`. Verified counts:

| Quantity | Value |
| --- | ---: |
| Contrasts in file | 98,505 |
| Resolved, non-zero effect | **68,273** |
| HSSP families | 84 |
| Domains | 208 |
| WT-restoring contrasts | 14,481 |
| Genuine double mutants | 53,792 |
| Arrangements referenced by the resolved subset | 136,546 |
| Rows in the feature tensors | 197,010 |

Arrangements are indexed by `row_a`/`row_b` into the feature tensor. Two invariants
must hold and should be asserted at load: `197,010 == 2 × 98,505` for the tensor as a
whole, and `136,546 == 2 × 68,273` for the resolved subset actually used. Both are
confirmed. This matters because a patch feature vector is a function of
(sequence, positions), not sequence alone — the native sequence belongs to every site
pair whose identities match the wild type, so a cache keyed on sequence silently
reuses rows across site pairs.

### Features

**173 channels is the project's feature set.** The team established earlier that the
sequence-conditioned log-probability channels improve prediction accuracy, and this
design treats that as settled rather than as a question. The 149-channel campaign is
retained as an **ablation**, for two reasons: it is the only thing that quantifies
what those channels are worth, and Ashwath's entire bundle is 149-channel, so it is
also the bridge that explains why his numbers sit lower than these.

Both tensors exist and are reused unchanged:

| Campaign | Role | Tensor | Shape | Channels |
| --- | --- | --- | --- | --- |
| `B173` | **primary** | `~/work/runs/fullchain2/decoder_states.npy` | (197010, 72, 173) float16 | 128 decoder state + 21 identity one-hot + 21 log-probability vector + log p(placed) + entropy + margin |
| `A149` | ablation | `~/work/runs/fullchain/decoder_states.npy` | (197010, 72, 149) float16 | 128 decoder state + 21 identity one-hot only |

Run `B173` first. If the schedule collapses, a completed `B173` alone still carries
the co-primary endpoints; a completed `A149` alone carries nothing the project wants.

### Conditional third campaign: which of the 24 channels matter

**Runs only after `B173` and `A149` have both completed.** The 24 added channels
bundle two different kinds of information, and the existing runs cannot separate
them:

- the 21-dim amino-acid log-probability vector — the full conditional distribution
- three scalar summaries — log p(placed), entropy, margin

`C152` takes channels 0–148 plus the three summaries only, as a column slice of the
`B173` tensor. No extraction, no new disk. If the summaries alone recover most of the
+0.128, the useful signal is the model's confidence rather than the distribution's
shape, which is a tidier and more transferable claim. If they do not, the
distribution matters in its own right.

Two implementation hazards, both of which confound the ablation if missed:

1. `train_three_heads.py` has no channel-subset flag. It needs a `--channels` option
   that slices on load, inside `load_cohort`, so every downstream consumer sees the
   sliced width.
2. `continuous_channels()` derives the standardization set from `width`, assuming the
   identity one-hot occupies channels 128–148 and everything above 148 is continuous.
   A slice that keeps channels 149–151 but drops 152–172 still satisfies that
   assumption; any other slice does not. Verify the standardized channel set
   explicitly rather than trusting the width arithmetic, or the ablation measures
   which channels got rescaled instead of which channels carry signal.

This campaign is optional. Cut it without hesitation if `B173` or `A149` slips.

### Data-scaling arm: `D-curve`

The report's thesis is symmetric — holding architecture fixed, scaling training data
is flat while adding input channels is worth +0.128 Spearman. The second leg is
measured by `B173` against `A149`. **Nothing anyone has run measures the first.**
Both of Ashwath's data comparisons (26,408 mixed against 26,408 swaps, and 40,492
against 40,492) hold training count fixed and vary composition instead. The
111,900-row mixed pool would have varied size, which is why it existed, but it
confounds size with composition — single mutants are not swaps — and it needs a cache
that does not fit on this machine.

A learning curve inside the existing CV measures size and only size. Subsample
training rows within each fold to **25% and 50%**, refit, and read the curve against
the 100% point that `B173` already provides.

Scope: `whole_chain_mean` and `local_mean` on `B173` only. `local_attention` is
excluded because its contrast against `local_mean` is already resolved as null and a
third head doubles the arm for nothing. 2 heads × 2 fractions × 8 folds × 3 seeds =
**96 fits**.

Three requirements, each of which silently ruins the arm if missed:

1. **Subsample within family, proportionally.** A uniform draw over training rows at
   25% will drop small families entirely, so size would travel with family coverage
   and the curve would measure the wrong thing. Keep every training family present at
   every fraction and record the per-family retained counts.
2. **Fit the standardizer on the subsample**, not on the full training split. The
   moments are part of what less data buys you; using full-data moments leaks.
3. **Seed and record the subsample.** The retained `contrast_id` set per fold, seed
   and fraction goes in `run_record.json`, or the curve is not reproducible.

The update budget is already matched across fractions for free: `--max-steps 400`
makes an epoch 400 optimizer updates regardless of pool size, so every fraction gets
the same 24,000-update cap and the same 4,000-update patience. The curve is therefore
not confounded with training length — a property Ashwath's epoch-based harness does
not have, and worth stating in the report.

`train_three_heads.py` needs a `--train-fraction` flag applied after `partition()` and
before `fit_channel_standardizer()`. This is a smaller patch than `C152` requires,
since it subsamples rows rather than slicing columns.

### Capacity bound: `E-capacity`

A flat learning curve at 13,824–15,360 parameters is as much a statement about head
capacity as about data. Without this arm the finding is limited to "more data does not
help *this architecture*," which the curve alone does support. With it, the claim
extends to the regime actually tested.

One run at `--hidden 128` on `B173` at full data, `whole_chain_mean` and `local_mean`:
8 folds × 3 seeds × 2 heads = **48 fits**. If the wider head does not beat the
64-channel head, the flat curve is not a capacity artefact. If it does, the data claim
narrows to the smaller head and must be stated that way.

`--hidden` is already a flag, so this arm needs no patch at all.

Standardization is fold-local in both: `fit_channel_standardizer` computes per-channel
mean and scale over valid positions of **training arrangements only**, sampling about
20,000 arrangements for the moments. The 21-dim identity one-hot is deliberately not
rescaled. This is already correct and is not changed.

### Heads

`three_heads.py`, unchanged. `whole_chain_mean` and `local_mean` are the same
`PooledHead` module differing only in `region_mask`; `test_three_heads.py` asserts
that `local_mean` with a whole-chain mask equals `whole_chain_mean` exactly, which is
what makes their comparison a test of pooling region rather than of two
architectures. Parameter counts: 13,824 at width 149 and 15,360 at width 173 for the
pooled heads. `local_attention` adds four 16-channel heads, a residual and LayerNorm
on the same trunk and region.

### Cross-validation

`partition()`, unchanged: whole-family folds, so no family is split. With
`--folds 8 --fold-seed 7`, fold *k* takes bucket *k* as test and bucket *k+1* as
validation, rotating. Every family receives out-of-fold test predictions exactly
once. Test families per fold are 10 or 11.

This is a rotating-validation grouped CV, not true nested CV. Validation is
family-disjoint from test, so checkpoint selection never sees test families, but
the same bucket serves as validation for one fold and test for another. State this
in the report rather than calling it nested.

### Code location

The driver and heads are **not on `main`**. They live on `kirti/patch-local-scorer`:
`Code/scorer/train_three_heads.py` and `three_heads.py`, last touched at `eb106f7`
(27 November). Run the campaigns from a checkout of that branch and record its commit
in `run_record.json`. This design document is the only file added to `main`.

### Protocol, identical across both campaigns

Both invocations take the same flags except `--states` and `--output`. The frozen
reference is `~/work/runs/frozen/frozen_contrasts.csv` (`contrast_id,q_frozen`, joined
by `frozen_join_record.json`); `load_cohort` drops any contrast absent from it, so the
frozen arm and all learned arms are scored on exactly the same rows.

```
--contrasts ~/work/runs/fullchain/contrasts.csv
--lengths   ~/work/runs/fullchain/lengths.npy
--frozen    ~/work/runs/frozen/frozen_contrasts.csv
--heads whole_chain_mean,local_mean,local_attention
--folds 8 --fold-seed 7 --seeds 7,17,27
--hidden 64 --batch-size 64
--epochs 60 --max-steps 400 --patience 10
--lr 1e-3 --weight-decay 1e-4 --max-length 72
--bootstrap 10000 --bootstrap-seed 7
--device cuda
```

An epoch is 400 optimizer updates, so checkpoint selection is already step-based
and the epoch-boundary selection defect documented in Ashwath's
`training_diagnostics` does not arise here. `--patience 10` is therefore 4,000
updates without validation improvement, and `--epochs 60` caps a fit at 24,000.
A single `lengths.npy` and `contrasts.csv` are passed to both campaigns rather than
each tensor's own copy, so the shared cohort is a property of the invocation and not
something to verify afterwards.

Total: 2 widths × 3 heads × 8 folds × 3 seeds = **144 fits**, plus one deterministic
frozen reference.

### Sequencing and fit budget

Run in this order and cut from the back if the week tightens. Each arm's findings
stand without the arms after it.

| Order | Arm | Fits | Needs | Carries |
| ---: | --- | ---: | --- | --- |
| 0 | Recover provenance and subgroups | **0** | no GPU | both co-primary endpoints and the channel ablation, from existing artifacts |
| 1 | `D-curve` | 96 | `--train-fraction` | the data-scaling leg of the thesis |
| 2 | `E-capacity` | 48 | no patch | whether the flat curve is a capacity artefact |
| 3 | `C152` | 72 | `--channels` | which of the 24 channels carry the signal |

**216 fits**, down from 360: `B173` and `A149` are cancelled because the existing
campaigns already satisfy them, as shown above. Arm 0 is pure post-processing over
`runs/th-cv` and `runs/th-cv-nested` and should be finished before any GPU work
starts, since it is what the report's spine rests on.

At the logged epoch counts the three remaining arms sit well inside the available time
on one GPU; the 25 November session completed feature extraction plus four CV
campaigns in under six hours.

### Endpoints

All endpoints are computed on `B173`. `A149` contributes only to the channel
ablation.

**Co-primary, both reported whatever they show:**

- `local_mean` − `whole_chain_mean` in median per-domain Spearman (the locality
  effect). Best powered: identical features, folds, seeds and parameter count.
- Best learned head − frozen ProteinMPNN in median per-domain Spearman.

**Named ablation:** `B173` − `A149` within each head — the value of the 24
sequence-conditioned channels. Reported with the same family bootstrap and sign test
as the co-primaries, not as a passing remark, because it is the largest effect in the
project (+0.128 on `whole_chain_mean`) and it confirms a result the team reached
earlier by other means.

**Data-scaling endpoint (`D-curve`):** median per-domain Spearman at 25%, 50% and
100% of training rows, per head, with the 100%−25% difference carrying the same family
bootstrap as the co-primaries. Report the curve, not only its endpoints.

**Capacity endpoint (`E-capacity`):** `--hidden 128` − `--hidden 64` at full data, per
head. Reported as a bound on the data-scaling claim, not as a result in its own right.

**Secondary:** `local_attention` − `local_mean`; family-macro tie-aware sign accuracy
for every arm.

**Subgroups, reported separately for every head:** the 14,481 WT-restoring and
53,792 genuine-double contrasts. Never an aggregate alone.

**Uncertainty:** family bootstrap, 10,000 draws, resampling whole families with all
heads and seeds retained together, plus the paired per-domain sign test over 199
eligible domains. Per-domain Spearman requires at least 20 contrasts and
non-constant vectors; report the 9 excluded domains and why.

Keep every paired difference signed and state which direction favours local pooling.

### Outputs

Per campaign, under `~/work/runs/rerun-a149/` and `~/work/runs/rerun-b173/`:

- `run_record.json` — feature tensor path and SHA-256, contrasts file and SHA-256,
  every flag, resolved fold-to-family assignment, decoding-order count (1), git
  commit of the driver, device, start and end timestamps
- `predictions.csv` — out-of-fold per-contrast predictions, every head and seed
- `summary.json` — per-head endpoints, contrasts, subgroups, exclusions
- `history.jsonl` — per fit: head, fold, seed, parameters, selected step, steps run,
  validation and test family-macro accuracy

### Bridge evaluation

Score the completed `B173` heads on the 885 pairs of Ashwath's test cohort, matched
by parent and unordered endpoint sequences, and report the same contrasts under his
8-component bootstrap beside the 84-family one. This is evaluation only — no fit, no
training on his split. Its purpose is to show the interval widening, so the report
can explain why his bundle shows locality positive three times with every interval
spanning zero while this one resolves it negative.

Expect unmatched rows: his cohort screens on `deltaG_95CI` while this one carries
dG_ML labels. Count unmatched, discordant and unresolved pairs separately and
exclude them rather than reconciling.

## Verification

Before the fits: `python -B -m unittest discover -s Code/scorer -p "test_*.py"`,
and assert `arrangements == 2 × contrasts` on the loaded cohort.

After: confirm the re-run reproduces the 25 November medians within seed noise. A
material disagreement means an unrecorded flag differed in the original campaigns,
which is itself the finding and must be reported rather than smoothed over.

The 149-versus-173 contrast is only claimable if both `run_record.json` files agree
on every flag but `--states` and `--output`. If they do not, finding 3 is withdrawn
to an ablation.

## The finding this is built to support

Holding architecture fixed on one cohort, one set of folds and one bootstrap:
scaling training data is flat, while adding 24 sequence-conditioned input channels is
worth +0.128 Spearman and takes the learned readout from decisively worse than frozen
ProteinMPNN (−0.0535, p = 1.3e−12) to indistinguishable from it (+0.0051, CI spanning
zero). Spatial restriction to the patch moves in the opposite direction (−0.0230,
p = 6.5e−05).

Both legs measured on the same 84 families, rather than one leg measured and the other
assumed. If the data leg does not come out flat, the thesis changes and the report says
so; the arms are specified to be informative either way.

## Results skeleton

Where the write-up lands. Plain statements, so the report can be drafted against this
before the fits finish and only the numbers filled in.

### Established now, before any arm runs

Measured on 68,273 resolved swap contrasts, 84 HSSP families, 208 domains, 8-fold
family-grouped CV, seeds 7/17/27, out-of-fold.

- **Frozen ProteinMPNN is already good at this.** Median per-domain Spearman 0.50,
  family-level accuracy 69.7%.
- **The project's main idea does not work.** Restricting the readout to the swapped
  sites and their eight neighbours is *worse* than reading the whole chain: −0.023
  Spearman, 95% CI [−0.034, −0.013], 61 of 84 families worse, sign test
  p = 6.5e−05. This is the comparison the project was built to test, and it is
  cleanly negative.
- **Letting patch residues attend to each other adds nothing.** No detectable effect
  on either feature set.
- **What the model is shown matters far more than where it looks.** The 24
  sequence-conditioned input channels are worth **+0.128 Spearman**, roughly six
  times any architectural effect measured here.
- **Those channels are what make a trained readout competitive at all.** Without
  them the trained head is clearly worse than frozen (−0.054, p = 1.3e−12). With
  them it matches frozen (+0.005, CI spanning zero).
- **No trained head beats frozen ProteinMPNN.** The best one ties it — slightly ahead
  on family accuracy, slightly behind on median Spearman, neither difference
  meaningful. A tie is the honest description.
- **Wild-type-restoring swaps are much easier for every model** (frozen 0.80 against
  0.67 on genuine double mutants). 14,481 against 53,792, so any combined number is
  inflated and the two must be reported separately.
- **The team's two sets of results disagreed for a reason that can be stated.** An
  8-family test set cannot detect effects below about 4–11 accuracy points, and every
  effect in play is 0.6–1.6 points. It produced three inconclusive readings. At 84
  families the same comparison resolves, in the opposite direction.

### Added by the five arms

Confirmed and strengthened:

- All of the above, **traceable** — every number tied to a feature file hash, a flag
  set and a recorded fold assignment, rather than to two runs distinguished by a
  filename.
- The +0.128 channel effect becomes a **measured ablation inside one design** instead
  of a comparison across two invocations.
- A side-by-side of the **same contrast on 8 families and on 84**, turning a
  disagreement between teammates into a statement about statistical power.

Genuinely open, and the reason to run the arms at all:

- **Whether more training data helps.** Untested to date; both earlier comparisons
  changed what kind of data, not how much. Flat curve gives the headline — for this
  architecture, better inputs beat more data. Not flat, and the thesis changes and the
  report says so.
- **Whether a flat curve is about data or about 14,000 parameters.** Without
  `E-capacity`, "more data does not help" is not defensible.
- **Which of the 24 channels do the work** — three confidence numbers or the 21-dim
  distribution. If confidence alone carries most of it, that is a far more useful
  recommendation for anyone building on frozen ProteinMPNN.

Likely headline: *what the readout is shown matters; where it looks does not; and more
of the same data does not substitute for either.* Two of those three legs are already
measured.

### Caveats that belong in the report, not in a reviewer's question

- Single decoding order throughout, where Ashwath's protocol averages over eight.
- Rotating-validation grouped CV, not true nested CV: validation is family-disjoint
  from test, but the same bucket serves as validation for one fold and test for
  another.
- Nine domains excluded from per-domain Spearman for having fewer than 20 contrasts
  or constant vectors.
- Test families were inspected earlier in the project, so this is a corrected internal
  evaluation, not a fresh blind benchmark.

## What is left to the builder

- Where `run_record.json` and `history.jsonl` are written from, and whether that
  means a small patch to `train_three_heads.py` or a wrapper. A patch is preferred
  so the record is produced by the code that ran.
- How the subgroup split is threaded into `summarize` — `cv-nb8` already computes
  it, so this is plumbing, not new statistics.
- Fold-to-family assignment is derived from `--fold-seed 7`; resolve it once and
  write it into the record rather than recomputing at read time.
- Sequencing of the campaigns on GPU 0, and whether the bridge evaluation runs in the
  same session.
- Whether `--train-fraction` subsamples once per fold or once per seed. Per seed gives
  three independent subsamples and a variance estimate on the curve; per fold makes the
  seeds comparable at the cost of that estimate. Per seed is preferred.
- Which fractions beyond 25% and 50% are worth adding if the curve is not flat. Decide
  after reading the three points, not before.

## Open questions

- Does the report lead with the locality null, or with the channel effect? The
  locality null answers the project's stated question; the channel effect is the
  larger and more transferable result. This is a framing decision for the team, not
  a design decision, and it does not change what gets run.
