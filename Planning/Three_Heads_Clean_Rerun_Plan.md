# Three-heads re-run implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the 84-family three-heads results with recoverable provenance and
subgroup endpoints, then measure whether more training data helps, whether head
capacity is the real ceiling, and which of the 24 added input channels carry the
signal.

**Architecture:** Two existing CV campaigns (`runs/th-cv` at 149 channels,
`runs/th-cv-nested` at 173) already answer the locality, attention and channel
questions; Arm 0 extracts what is missing from their saved artifacts without a GPU.
Three new campaigns then reuse the same driver, cohort, folds and seeds, each adding
exactly one flag so the new result is attributable to one change.

**Tech Stack:** Python 3.12.6, numpy 2.0.2, torch 2.7.1+cu126 (`~/miniconda3/envs/pampnn/bin/python`),
`unittest`, mail10 with three RTX 6000 Ada.

**Spec:** `Planning/Three_Heads_Clean_Rerun_Design.md`

## Global Constraints

- Branch work from `kirti/patch-local-scorer` (`eb106f7`): `train_three_heads.py` and
  `three_heads.py` do **not** exist on `main`.
- Python is `~/miniconda3/envs/pampnn/bin/python`. conda-forge channels only; never
  accept the Anaconda ToS.
- `~/projects` on mail10 is off limits: never write, move, or scan it for space.
- `/` has 60 GB free and shared. No new feature extraction. No new `.npy` tensors.
- Use `CUDA_VISIBLE_DEVICES=0`; GPUs 1–2 are shared.
- Cohort file is `~/work/runs/fullchain/contrasts.csv`, never
  `~/work/inputs/swap_contrasts.csv` (which lacks `d`, `row_a`, `row_b`, `family`,
  `region`, `restores_wild_type`).
- Frozen reference is `~/work/runs/frozen/frozen_contrasts.csv` (`contrast_id,q_frozen`).
- Fixed across every campaign: `--folds 8 --fold-seed 7 --seeds 7,17,27 --hidden 64
  --batch-size 64 --epochs 60 --max-steps 400 --patience 10 --lr 1e-3
  --weight-decay 1e-4 --max-length 72 --bootstrap 10000 --bootstrap-seed 7`.
  `E-capacity` overrides `--hidden` only.
- `output.mkdir(parents=True, exist_ok=False)` — the driver refuses to overwrite a run
  directory. Always pass a fresh `--output`.
- Tests run as `python -B -m unittest discover -s Code/scorer -p "test_*.py"`.

## Review Focus

Input classes the spec implies that no task's happy path exercises. Each has a test
pinned to the task that owns the code.

1. **A subsample fraction that empties a small family.** Several training families
   have few contrasts; a 25% draw must still leave every training family present.
   Pinned to Task 3.
2. **A channel slice that silently moves the identity one-hot.** `continuous_channels()`
   assumes channels 128–148 are the one-hot and everything above 148 is continuous. A
   slice violating that standardizes a one-hot. Pinned to Task 5.
3. **A contrast present in the cohort but absent from the frozen reference.**
   `load_cohort` drops it, so arms can silently score different row sets. Pinned to
   Task 1.
4. **A fold whose validation or test split is empty** after subsampling, which raises
   deep inside `fit` rather than at the boundary. Pinned to Task 3.
5. **Averaging across seeds before computing a metric.** `pooled()` means `q_learned`
   over seeds, which is not the same as averaging per-seed metrics and differs from
   Ashwath's convention. Pinned to Task 2.

---

### Task 1: Provenance recovery for the two existing campaigns

No GPU. Produces the record the published numbers will be cited from.

**Files:**
- Create: `Code/scorer/recover_provenance.py`
- Create: `Code/scorer/test_recover_provenance.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `recover(run_dir: Path, driver_commit: str) -> dict` writing
  `<run_dir>/run_record.json`; `fold_assignment(rows: list, folds: int, seed: int) -> dict`
  mapping `fold_index -> {"test": [family...], "validation": [family...]}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fold_assignment_is_deterministic_and_covers_every_family():
    rows = [{"family": "f%d" % (i % 9), "contrast_id": str(i)} for i in range(90)]
    a = fold_assignment(rows, 8, 7)
    assert a == fold_assignment(rows, 8, 7)
    tested = [f for k in sorted(a) for f in a[k]["test"]]
    assert sorted(tested) == sorted({r["family"] for r in rows})
    assert len(tested) == len(set(tested))

def test_recover_writes_hashes_and_flags(tmp_run):
    record = recover(tmp_run, "eb106f7")
    assert record["driver_commit"] == "eb106f7"
    assert set(record["input_sha256"]) == {"states", "lengths", "contrasts", "frozen"}
    assert record["decoding_orders"] == 1
    assert record["config"]["fold_seed"] == 7

def test_recover_refuses_a_run_without_a_config_block(tmp_run_without_config):
    with pytest.raises(ValueError):
        recover(tmp_run_without_config, "eb106f7")
```

`fold_assignment` must reuse `partition()` from `train_patch_head` rather than
reimplementing the bucketing, or it will drift from what actually ran.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m unittest Code.scorer.test_recover_provenance -v`
Expected: FAIL, `recover` not defined.

- [ ] **Step 3: Implement `recover` and `fold_assignment` in `Code/scorer/recover_provenance.py`**

`recover` reads `<run_dir>/summary.json`, raises `ValueError` if it has no `config`
key, SHA-256s the four input paths named in that config, derives the fold assignment
from `config["fold_seed"]` and `config["folds"]`, and writes `run_record.json` with
`config`, `input_sha256`, `driver_commit`, `fold_assignment`, `decoding_orders: 1`,
and the `runs` block copied from `summary.json`. Hash by streaming in chunks; the
tensors are 4 GB.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -B -m unittest Code.scorer.test_recover_provenance -v`
Expected: PASS.

- [ ] **Step 5: Produce the two records on mail10 and assert flag equality**

Run `recover` on `~/work/runs/th-cv` and `~/work/runs/th-cv-nested`, then assert the
two `config` blocks differ only in `states`, `lengths`, `contrasts`, `output`, and
that the `lengths` and `contrasts` digests are equal across the two. A difference in
any other key means the channel ablation is confounded and must be reported as such.

- [ ] **Step 6: Commit**

```bash
git add Code/scorer/recover_provenance.py Code/scorer/test_recover_provenance.py
git commit -m "Recover provenance records for the two three-heads campaigns"
```

---

### Task 2: Subgroup endpoints from saved predictions

No GPU. `predictions.csv` already carries `restores_wild_type` per row.

**Files:**
- Create: `Code/scorer/subgroup_endpoints.py`
- Create: `Code/scorer/test_subgroup_endpoints.py`

**Interfaces:**
- Consumes: `fold_assignment` is not needed here; reads `predictions.csv` directly.
- Produces: `subgroup_metrics(predictions: list, heads: list, draws: int, seed: int) -> dict`
  keyed `head -> subgroup -> {"median_spearman", "family_macro_accuracy", "contrasts"}`,
  with subgroups `"all"`, `"restores_wild_type"`, `"genuine_double"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_subgroups_partition_the_cohort():
    m = subgroup_metrics(load_predictions(FIXTURE), ["local_mean"], 100, 7)
    s = m["local_mean"]
    assert s["restores_wild_type"]["contrasts"] + s["genuine_double"]["contrasts"] \
        == s["all"]["contrasts"]

def test_per_seed_metrics_are_averaged_not_pooled_predictions():
    # two seeds whose mean q flips a contrast's sign must not change the metric
    # the way averaging per-seed accuracies does
    assert subgroup_metrics(TWO_SEED_FIXTURE, ["local_mean"], 100, 7) \
        ["local_mean"]["all"]["family_macro_accuracy"] == pytest.approx(0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m unittest Code.scorer.test_subgroup_endpoints -v`
Expected: FAIL.

- [ ] **Step 3: Implement `subgroup_metrics` in `Code/scorer/subgroup_endpoints.py`**

Reuse `family_macro_accuracy`, `per_domain_spearman` and `paired_sign_test` from
`train_patch_head`. Compute each metric **per seed and then average the metrics**, not
by averaging `q_learned` across seeds first — `pooled()` in the driver does the latter,
and the two disagree. Report both conventions for the `"all"` subgroup so the
difference from Ashwath's bundle is visible rather than buried. Apply the 20-contrast
and non-constant-vector eligibility rule and return the excluded domain count.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -B -m unittest Code.scorer.test_subgroup_endpoints -v`
Expected: PASS.

- [ ] **Step 5: Emit `subgroups.json` for both existing campaigns**

Expected: WT-restoring 14,481 and genuine-double 53,792 contrasts, summing to 68,273.

- [ ] **Step 6: Commit**

```bash
git add Code/scorer/subgroup_endpoints.py Code/scorer/test_subgroup_endpoints.py
git commit -m "Compute WT-restoring and genuine-double endpoints from saved predictions"
```

---

### Task 3: `--train-fraction` with within-family subsampling

**Files:**
- Modify: `Code/scorer/train_three_heads.py` — add the flag, and call the subsampler in
  `run()` after `partition()` and before `fit_channel_standardizer()`
- Create: `Code/scorer/test_train_fraction.py`

**Interfaces:**
- Produces: `subsample_within_family(rows: list, fraction: float, seed: int) -> list`,
  importable by the test and called from `run()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_family_survives_the_smallest_fraction():
    rows = [{"family": "f%d" % (i % 20), "contrast_id": str(i)} for i in range(200)]
    kept = subsample_within_family(rows, 0.25, 7)
    assert {r["family"] for r in kept} == {r["family"] for r in rows}

def test_single_contrast_family_is_always_kept():
    rows = [{"family": "solo", "contrast_id": "0"}] + \
           [{"family": "big", "contrast_id": str(i)} for i in range(1, 100)]
    assert any(r["family"] == "solo" for r in subsample_within_family(rows, 0.25, 7))

def test_fraction_is_approximately_honoured_and_deterministic():
    rows = [{"family": "f%d" % (i % 10), "contrast_id": str(i)} for i in range(1000)]
    kept = subsample_within_family(rows, 0.5, 7)
    assert 450 <= len(kept) <= 560
    assert kept == subsample_within_family(rows, 0.5, 7)
    assert kept != subsample_within_family(rows, 0.5, 17)

def test_fraction_one_is_the_identity():
    rows = [{"family": "f", "contrast_id": str(i)} for i in range(10)]
    assert subsample_within_family(rows, 1.0, 7) == rows
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m unittest Code.scorer.test_train_fraction -v`
Expected: FAIL.

- [ ] **Step 3: Implement `subsample_within_family(rows, fraction, seed) -> list`**

Group by `family`, keep `max(1, round(len(group) * fraction))` from each group using a
`random.Random` seeded on `(seed, fraction, family)` so a family's draw does not depend
on iteration order. Return rows in their original order.

- [ ] **Step 4: Wire it into `run()` and add `--train-fraction`**

`parser.add_argument("--train-fraction", type=float, default=1.0)`. In `run()`, after
the `partition()` call and before `fit_channel_standardizer()`, replace `train_rows`
with `subsample_within_family(train_rows, args.train_fraction, seed_for_fraction)`.
The standardizer must therefore see the subsample, not the full split. Raise
`ValueError` naming the fold if the subsample leaves `train_rows` empty.

Subsample **per seed**, not per fold, so the three seeds give three independent draws
and a variance estimate on the curve. Record the retained `contrast_id` set per
(fold, seed, fraction) in the run record.

- [ ] **Step 5: Run tests and the existing suite**

Run: `python -B -m unittest discover -s Code/scorer -p "test_*.py"`
Expected: PASS, including `test_three_heads.py`'s mask-equality assertion.

- [ ] **Step 6: Verify `--train-fraction 1.0` reproduces a known fit**

Run one fold, one seed, `whole_chain_mean`, at fraction 1.0 against `fullchain2`, and
check `test_family_macro_accuracy` matches the corresponding record in
`runs/th-cv-nested/summary.json`. A mismatch means the subsampler is not an identity at
1.0 and the curve's 100% point would not be comparable.

- [ ] **Step 7: Commit**

```bash
git add Code/scorer/train_three_heads.py Code/scorer/test_train_fraction.py
git commit -m "Add --train-fraction with within-family subsampling"
```

---

### Task 4: Run `D-curve` and `E-capacity`

No new code. `E-capacity` needs only the existing `--hidden`.

**Files:**
- Create: `Code/scorer/run_rerun_campaigns.sh`

- [ ] **Step 1: Write the campaign script**

Four invocations against `~/work/runs/fullchain2/decoder_states.npy`, all with the
Global Constraints flag set, `CUDA_VISIBLE_DEVICES=0`, output under
`~/work/runs/rerun-<name>/`, logging to `~/work/<name>.log`:

| Name | Extra flags | Fits |
| --- | --- | ---: |
| `d25` | `--train-fraction 0.25 --heads whole_chain_mean,local_mean` | 48 |
| `d50` | `--train-fraction 0.50 --heads whole_chain_mean,local_mean` | 48 |
| `e128` | `--hidden 128 --heads whole_chain_mean,local_mean` | 48 |

The 100% point of the curve and the 64-channel capacity point both come from
`runs/th-cv-nested`, already run. `local_attention` is excluded: its contrast against
`local_mean` is resolved null and a third head doubles the arm for nothing.

- [ ] **Step 2: Check free disk before launching**

Run: `df -h /` on mail10. Expected: at least 5 GB free. Outputs are
`predictions.csv` and `summary.json` per campaign, megabytes each, but the run
directory must not be created on a full filesystem. Never inspect `~/projects`.

- [ ] **Step 3: Launch `d25`, confirm the first fold's record prints, then run the rest**

Expected: one JSON line per fit on stdout with `train` showing roughly a quarter of the
fold's contrasts.

- [ ] **Step 4: Record provenance for each campaign**

Run `recover_provenance.py` from Task 1 on each new run directory.

- [ ] **Step 5: Commit the script and the three summaries**

```bash
git add Code/scorer/run_rerun_campaigns.sh
git commit -m "Add the D-curve and E-capacity campaign script"
```

---

### Task 5: `--channels` slicing for `C152`

Optional. Cut first if the week tightens.

**Files:**
- Modify: `Code/scorer/train_three_heads.py` — `load_cohort` and `continuous_channels`
- Create: `Code/scorer/test_channel_slice.py`

**Interfaces:**
- Produces: `parse_channels(spec: str, width: int) -> list[int]` accepting
  `"0-148,149-151"`; `load_cohort(..., channels=None)` returning a sliced view.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_channels_expands_ranges_and_rejects_out_of_bounds():
    assert parse_channels("0-2,5", 173)[:4] == [0, 1, 2, 5]
    with pytest.raises(ValueError):
        parse_channels("0-200", 173)

def test_slice_keeps_the_identity_one_hot_contiguous_at_128_to_148():
    kept = parse_channels("0-148,149-151", 173)
    assert kept.index(128) == 128 and kept.index(148) == 148

def test_standardized_set_excludes_the_one_hot_after_slicing():
    kept = parse_channels("0-148,149-151", 173)
    standardized = continuous_channels_for(kept)
    assert not set(range(128, 149)) & set(standardized)
    assert set(range(149, 152)) <= set(standardized)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m unittest Code.scorer.test_channel_slice -v`
Expected: FAIL.

- [ ] **Step 3: Implement `parse_channels` and `continuous_channels_for(kept)`**

`continuous_channels_for` must take the kept-channel list and return positions **in the
sliced tensor** that are continuous — the decoder state and every log-probability
channel, never the identity one-hot. Replace the width-derived
`continuous_channels(width)` call path with it so the two cannot disagree. This is the
hazard in Review Focus item 2: a width-derived set applied to a sliced tensor
standardizes a one-hot and the ablation measures rescaling instead of signal.

- [ ] **Step 4: Add `--channels` and slice inside `load_cohort`**

Slice on load so every downstream consumer sees the reduced width; do not slice in
`gather`.

- [ ] **Step 5: Run the full suite**

Run: `python -B -m unittest discover -s Code/scorer -p "test_*.py"`
Expected: PASS. A full-width `--channels 0-172` run must equal an unsliced run.

- [ ] **Step 6: Run `C152`**

`--channels 0-148,149-151 --heads whole_chain_mean,local_mean,local_attention`
against `fullchain2`. 72 fits.

- [ ] **Step 7: Commit**

```bash
git add Code/scorer/train_three_heads.py Code/scorer/test_channel_slice.py
git commit -m "Add --channels slicing and run the C152 ablation"
```

---

### Task 6: Bridge evaluation on the 885-pair cohort

Evaluation only. No fit, no training on Ashwath's split.

**Files:**
- Create: `Code/scorer/bridge_eval.py`
- Create: `Code/scorer/test_bridge_eval.py`

**Interfaces:**
- Produces: `match_cohorts(ours: list, theirs: list) -> tuple[list, dict]` returning
  matched rows and a counts dict with keys `matched`, `unmatched`, `discordant`,
  `unresolved`.

- [ ] **Step 1: Write the failing test**

```python
def test_unmatched_and_discordant_are_counted_not_reconciled():
    ours = [{"parent": "P", "endpoints": frozenset("AB"), "d": 1.0}]
    theirs = [{"parent": "P", "endpoints": frozenset("AB"), "d": -1.0},
              {"parent": "Q", "endpoints": frozenset("CD"), "d": 1.0}]
    matched, counts = match_cohorts(ours, theirs)
    assert counts["discordant"] == 1 and counts["unmatched"] == 1 and matched == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -B -m unittest Code.scorer.test_bridge_eval -v`
Expected: FAIL.

- [ ] **Step 3: Implement `match_cohorts` in `Code/scorer/bridge_eval.py`**

Match on parent and unordered endpoint sequences. Count unmatched, discordant and
unresolved separately and exclude them; never reconcile. Their cohort screens on
`deltaG_95CI` while ours carries dG_ML labels, so disagreement is expected.

- [ ] **Step 4: Score the existing `th-cv-nested` heads on the matched subset**

Report the locality contrast under their 8-component bootstrap beside the 84-family
one, so the interval widths sit side by side.

- [ ] **Step 5: Commit**

```bash
git add Code/scorer/bridge_eval.py Code/scorer/test_bridge_eval.py
git commit -m "Add the evaluation-only bridge to the 885-pair cohort"
```

---

### Task 7: Publish the results tables

**Files:**
- Create: `Analysis/three_heads_rerun/README.md`
- Create: `Analysis/three_heads_rerun/publish.py`
- Create: `Analysis/three_heads_rerun/test_publish.py`

- [ ] **Step 1: Write the failing test**

```python
def test_published_tables_are_recomputable_from_checked_in_csvs():
    assert publish.verify(Path("Analysis/three_heads_rerun")) is True
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -B -m unittest Analysis.three_heads_rerun.test_publish -v`
Expected: FAIL.

- [ ] **Step 3: Implement `publish.py`**

Export `metrics_summary.csv`, `contrasts.csv`, `curve.csv`, `subgroups.csv` and the
exact plotting CSV, plus a `verify()` that recomputes every published number from the
checked-in tables using only the standard library — no torch, no GPU, no 4 GB tensors.
Follow the pattern in `Analysis/local_heads/verify_published.py`.

- [ ] **Step 4: Fill `README.md` against the design's results skeleton**

The skeleton in `Planning/Three_Heads_Clean_Rerun_Design.md` is the section order.
Numbers only; no claim the tables do not support.

- [ ] **Step 5: Run verification and the full suite**

Run: `python -B Analysis/three_heads_rerun/publish.py --verify` then
`python -B -m unittest discover -s Code/scorer -p "test_*.py"`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add Analysis/three_heads_rerun
git commit -m "Publish the three-heads re-run results and portable verifier"
```

## Self-review notes

- **Spec coverage.** Arm 0 of the design maps to Tasks 1–2; `D-curve` and
  `E-capacity` to Tasks 3–4; `C152` to Task 5; the bridge to Task 6; deliverables to
  Task 7. The design's "open question" on report framing is deliberately unmapped: it
  is a team decision, not an implementation step.
- **Cancelled arms.** `B173` and `A149` appear in no task. The design's correction
  section explains why, and Task 1 Step 5 is what certifies it.
- **Naming.** `subsample_within_family`, `parse_channels`, `continuous_channels_for`,
  `subgroup_metrics`, `fold_assignment`, `match_cohorts`, `recover` are used with the
  same signatures wherever they recur.
- **Proportion.** Seven tasks against a 4-arm design; the only new modules are two
  post-processing scripts, two driver flags, a bridge and a publisher.
