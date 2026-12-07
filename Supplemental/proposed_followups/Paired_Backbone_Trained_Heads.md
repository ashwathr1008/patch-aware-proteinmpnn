# Do the trained ProteinMPNN heads rank swaps better on variant-specific backbones?

**Implementation spec · 7 December 2026 · inference only.** For each already-trained head, score the same 885 test swaps twice. In the shared arm both arrangements use the dataset’s parent backbone. In the variant arm each arrangement uses its own archived AlphaFold2 coordinates. Compare each head with itself across the two arms. Kirti can run this on MAIL using the published replay as a reference. Ashwath’s most useful role is to help diagnose a baseline discrepancy if one appears.

## 1. Scope and frozen inputs

| Choice | Setting |
|---|---|
| Implementation baseline | Project commit `e99b9d5b941d11fe8d3758fc05f7a30a08255d7f`. The original 149-feature fits and their input hashes are pinned in the [replay manifest](../../Analysis/final_report_reproducibility/inputs/manifest.json). |
| Cohort | 885 measured A/B swaps, 20 parents, eight held-out families/components, 1,769 distinct parent/sequence endpoints. Join on pair and endpoint IDs. |
| Learned models | Whole-chain mean, patch mean and patch attention, each trained on swaps for ranking and for regression, each at training seeds 137, 271 and 409. Run these 18 checkpoints on both arms. The six size-matched mixed-training fits participate only in the original 24-head replay check. |
| Primary reporting | Preserve the report’s validation-selected heads: patch attention for ranking, whole-chain mean for regression. Show the other architectures as secondary. |
| Coordinates | Use the 20 bundled parent structures and the 5,307 existing unrelaxed, model-1 AF2 PDBs (seeds 0, 1, 2). The manifest maps each pair to endpoints A and B. The input to ProteinMPNN is the backbone atom array N, Cα, C, O. |
| Scoring | Pinned ProteinMPNN `v_48_020`, 128 decoder features + 21 identity channels, full trained weights, eight fixed decoding orders per parent, order seed 137, coordinate noise disabled. Use the original head architecture and inference precision. |

Implementation starting points: [shared-backbone replay](../../Analysis/final_report_reproducibility/replay.py), [variant-coordinate reader and scorer](../../Analysis/paired_backbone/scripts/paired_backbone.py), [original local-head scoring and mask handling](../../Code/scorer/train_local_heads.py), [AF2 cohort manifest](../../Analysis/af2_swap_run/results/cohort_manifest.json). Use a new analysis directory, e.g. `Analysis/paired_backbone_heads/`, for the runner, verification and results. No training, feature-head selection or new structure prediction is required.

## 2. Establish the replay on MAIL first

Use an existing project checkout/worktree, a compatible PyTorch environment, an allocated GPU and the pinned upstream ProteinMPNN checkout. Record the actual project/upstream commits, input and checkpoint hashes, GPU, torch/CUDA versions, determinism settings, batch size and run directory. The published replay verified the upstream revision `8907e6671bfbfc92303b5f79c4b5e6ce47cdef57` and checkpoint SHA-256 `c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd`. Use the manifest to verify all local code and inputs, including all selected head weights.

These commands already exist. Run from the checkout root. Set `PROTEINMPNN_ROOT` to the upstream checkout and `RUN_ROOT` to a fresh writable output location. Select an available device through the lab’s normal allocation mechanism.

```bash
python -B Analysis/final_report_reproducibility/verify.py
python -B Analysis/paired_backbone/scripts/verify_saved.py --check
python -B Analysis/final_report_reproducibility/replay.py \
  --mpnn-dir "${PROTEINMPNN_ROOT:?set the upstream checkout path}" \
  --device cuda --output "${RUN_ROOT:?set a fresh run directory}/shared_replay"
```

The first two commands verify saved evidence. The third performs fresh inference on the parent structures. It can exit 1 and still write a complete `repeat.json`; inspect that record and retain its original strict status. The original replay took 53.66 s and matched all 22,125 preferences. Five whole-chain ranking fits exceeded its strict per-score tolerance, with maximum absolute drift 0.000017643. The [per-fit reference](../../Analysis/final_report_reproducibility/evidence/fresh_gpu_20261205/comparison.csv) distinguishes the five from the other fits.

**Decision to proceed.** Require correct hashes and full coverage, zero changed preferences at the 1e-8 tie tolerance, exact accuracy, and continuous metrics within 1e-6. Keep the original per-score `math.isclose` check (absolute and relative tolerance 1e-5) as a separately reported strict result. For this follow-up, allow a documented numerical replay exception only if the failed fits are a subset of the five already recorded, all decision/metric checks pass and no failed fit exceeds its own published maximum absolute drift. Report such a run as decision-reproduced with strict score discrepancies. For a new or larger discrepancy, diagnose environment, order, masks, orientation and batch shape before interpreting variant scores. The fixed frozen scorer also retains its independent max-absolute-error gate of 1e-5. These criteria are set before evaluating the new heads on variant coordinates.

## 3. Implement one streaming scoring path

1. Join the two cohort manifests. Assert exact pair ID sets, A/B sequences, parent, target, family/component, swapped indices and patch membership. Scan the archive once and index exactly one PDB per endpoint/AF2 seed. Verify expected sequence, numbering, chain, length, all four finite coordinates per site and coverage before reporting results. Record the PDB identities or content hashes. Missing, duplicate or malformed inputs produce a named failure.
2. Compute the ten-residue patch once per **pair** from the parent coordinates with the original `local_region`, and check against the published zero-based indices. Use the identical indices in both arms, all decoding orders and all three structural seeds. The patch changes which vectors the head pools. The full backbone and full sequence still enter the frozen extractor.
3. Reuse the existing batched extractor with a distinct coordinate array for each variant endpoint. Group by parent and AF2 seed so all sequences in a batch share length and decoding orders. Apply each of the 18 heads plus the frozen projection to the same in-memory features at each order. Call heads in evaluation/inference mode, preserve masks, average **output scores** over orders, and release the tensor batch. Namespace any temporary cache by arm, parent/endpoint, structural seed and order.
4. One actual 4G3O endpoint (`e22d8b46…`) occurs in two swaps with different ten-site patches (pair IDs starting `aa97e01a` and `e77831d7`). Reuse its full-chain decoder features. Compute its local readout separately for each pair’s region. Key local scores by endpoint **and region** or by pair/endpoint role. An endpoint-only scalar cache silently gives the wrong answer for one swap.
5. Use canonical scores `q = score(A) − score(B)` and `y = G(A) − G(B)`; positive favors A. The trainer-native `q` returned by `evaluate_head` has the opposite sign and the replay converts it once. For the variant arm, subtract A and B within the same structural seed, then average the three signed differences before deciding a winner or computing absolute error. For each architecture and objective, compute the metric independently for each of the three trained seeds, then average those three values. Do not pool AF2 seeds and trained seeds as independent experiments.
6. Write compact scalar results atomically per parent or chunk. Support restart from completed shards with the same input/configuration hash, reject duplicate pair/seed keys, and keep the archive and checkpoints read-only. The shared arm may use already-verified replay outputs as its reference. A completed run contains 885 unique pairs per fit per arm, 15,930 final head predictions per arm and 47,790 pre-aggregation variant head scores (one per pair, fit and AF2 seed). Keep the frozen control separately.

## 4. Pilot and acceptance checks

- Use a deterministic pilot covering a short parent, a long parent and the two 4G3O pairs above. Time the first warm and subsequent steady-state batches. Measure archive throughput, peak RAM/VRAM, output bytes and bootstrap CPU time separately. Record the pilot IDs, batch size and an updated ETA.
- With identical parent coordinates fed through both code paths, all 18 heads must reproduce shared decisions and metrics. Compare the streamed shared scores against the direct replay under the declared checks. Verify a selected example scored alone and batched, A/B reversal under a fixed patch, and the repeated-endpoint case. Check head and backbone weight digests before and after.
- Run the frozen projection alongside the heads on the actual variant PDBs. Compare pair IDs, signed per-pair scores and decisions to [the published frozen pairs](../../Analysis/paired_backbone/results/per_pair.csv). Use the full-precision combined variant column, not the rounded per-seed strings, for numerical agreement. Require maximum absolute difference ≤1e-5 on frozen scores in both arms and identical decisions. The complete dataset should give **623/885 → 630/885 correct**, **125 corrections and 118 reversals**, and **74.61% → 74.02%** family-balanced accuracy. A failure here is evidence to inspect coordinate routing even when the shared replay passed.
- Check shared ranking accuracy against the [saved head metrics](../../Analysis/local_heads/metrics_summary.csv): whole-chain mean 75.06%, patch mean 75.64%, attention 72.43%. The corresponding regressors have MAE 0.6684, 0.6505 and 0.6942 kcal/mol. Use the unrounded reference for acceptance.

## 5. Analysis and handoff

For the selected ranking head, report **variant minus shared family-balanced accuracy** (percentage points). Score each pair, average within parent, then within family, then weight the eight families equally. For the selected regressor, report **variant minus shared pair-weighted MAE** in kcal/mol. Negative MAE differences favor variant coordinates. Use identical sampled family blocks for the two arms and all trained seeds, with 10,000 paired bootstrap draws, seed 137 and percentile intervals. For MAE, recompute the pair-weighted mean in each resampled cohort, respecting block multiplicity. Label the other head comparisons secondary, with pointwise intervals.

For each ranking head and trained seed report both correct, both wrong, corrected, reversed and all tie transitions. A tied prediction (`|q| ≤ 1e-8`) earns half credit; list it separately in decision counts. Keep **same head, different backbones** separate from **head versus frozen, same backbone**. The latter can be reported within each arm as a secondary result. Show per-seed counts, raw denominators and family-balanced estimates. The frozen 125/118 is a control, never a label for a learned head.

Deliver a compressed per-pair score table, summary by head/seed, family contrasts and intervals, verification JSON and measured timing/storage. The acceptance test is that these summaries reproduce from saved scalar outputs and the pinned inputs without model execution. Preserve checkpoint selections and report results as a retrospective test on the same eight families. A small average shift may coexist with substantial changes in individual choices.

## 6. Resource plan and ownership

| Item | Planning basis |
|---|---|
| Implementation and verification | Allow **3–6 hours of engineering time** to adapt the two existing paths, test masks and sign conventions, and check aggregation. Assumes an existing working MAIL environment and readable PDB directory. |
| Full run once implemented | Budget **10–30 minutes on one available modern GPU** for inference and ordinary I/O, and **up to an hour wall time** including checks and analysis. These are planning estimates. Ashwath’s measured 53.66 s was for the shared arm on an RTX 4090 Laptop GPU. The variant arm has 42,456 endpoint/seed/order evaluations versus 14,152 in the shared arm and opens 5,307 PDBs. GPU type, batching and filesystem latency matter. Replace the estimate with the pilot’s measured rates. |
| Existing assets | All 24 saved heads together are about 5.1 MB. Read the lab PDBs **in place**. The AF2 run reports 16 GB for the original PDB/confidence output; the contact analysis separately mentions a 1.4 GB prediction archive. Check what is mounted on MAIL. Confidence JSON, MSAs and side-chain contact caches are unnecessary for this scoring experiment. |
| New disk | With the checkout, upstream weights and torch environment already installed, reserve **1 GB of free writable space** as a planning allowance for compact scores, replay output, logs and temporary shards. The proposed streaming implementation writes no decoder-feature tensors. The historical 31 GiB training cache is unnecessary. A fresh software environment, a full repository clone or copying/unpacking the AF2 archive has a separate footprint. |

Kirti can own the lab run. The first path to check on MAIL is `/home/kirti/af2_swap_run/outputs/predictions`; confirm that the chosen compute node can read the archived PDBs there or supply the actual mounted path. Use the same environment that completed the frozen paired-backbone run when available. If the baseline reproduces, continue with the pilot and full run on the allocated device. If it diverges by the rules above, the first artifact to send Ashwath is the failing per-fit replay row with the input hashes, environment, batch size and a mismatching pair ID. This gives him a specific discrepancy to reproduce without moving the archive.
