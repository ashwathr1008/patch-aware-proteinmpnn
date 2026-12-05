# What “three summaries” establishes

**The published C152 arm means 149 original channels plus three scalar summaries: 152 inputs per residue. It does not establish that a three-input model suffices.** The pinned source also implements a separate S3 arm using only those three channels, and S24 using the full 24-channel output-feature block. Neither S3 nor S24 appears in the available published endpoint artifact. Their execution and performance are unverified, rather than known not to have occurred.

This audit inspects Kirti's source at `93da2aa8f61e6e13d365896d643e68295024d356` and the revised main spec at `868bde6984a615f945ea54477c7347556f511591`. It runs no inference or training. [feature_audit.json](feature_audit.json) records source commit, Git blob SHA-1, SHA-256, URLs and line excerpts. Shared exact source snapshots are in [sources/kirti](../sources/kirti/manifest.json).

| Arm | Source-defined inputs per residue | Retained original indices | Continuous channels standardized | Aggregate result available |
| --- | ---: | --- | ---: | --- |
| A149 | 149: decoder128 + identity21 | 0–148, supplied as a separate cache | 128 | Yes, labeled A149 |
| B173 | 173: A149 + log-probability21 + summaries3 | 0–172 | 152 | Yes, labeled B173 |
| C152 | 152: A149 + summaries3 | 0–148 and 170–172 | 131 | Yes |
| S3 | 3: summaries only | 170–172 | 3 | No artifact found |
| S24 | 24: log-probability21 + summaries3 | 149–172 | 24 | No artifact found |

These dimensions are verified from the committed channel selectors and head-construction path, **not from unavailable saved input tensors or actual run configurations**. C152/S3/S24 retain the same residue MLP and pooling architecture after selecting input columns. “Three inputs” means three scalar channels at each valid residue, followed by the learned residue scorer and whole-chain/local pooling. A149's decoder state is already sequence-conditioned; its ablation removes the additional output-distribution block, not all sequence dependence.

The summaries implemented by the pinned extractor are:

1. Log probability of the residue actually placed at that position.
2. Entropy, `-sum(exp(log_probs) * log_probs)`.
3. **Placed-minus-best margin**, `logp(placed) - max_a logp(a)`.

The third quantity is not a top-one-minus-top-two gap. It is nonpositive and zero when the placed residue is among the most probable. The revised main spec calls it “top-two margin” at lines 11 and 35; that conflicts with the pinned extractor at lines 131–134. Without extraction metadata and tensor provenance, this audit cannot certify which extractor version produced any reported campaign's inputs.

## Orders, preprocessing and settings

The pinned extractor captures the 128 decoder channels from the **first fixed order only**, then averages each of the 21 log probabilities and three summaries across the requested orders (default eight, seed 137). It writes a fused float16 tensor. The trainer reads one tensor row per endpoint and converts it to float32; it does not independently sample a decoder order during training or average eight learned-head predictions at evaluation. The revised main spec's per-order training/evaluation convention is therefore a different source-defined representation. Equal width alone does not establish parity. Likewise, one row per endpoint does not prove that only one order contributed to its features.

Standardization uses selected training arrangement rows within each fold/subsample, shared across heads. All continuous channels are scaled; identity one-hots retain mean zero and scale one. Moments accumulate in float64, are stored as float32 and use a minimum scale of 0.001. The deterministic row-sampling stride is `max(1, n_used // 20000)`, which is not a strict 20,000-row cap. Actual fitted preprocessing values are unavailable.

[source_defined_settings.json](source_defined_settings.json) exports defaults and launcher intent, **not reconstructed actual run configs**: three seeds 7/17/27, eight rotating family folds with fold seed 7, hidden width 64, batch size 64, AdamW 0.001/0.0001, maximum 60 epochs, 400 sampled updates per epoch, and patience 10. The pinned launcher supplies A149 from `fullchain`, B173/C152 from `fullchain2`, and common lengths/contrasts/frozen-reference inputs. It has no S3/S24 launch entries. A missing launch entry does not exclude a separate manual invocation.

## Reported results and their limits

[reported_endpoints.json](reported_endpoints.json) exports exact relevant fields from the committed aggregate artifact. It reports 68,273 resolved nonzero contrasts, 84 families, three seeds and eight folds for the A149/B173/C152 campaigns. Predictions are averaged across seeds before metrics are computed. This differs from reporting the mean of seed-specific metrics and from the corrected 885-swap internal test.

| Arm | Whole-chain reported family-macro ranking accuracy | Whole-chain median per-domain Spearman |
| --- | ---: | ---: |
| A149 | 64.1247% | 0.347693 |
| B173 | 70.2687% | 0.491549 |
| C152 | 69.9426% | 0.501164 |
| Frozen reference | 69.7338% | 0.501006 |

These are available **reported aggregates**, not independently recomputed results. They support the narrower description that the 149+3 arm retained much of the reported benefit of 149+24 on that cohort. They do not show that S3 alone matched B173 or frozen, or that decoder state is unnecessary.

Two attribution cautions matter:

- C152 versus S3 removes **decoder128 and identity21 together**; B173 versus S24 does the same. Those comparisons do not isolate the 128 decoder-state channels alone.
- The revised main spec quotes a B173-minus-C152 whole-chain Spearman difference of −0.0026 with interval [−0.0091, +0.0038]. Its supporting artifact was not located. In the pinned endpoint file, `family_bootstrap` is a **ranking-accuracy** difference pooling pairs within family, while `a_median`, `b_median` and the sign test concern Spearman. The available +0.0038527 interval [−0.0037681, +0.0113178] must not be relabeled as a Spearman interval. Raw predictions are needed to resolve the quoted statistic and independently recompute either metric.

The older plan also contains an obsolete C152 example `0-148,149-151`, which would select the first three log-probability coordinates. The current named `c152` selector and its explicit tests correctly select `0-148,170-172`. Prefer the pinned implementation and verified tensor provenance over historical prose.

## Obtained and missing artifacts

Obtained: exact committed source, channel-selection tests as evidence, the aggregate endpoint fields, and source-defined settings. [artifact_inventory.json](artifact_inventory.json) records the inspected Git refs/history and local experiment folders. No corresponding campaign configs or pair-level predictions were found there. GitHub's queried release listing was empty, and its queried Actions listing had no workflow run for the pinned Kirti commit; [remote_inventory.json](remote_inventory.json) preserves those read-only responses. This limited search does not imply that private files do not exist.

The following would be needed from the actual campaign directories:

- Each arm's `summary.json`, including its `config` and `runs` blocks, and `predictions.csv` containing contrast ID, head, fold, seed, target and learned/frozen scores.
- Extraction `run_record.json` files, tensor headers and complete SHA-256 fingerprints for the two feature caches; matching lengths, contrast manifests and frozen-reference provenance.
- Any actual S3/S24 summaries and predictions, plus saved preprocessing values or identified input tensors sufficient to reproduce those values.

The pinned trainer writes `summary.json` and `predictions.csv`; it does not persist learned checkpoints, fitted normalization arrays or complete per-epoch histories. The cited `$HOME/work/runs/...` locations belong to the remote run environment and were not available locally. No missing artifact is fabricated here.

## Verify the published snapshot

From a fresh checkout or exported repository snapshot, run these standard-library checks:

```powershell
python -S -B Analysis/experiment_registry/feature_audit/verify_published.py
python -S -B -m unittest discover -s Analysis/experiment_registry/feature_audit -p test_verify_published.py
```

The verifier reads packaged files only. It checks exact source SHA-256 and Git blob identities, source excerpts, AST-derived channel selections and dimensions, continuous/identity channel positions, driver defaults, and the selected A149/B173/C152 aggregate fields against the pinned endpoint file. It also checks that S3/S24 results, actual configs, pair-level predictions, tensor lineage and fitted normalization values remain explicitly unverified or unavailable. Twelve tests exercise fresh-snapshot portability and deliberately corrupted coordinates, metrics, source bytes and missing-artifact claims. No source model code executes.

[verification_manifest.json](verification_manifest.json) preserves the original dated audit and inventory bytes. A passing check **does not refresh the filesystem, Git or remote inventory**, certify actual campaign execution, or independently recompute predictions. Four supplemental exact source blobs are packaged in [source_extras](source_extras/manifest.json) because they were cited by this audit but were not in the shared source snapshot. All other source checks use [../sources](../sources/kirti/manifest.json), including the separately pinned main specification.

The original capture builder is a separate operation requiring existing Git objects and local discovery:

```powershell
python -S Analysis/experiment_registry/feature_audit/build_feature_audit.py
```

The builder reads the exact pinned Git objects, not the current working-copy implementations. It writes this audit folder, inspects literal channel definitions, and searches filenames. It never imports the model implementation. The remote inventory is a dated saved observation; the builder does not refresh GitHub automatically. Do not run this capture builder as a fresh-checkout verification step: a new local search is a separate observation and would replace the dated inventory. Use `verify_published.py` to verify the preserved capture.
