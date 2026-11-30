# ThermoMPNN-D checkpoint and overlap audit

The corrected benchmark **cannot be described as an unseen-protein evaluation of the released ThermoMPNN models**. All 21 full-test parent sequences exactly match proteins in the authors' published training or validation data. The released weights do not contain a training manifest, so their precise checkpoint-specific membership remains **unverified**. These are separate conclusions: published data exposure is established; a complete provenance chain from those rows to these weights is unavailable.

The audit fixes official source revision `df9a75aaddb674a7c4c193005031fc0536d325fb` and member 1 of each released model. Epistatic checkpoint SHA-256 begins `b2c1a8f8`; additive begins `38248de1`. Full hashes, original checkpoint names, training counters and missing metadata are in [checkpoint_metadata.json](checkpoint_metadata.json). No inference predictions or model performance were used to define overlap.

| Corrected cohort | Pairs / parents | Published training parents / pairs | Published validation parents / pairs | Both mutant endpoints match published measurements |
| --- | ---: | ---: | ---: | ---: |
| Full all-measured | 1,500 / 21 | 15 / 1,311 | 6 / 189 | 1,473 / 1,500 |
| Screened resolved | 885 / 20 | 15 / 780 | 5 / 105 | 876 / 885 |

Here “training” means the authors' `train_ptmul` partition and “validation” means `val`, independently of our corrected folds. Each parent match checks both the identifier and complete amino-acid sequence reconstructed from published single-mutant records. Every benchmark pair has at least one exact published mutant endpoint. Ten full-cohort pairs include a wild-type parent anchor; anchors are counted separately from mutant measurements.

The full cohort has 2,990 unique parent/endpoint combinations: **2,594 of 2,612** training-partition endpoints and **372 of 378** validation-partition endpoints match the published mutant tables. For the screened cohort, the corresponding counts are **1,553 of 1,559** and **207 of 210**. Matches require the same parent and exact full sequence. Missing matches remain explicit; they are not filled by approximate alignments or assumed unseen.

These endpoint counts are **not proof that both models supervised all those endpoints**. The additive recipe uses singles; the epistatic recipe uses direct doubles and pairs of single-mutant measurements for augmentation. [summary.json](summary.json) separates raw single and native-double candidate endpoints by partition and cohort. [endpoint_overlap.csv](endpoint_overlap.csv) records sequence hashes, mutation counts, exact CSV row numbers, wild-type anchors, and unknown checkpoint/augmentation membership. Native double encodings can contain a hidden single, so raw single/double categories may overlap. An endpoint occurring in a source measurement table also does not prove that our A-versus-B contrast was itself a training example.

Checkpoint metadata provides useful but incomplete recipe evidence:

- Additive member 1 records 729 training batches and 107 validation batches per epoch. At the example batch size of 256, these match `train_ptmul`'s 186,617 single rows and validation's 27,328 rows. The example configuration instead requests the broader `train` partition, which would give 843 training batches.
- Epistatic member 1 records 1,088 training batches and 150 validation batches. These match 186,617 single augmentation anchors plus 91,841 eligible direct-double rows **before deduplication**. The pinned loader deduplicates the latter to 90,073, producing 1,081 training batches. Thus the current example configuration and filtering code cannot be treated as an exact reconstruction of the released training run.
- The pinned loader's hidden-single filter uses Python list `or`, checking only the first mutation identity. The published archive's compilation script checks both identities. The audit reproduces and reports this difference. Augmentation draws and seeds are absent from the checkpoints; exact sampled pairs remain unknown.

Matching batch counts and checkpoint filenames support a recipe hypothesis; they do not uniquely establish a data manifest. No parent or endpoint is marked as certified checkpoint-unseen, and no claim is made that all 21 proteins were necessarily in actual checkpoint **training** rather than validation or another unrecorded recipe.

The independent sequence-similarity screen compares all 21 query parents against all 241 published `train_ptmul`/`val` parents. It uses Biopython 1.88's global affine-gap alignment, BLOSUM62, gap-open −11 and extension −1. Primary flags require **30% identity and 80% coverage of each sequence**; a sensitivity flag uses 25% identity with the same coverage. Identity counts exact matches over paired non-gap residues; coverage divides paired residues by each full sequence length. All 357 hits passing the sensitivity rule, including exact self matches, are exported in [homology_hits.csv](homology_hits.csv). These are declared screening rules, not a reproduction of an unspecified author “similarity” threshold or proof that remote homology is absent. Existing generic “clean” labels are not used as checkpoint evidence. ProteinMPNN backbone pretraining overlap is outside this supervised-head audit.

The [parent table](parent_overlap.csv), [pair table](pair_overlap.csv) and summary retain our HSSP/component identifiers and distinguish published membership from checkpoint uncertainty. The appropriate benchmark interpretation remains **descriptive internal comparison**. No clean external subset is certified by this audit.

## Sources and reproduction

Authoritative inputs are the [official pinned repository](https://github.com/Kuhlman-Lab/ThermoMPNN-D/tree/df9a75aaddb674a7c4c193005031fc0536d325fb), its [training configurations](https://github.com/Kuhlman-Lab/ThermoMPNN-D/tree/df9a75aaddb674a7c4c193005031fc0536d325fb/examples/configs), its [dataset loader](https://github.com/Kuhlman-Lab/ThermoMPNN-D/blob/df9a75aaddb674a7c4c193005031fc0536d325fb/thermompnn/datasets/v2_datasets.py), and the [authors' study-data release](https://zenodo.org/records/13345274). The latter's 34,418,203-byte `Megascale.tar.gz` matches published MD5 `935d9c165f80431d3f5fdacbe01b95da`. The summary records SHA-256 hashes of inputs, archive members and outputs, plus the original MegaScale raw-CSV archive identity.

Large inputs stay under ignored `Runs/thermompnn-overlap-20261129`, `Runs/vendor/ThermoMPNN-D`, and `Data/raw/megascale`. Public benchmark inputs are fixed under `Analysis/thermompnn_corrected/inputs`. The CPU script requires PyTorch, NumPy and Biopython; `--biopython-path` can point to an existing installation without modifying the training environment:

```powershell
python Analysis/thermompnn_overlap/test_audit.py
python Analysis/thermompnn_overlap/audit.py --biopython-path ../.venv/Lib/site-packages
```

The audit verifies the published archive checksum, uses restricted data-only pickle loading, checks mutation-to-sequence consistency, and loads checkpoints with `weights_only=True` on CPU. It performs no training or model inference and changes no upstream source or existing experiment artifacts.
