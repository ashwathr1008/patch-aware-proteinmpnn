# Mixed cohort artifacts

Regenerable, not canonical. Each builder re-derives these and refuses to write unless it
reproduces counts recorded independently in `Analysis/local_heads/cohort_audit.json`, so
the gate is the provenance and these files are a convenience.

| File | sha256 (uncompressed) | Built by |
|---|---|---|
| `mixed_pool_111900.json` | `8b746168889c4a33727aa0d5537b68729221824f26c54265409b147cf9b99def` | `Code/scorer/build_mixed_pool.py` |
| `mixed_masks.json` | `3a9ed5b57789838f67c648602bf9bacc5b7e0d0da082c910584a2f1c4d80ac29` | `Code/scorer/build_masks.py` |
| `contrasts.csv` | `5ba2a78a07a69e5391714e9abea8ce7fd6c0317626dd445fbd44d5b8da94aa89` | `Code/scorer/extract_mixed_features.py` |
| `frozen_contrasts.csv` | `09dfb77e8c28e2510df8ee5e1a8bf3dcd4d2bb14ca3105995ccca56ee7297f50` | `Analysis/three_heads_rerun/bridge_frozen.py --emit-frozen` |

## Reproducing from the repository alone

All inputs are tracked here with Git LFS; nothing needs downloading.

```
python Code/scorer/build_mixed_pool.py \
    Data/raw/.../Tsuboyama2023_Dataset2_Dataset3_20230416.csv \
    Data/processed/vani_training_v2/stability_pairs.json \
    Analysis/local_heads/cohort_members.csv  mixed_pool_111900.json

python Code/scorer/build_masks.py --manifest ... --pool mixed_pool_111900.json \
    --members Analysis/local_heads/cohort_members.csv --output mixed_masks.json

python Code/scorer/extract_mixed_features.py --manifest ... --pool ... --members ... \
    --output <cache dir> --mpnn-dir <ProteinMPNN>
```

Step 1 must print 224,010 / 86,624 / 4,029 / 22,980 / 111,900 and step 2 must reproduce all
30,082 recorded swap masks, or neither writes anything. Step 3 takes about 13 minutes on
one GPU and emits a 2.86 GB cache of 114,704 arrangements, which is why the cache itself is
not in the repository.

## What the cohort is

113,737 pairs: the 111,900-pair resolved mixed training pool (43,729 single substitutions,
68,171 two-site changes) over 98 parents, plus the pilot's own 952 validation and 885 test
swaps, whose pair IDs are identical to `cohort_members.csv`. No parent and no HSSP family
appears in both training and test.
