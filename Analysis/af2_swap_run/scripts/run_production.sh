#!/bin/bash
# Usage: SHARD=0 NSHARD=3 CUDA_VISIBLE_DEVICES=0 ./run_production.sh
set -uo pipefail
cd /home/kirti/af2_swap_run
export PATH=/home/kirti/af2_swap_run/software/cf155-env/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Unified memory lets AF2 spill into host RAM (503 GB) when the shared
# card has only ~2.3 GB free. Setting this to 0 caused every OOM.
export TF_FORCE_UNIFIED_MEMORY=1
# Capped at ~1.5 GB of the 48 GB card (0.03) so other users' jobs keep
# headroom. Unified memory still permits spillover to host RAM.
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.03
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY=software/cf155-env/bin/python
SHARD="${SHARD:-0}"; NSHARD="${NSHARD:-1}"
BATCH="${BATCH:-150}"; MAX_STALL="${MAX_STALL:-3}"; MAXDEPTH="${MAXDEPTH:-1000000000}"
STAGING="outputs/staging_s${SHARD}"

echo "### shard=$SHARD/$NSHARD start $(date -Is) GPU=$CUDA_VISIBLE_DEVICES pid=$$ batch=$BATCH"
pass=0; stall=0; prev=-1
while :; do
  read -r STAGED INCOMPLETE MISSING CHOSENLEN < <($PY stage_batch.py \
      outputs/cohort/manifest.json outputs/variant_msas \
      outputs/predictions "$STAGING" "$BATCH" "$SHARD" "$NSHARD" "$MAXDEPTH")
  echo "### s$SHARD pass=$pass staged=$STAGED group=$CHOSENLEN incomplete=$INCOMPLETE missing=$MISSING $(date -Is)"
  [ "$INCOMPLETE" -eq 0 ] && { echo "### s$SHARD COMPLETE $(date -Is)"; break; }

  if [ "$INCOMPLETE" -eq "$prev" ]; then
    stall=$((stall+1))
    echo "### s$SHARD WARNING stall $stall/$MAX_STALL at incomplete=$INCOMPLETE"
    if [ "$stall" -ge "$MAX_STALL" ]; then
      echo "### s$SHARD ABORT: no progress in $MAX_STALL passes; not retrying blindly"; exit 3
    fi
  else stall=0; fi
  prev="$INCOMPLETE"

  [ "$STAGED" -eq 0 ] && { echo "### s$SHARD ABORT: incomplete=$INCOMPLETE but 0 stageable (missing=$MISSING)"; exit 4; }

  timeout 21600 colabfold_batch --model-type alphafold2_ptm --model-order 1 --num-models 1 \
    --num-recycle 3 --recycle-early-stop-tolerance 0 \
    --random-seed 0 --num-seeds 3 \
    "$STAGING" outputs/predictions
  rc=$?
  echo "### s$SHARD pass=$pass group=$CHOSENLEN rc=$rc $(date -Is)"
  [ "$rc" -eq 124 ] && echo "### s$SHARD NOTE 6h timeout; resuming next pass"
  pass=$((pass+1))
  [ "$pass" -gt 80 ] && { echo "### s$SHARD stopping: pass cap"; break; }
done
echo "### shard=$SHARD end $(date -Is)"
