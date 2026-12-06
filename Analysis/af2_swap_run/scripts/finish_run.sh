#!/bin/bash
# Wait for capped workers, then run the 98 deferred deep-MSA endpoints,
# then verify. Same GPU, same worker count, same memfrac - only the depth
# ceiling is raised.
cd /home/kirti/af2_swap_run
echo "### watcher start $(date -Is)"
while :; do
  n=$(ps -eo pid,args | awk '$2=="/bin/bash" && $3=="./run_production.sh"' | wc -l)
  [ "$n" -eq 0 ] && break
  sleep 60
done
echo "### capped set drained $(date -Is); endpoints=$(ls outputs/predictions/*.done.txt 2>/dev/null | wc -l)"

echo "### launching deep-MSA pass (no depth cap) $(date -Is)"
rm -rf outputs/staging_s*
for s in 0 1 2 3; do
  SHARD=$s NSHARD=4 CUDA_VISIBLE_DEVICES=2 BATCH=20 MAX_STALL=3 \
    nohup ./run_production.sh > "logs/deep_s${s}_gpu2.log" 2>&1 &
  sleep 20
done
while :; do
  n=$(ps -eo pid,args | awk '$2=="/bin/bash" && $3=="./run_production.sh"' | wc -l)
  [ "$n" -eq 0 ] && break
  sleep 60
done
echo "### deep pass finished $(date -Is); endpoints=$(ls outputs/predictions/*.done.txt 2>/dev/null | wc -l)"

echo "### final verification $(date -Is)"
software/cf155-env/bin/python verify_predictions.py \
  outputs/cohort/manifest.json outputs/predictions outputs/verification_final.json
echo "### watcher done $(date -Is)"
