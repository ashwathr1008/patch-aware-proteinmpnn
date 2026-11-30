#!/usr/bin/env bash
# Launch the clean-re-run campaigns, one process per arm, spread across the three cards.
#
# Every arm runs under one driver at one commit with deterministic initialisation, which is
# the point of the re-run: the 25 November campaigns seeded after building the head, so their
# numbers depended on position in the head/seed/fold loop and none of them reproduced.
#
# Each process holds the whole feature tensor on its card (9.2 GB at 173 channels, 7.9 GB at
# 149) and the cards have 47 GB, so two arms share a card comfortably. The fits are bound by
# kernel launch latency on a 15,360-parameter model, not by compute or by data, so running
# several processes per card interleaves their launches and is close to free. OMP_NUM_THREADS
# is held down deliberately: with the tensor resident there is almost no host-side work left,
# and five processes each claiming 32 intraop threads would thrash 64 cores for nothing.
#
# Arms, 360 fits in total:
#
#   b173   primary      3 heads x 8 folds x 3 seeds   173 channels
#   a149   ablation     3 heads x 8 folds x 3 seeds   149 channels, the -24-channel contrast
#   d25    data curve   2 heads x 8 folds x 3 seeds   25% of each family's training rows
#   d50    data curve   2 heads x 8 folds x 3 seeds   50%
#   e128   capacity     2 heads x 8 folds x 3 seeds   --hidden 128 at full data
#   c152   channels     3 heads x 8 folds x 3 seeds   149 + the three scalar summaries
#
# Every arm runs exactly --max-steps optimizer updates per epoch. That is not free, as the
# design document claimed: the driver used to take min(max_steps, len(train)//batch_size), so
# at 50% three folds fell to 399/308/338 steps and at 25% every fold ran 154-222. The curve
# was confounded with training length in the direction that flatters the thesis. Fixed in the
# driver; the full-data arms are unaffected because the cap always bound for them.
#
# The curve's 100% point comes from b173, which is only legitimate now that initialisation no
# longer depends on loop position -- under the old driver that point was incomparable.
set -euo pipefail

RUNS="${RUNS:-$HOME/work/runs}"
OUT="${OUT:-$RUNS/rerun}"
S173="$RUNS/fullchain2/decoder_states.npy"
S149="$RUNS/fullchain/decoder_states.npy"
LENGTHS="$RUNS/fullchain/lengths.npy"
CONTRASTS="$RUNS/fullchain/contrasts.csv"
FROZEN="$RUNS/frozen/frozen_contrasts.csv"
PY="${PY:-/usr/bin/python3}"   # pinned: the only interpreter on this host with torch+CUDA
ALL_HEADS="whole_chain_mean,local_mean,local_attention"
POOLED="whole_chain_mean,local_mean"

for f in "$S173" "$S149" "$LENGTHS" "$CONTRASTS" "$FROZEN"; do
  [ -r "$f" ] || { echo "missing input: $f" >&2; exit 1; }
done
mkdir -p "$OUT"
COMMIT="$(git -C "$(dirname "$0")/../.." rev-parse --short HEAD)"
echo "driver commit $COMMIT -> $OUT"

PIDS=()

launch() {
  local name="$1" gpu="$2" states="$3" heads="$4"; shift 4
  # Test for the summary, not the directory. run() mkdirs before fitting, so an arm that
  # died mid-campaign leaves a directory with no summary.json -- and a directory test would
  # then report "skip" on the retry and let the campaign look complete with an arm missing.
  if [ -r "$OUT/$name/summary.json" ]; then
    echo "skip $name (already complete)"; return 0
  fi
  if [ -e "$OUT/$name" ]; then
    echo "re-running $name (incomplete: no summary.json)" >&2
    mv "$OUT/$name" "$OUT/$name.incomplete.$(date +%s)"
  fi
  echo "launch $name on gpu $gpu: $*"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  nohup "$PY" -B "$(dirname "$0")/train_three_heads.py" \
    --states "$states" --lengths "$LENGTHS" --contrasts "$CONTRASTS" --frozen "$FROZEN" \
    --output "$OUT/$name" --folds 8 --fold-seed 7 --seeds 7,17,27 --heads "$heads" \
    "$@" > "$OUT/$name.log" 2>&1 &
  PIDS+=("$!")
  echo "$name gpu=$gpu pid=$! commit=$COMMIT" >> "$OUT/manifest.txt"
}

# Card 0 and card 1 each take one three-head arm plus one two-head arm; card 1 also drives
# the display and holds ~2.2 GB of desktop, which leaves ample room. Card 2 takes the rest.
launch b173 0 "$S173" "$ALL_HEADS"
launch a149 1 "$S149" "$ALL_HEADS"
launch e128 2 "$S173" "$POOLED" --hidden 128
launch d50  0 "$S173" "$POOLED" --train-fraction 0.50
launch d25  1 "$S173" "$POOLED" --train-fraction 0.25
launch c152 2 "$S173" "$ALL_HEADS" --channels c152

echo "--- launched; tail $OUT/<arm>.log ---"
# Collect every child before reporting, and do not let one failed arm abort the wait: the
# completion line is the only signal that the campaign is over, and `set -e` with a bare
# `wait` would swallow it and leave the surviving arms unreported.
failed=0
for pid in ${PIDS+"${PIDS[@]}"}; do
  wait "$pid" || { echo "arm with pid $pid exited nonzero" >&2; failed=$((failed + 1)); }
done
echo "--- all arms finished; $failed failed ---"
exit 0
