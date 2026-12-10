#!/usr/bin/env bash
# Follow-up experiments, run sequentially on one GPU. Safe to re-run: finished runs (runs/followup/<name>/DONE) are
# skipped, an interrupted run resumes after its last finished epoch (state.pth), and a run that never finished an
# epoch is moved aside (<name>.incomplete-<time>) and restarted.
#
#   PY=~/miniconda3/envs/polyp/bin/python bash scripts/run_followup.sh     # DRY_RUN=1 prints the commands only
#   ONLY=superpixel|v0|seeds bash scripts/run_followup.sh                    # run one block only
#
# Every run: seed fixed, best.pth selected on a 10 % validation split of the training set; the test sets are only
# reported, and scored when best.pth changes, at save_epochs and at the last epoch (eval.test_each_epoch=false).
#
# GPU safety (a 16 GB card that also drives the desktop; oversubscribing it under WSL hung the driver and froze the
# machine on 2026-11-11):
#   * activation checkpointing in the PVTv2 encoder (model.encoder.grad_checkpoint=true): same gradients, peak memory
#     at the 1.25x scale 14+ GiB -> ~6.7 GiB;
#   * a hard cap per process (PROTOSEG_GPU_MEM_FRACTION, default 0.75 = ~12 GiB): an overrun is a clean CUDA
#     out-of-memory error (the run is marked FAILED, the queue continues) instead of a driver hang;
#   * one GPU job at a time: every run holds runs/.gpu.lock; run analyses with
#       flock -x runs/.gpu.lock <command>      (waits for the current run to finish)
#     or on the CPU with CUDA_VISIBLE_DEVICES= ;
#   * runs/gpu_log.csv records GPU memory / utilisation / temperature / power every minute (post-mortem of a crash).
#
# Times measured on an RTX 5060 Ti with 6 CPU cores:
# 1. superpixel (~2 h): the original superpixel run grouped superpixel ids over the whole batch (no per-image offset);
#    legacy vs. fixed grouping at the original granularity (50 px at 352, ~3 px at d1), the fixed grouping at the
#    intended granularity (800 px at 352, ~50 px at d1), and the pixel-level pseudo-label head as control. 30 epochs each.
# 2. v0 (~2 h): V0 with the original (temperature-scaled) vs. corrected PPD.
# 3. seeds (~1-1.5 days): linear head vs. vanilla prototypes fb88 (same loss), plus the original linear recipe; 3 seeds each.
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:-0}
PY=${PY:-python}
OUT=runs/followup
SP50=${SP50:-runs/cache/superpixels_pps50}
SP800=${SP800:-runs/cache/superpixels_pps800}
COMMON="data.val_fraction=0.1 eval.test_each_epoch=false model.encoder.grad_checkpoint=true"
ONLY=${ONLY:-all}
LOCK=runs/.gpu.lock
export PROTOSEG_GPU_MEM_FRACTION=${PROTOSEG_GPU_MEM_FRACTION:-0.75}
mkdir -p "$OUT"

gpu_log() {  # one line per minute; a hung driver shows up as TIMEOUT
  echo "time,memory.used_MiB,memory.total_MiB,utilization_pct,temperature_C,power_W" >> runs/gpu_log.csv
  while true; do
    line=$(timeout 15 nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw \
           --format=csv,noheader,nounits 2>&1) || line="TIMEOUT"
    echo "$(date '+%F %T'),$line" >> runs/gpu_log.csv
    sleep 60
  done
}

run() {  # run <name> <config> [--set overrides...]
  local name=$1 cfg=$2; shift 2
  local dir="$OUT/$name"
  if [ -f "$dir/DONE" ]; then echo "[skip] $name"; return; fi
  if [ -d "$dir" ] && [ ! -f "$dir/state.pth" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    mv "$dir" "$dir.incomplete-$(date +%m%d-%H%M)"
  fi
  if [ -f "$dir/state.pth" ]; then echo "[$(date '+%F %T')] resume $name"; else echo "[$(date '+%F %T')] start $name"; fi
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "  flock -x $LOCK $PY tools/train.py $cfg --out $dir --set $COMMON $*"; return; fi
  mkdir -p "$dir"
  if CUDA_VISIBLE_DEVICES=$GPU flock -x "$LOCK" $PY tools/train.py "$cfg" --out "$dir" --set $COMMON "$@" \
      >> "$dir/stdout.log" 2>&1; then
    date '+%F %T' > "$dir/DONE"; echo "[$(date '+%F %T')] done  $name"
  else
    echo "[$(date '+%F %T')] FAILED $name (see $dir/stdout.log)"
  fi
}

superpixels() {  # superpixels <dir> <pixels_per_sp>; skipped if the folder already holds one map per training image
  local n_img n_sp
  n_img=$(ls data/polyp/TrainDataset/images | wc -l)
  n_sp=$(ls "$1" 2>/dev/null | grep -c '\.npy$')
  if [ -f "$1/DONE" ] || [ "$n_sp" -ge "$n_img" ]; then echo "[skip] superpixels $1 ($n_sp maps)"; return; fi
  echo "[$(date '+%F %T')] superpixels -> $1 (pixels_per_sp=$2)"
  [ "${DRY_RUN:-0}" = 1 ] && return
  $PY tools/precompute_superpixels.py --train_root data/polyp/TrainDataset --save_dir "$1" --pixels_per_sp "$2" \
    && date '+%F %T' > "$1/DONE"
}

want() { [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]; }

if [ "${DRY_RUN:-0}" != 1 ]; then
  gpu_log & LOGGER=$!
  trap 'kill $LOGGER 2>/dev/null' EXIT
fi

# ---- 1. superpixel grouping
if want superpixel; then
  superpixels "$SP50" 50
  superpixels "$SP800" 800
  EP="train.save_epochs=[1,3,5,10,30]"
  run pseudo_px30         configs/pseudo_fb33.yaml            train.seed=0 train.epochs=30 "$EP"
  run pseudo_sp50_legacy  configs/pseudo_fb33_superpixel.yaml train.seed=0 "$EP" data.superpixel_root=$SP50  model.head.legacy_sp_ids=true
  run pseudo_sp50_fixed   configs/pseudo_fb33_superpixel.yaml train.seed=0 "$EP" data.superpixel_root=$SP50  model.head.legacy_sp_ids=false
  run pseudo_sp800_fixed  configs/pseudo_fb33_superpixel.yaml train.seed=0 "$EP" data.superpixel_root=$SP800 model.head.legacy_sp_ids=false
fi

# ---- 2. V0 PPD (before the seeds: V0's concentric rings are the only geometric sub-classes not explained by a bug)
if want v0; then
  run v0_ppd_original  configs/nonlearnable_v0_fb33.yaml train.seed=0 "train.save_epochs=[1,5,20,100]"
  run v0_ppd_corrected configs/nonlearnable_v0_fb33.yaml train.seed=0 "train.save_epochs=[1,5,20,100]" loss.ppd.legacy_scaled=false
fi

# ---- 3. seeds (interleaved, so a partial run still gives paired comparisons)
# The original prototype scripts trained with the edge-weighted BCE, the linear baseline script with the inactive
# weighting (deprecated reduce='none'). linear_s* uses the prototype recipe, so linear vs. fb88 differ in the head only;
# linear_legacy_s* repeats the original baseline recipe and isolates the effect of the loss. It is also the exact
# setting of the server's linear_s* (Sep 2026, lean code: deprecated reduce='none' for every head, same seeds), which
# scored the test sets every epoch; linear_legacy_s* does the same (+~35 s per epoch), so the two machines can be
# compared over the whole test curve, not only at the validation-selected epoch (added 2026-11-18, before
# linear_legacy_s0 started; test scores are never used for selection, so the val-selected numbers are unaffected).
if want seeds; then
  for s in 0 1 2; do
    run linear_s$s        configs/pvt_linear.yaml     train.seed=$s loss.structure.legacy_reduce=false
    run proto_fb88_s$s    configs/pvt_proto_fb88.yaml train.seed=$s
    run linear_legacy_s$s configs/pvt_linear.yaml     train.seed=$s eval.test_each_epoch=true
  done
fi
echo "[$(date '+%F %T')] all done — summarise with: $PY tools/summarize_runs.py $OUT"
