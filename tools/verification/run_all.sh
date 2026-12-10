#!/usr/bin/env bash
# Regenerate every number of docs/verification.md into docs/results/verification/.
#
#   PY=~/miniconda3/envs/polyp/bin/python bash tools/verification/run_all.sh
#
# Needs data/polyp (PraNet split), checkpoints/*.pth, weights/*.pth, the superpixel cache runs/cache/superpixels_pps50
# (tools/precompute_superpixels.py) and, for the follow-up analyses, the finished runs of scripts/run_followup.sh.
# The GPU steps run under one hold of runs/.gpu.lock (plus a memory cap), so this can run while scripts/run_followup.sh
# trains: they wait until the current training run has finished and the next run waits for them (~45 min).
# CPU-only steps run immediately, with few threads so they do not starve a running training.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-python}
OUT=docs/results/verification
LOG=$OUT/logs
mkdir -p "$OUT" "$LOG" runs
export PROTOSEG_GPU_MEM_FRACTION=${PROTOSEG_GPU_MEM_FRACTION:-0.5}
cpu() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$@"; }
gpu() { "$@"; }  # the lock is held for the whole GPU section below
step() { echo "[$(date '+%F %T')] $*"; }

# ---- CPU only
step "superpixel ids vs. position";   cpu $PY -W ignore tools/verification/superpixel_id_order.py runs/cache/superpixels_pps50 12 > $OUT/superpixel_id_order.txt 2> $LOG/superpixel_id_order.err
step "ground-truth truncation";       cpu $PY -W ignore tools/verification/gt_truncation.py > $OUT/gt_truncation.txt 2> $LOG/gt_truncation.err
step "prototype cosines";             cpu $PY -W ignore tools/verification/prototype_cosines.py > $OUT/prototype_cosines.txt 2> $LOG/prototype_cosines.err
step "V3 prototype similarity figure"; cpu $PY -W ignore tools/verification/v3_similarity_figure.py docs/figures/v3_prototype_similarity.png > $LOG/v3_similarity_figure.out 2> $LOG/v3_similarity_figure.err
step "reference partitions (colour k-means, pure geometry)"
cpu $PY -W ignore tools/verification/subclass_geometry.py $OUT/subclass_geometry.json \
  colour_kmeans_M3:3 colour_kmeans_M4:4 colour_kmeans_M5:5 colour_kmeans_M8:8 geo_rows_M3:rows:3 geo_rings_M3:dist:3 \
  > $LOG/subclass_geometry_references.out 2> $LOG/subclass_geometry_references.err
if [ -d archive/train_logs ]; then  # the original logs are not in the public repository
step "original training logs -> experiments_raw.csv"
$PY tools/parse_logs.py --root archive/train_logs --out $LOG/experiments_raw_rebuilt.csv > /dev/null
python3 - $LOG/experiments_raw_rebuilt.csv > $OUT/experiments_raw_rebuild.txt <<'PYEOF'
import csv, sys
a = list(csv.DictReader(open('docs/results/experiments_raw.csv'))); b = list(csv.DictReader(open(sys.argv[1])))
key = lambda r: (r['log'], r['experiment'], r['start'])
A, B = {key(r): r for r in a}, {key(r): r for r in b}
diff = [(k, c) for k in A if k in B for c in a[0] if A[k][c] != B[k][c]]
print(f'docs/results/experiments_raw.csv: {len(a)} runs; rebuilt from archive/train_logs: {len(b)} runs; '
      f'missing {len(set(A) - set(B))}, extra {len(set(B) - set(A))}, differing cells {len(diff)}')
PYEOF
fi
step "RQ1 statistics and multi-seed statistics (logs only)"
cpu $PY -W ignore tools/verification/log_statistics.py > $OUT/log_statistics.txt 2> $LOG/log_statistics.err
cpu $PY tools/verification/seed_statistics.py $OUT/followup_logs/server linear proto_fb88 > $OUT/seed_statistics_server.txt 2> $LOG/seed_statistics.err
step "copy the train.log of the finished local follow-up runs"
for d in runs/followup/*/; do
  [ -f "$d/DONE" ] || continue
  mkdir -p $OUT/followup_logs/local/$(basename $d) && cp -p $d/train.log $d/DONE $OUT/followup_logs/local/$(basename $d)/
done
# second round of seeds, from the copied logs (so the lean repository, which has no runs/, regenerates it too)
cpu $PY tools/verification/seed_statistics.py $OUT/followup_logs/local linear proto_fb88 linear_legacy > $OUT/seed_statistics_local.txt 2>> $LOG/seed_statistics.err
step "same settings on two machines (logs only)"
cpu $PY tools/verification/cross_machine.py $OUT/followup_logs > $OUT/cross_machine.txt 2> $LOG/cross_machine.err

# ---- GPU, one job at a time, under a single hold of the lock
step "waiting for the GPU lock"
exec 9>> runs/.gpu.lock
flock -x 9
step "GPU lock acquired"
step "re-evaluation of the 15 checkpoints (waits for the GPU)"
gpu $PY -W ignore tools/verification/reevaluate_local.py $OUT/reevaluation_local > $LOG/reevaluation_local.out 2> $LOG/reevaluation_local.err
if [ -f protoseg_polyp/models/emcad.py ]; then  # full repository only (original decoder + git history)
  step "decoder equivalence"
  gpu $PY -W ignore tools/verification/decoder_equivalence.py > $OUT/decoder_equivalence.txt 2> $LOG/decoder_equivalence.err
fi
step "sub-class geometry of the checkpoints"
gpu $PY -W ignore tools/verification/subclass_geometry.py $OUT/subclass_geometry.json \
  fb88:configs/pvt_proto_fb88.yaml:checkpoints/pvt_proto_fb88.pth \
  fb88_rerun:configs/pvt_proto_fb88.yaml:checkpoints/pvt_proto_fb88_rerun.pth \
  kl_fb33:configs/pvt_proto_kl_fb33.yaml:checkpoints/pvt_proto_kl_fb33.pth \
  specialize_fhb524:configs/pvt_specialize_fhb524_warm10.yaml:checkpoints/pvt_specialize_fhb524_warm10.pth \
  hybrid_fhb424:configs/pvt_specialize_hybrid_fhb424_warm10.yaml:checkpoints/pvt_specialize_hybrid_fhb424_warm10.pth \
  dinov3_fb44:configs/dinov3_concat_ft_proto_fb44.yaml:checkpoints/dinov3_concat_ft_proto_fb44.pth \
  dinov3_specialize:configs/dinov3_specialize_fhb424_warm10.yaml:checkpoints/dinov3_specialize_fhb424_warm10.pth \
  v3_dd4:configs/nonlearnable_v3_dd4.yaml:checkpoints/nonlearnable_v3_dd4.pth \
  v3_dd4_imagenet:configs/nonlearnable_v3_dd4.yaml:checkpoints/nonlearnable_v3_dd4_imagenet_init.pth \
  v0_fb33:configs/nonlearnable_v0_fb33.yaml:checkpoints/nonlearnable_v0_fb33.pth \
  pseudo_student:configs/pseudo_fb33.yaml:checkpoints/pseudo_fb33.pth:multiclass \
  pseudo_teacher:configs/pseudo_fb33.yaml:checkpoints/pseudo_fb33.pth:sim \
  pseudo_sp_student:configs/pseudo_fb33_superpixel.yaml:checkpoints/pseudo_fb33_superpixel.pth:multiclass \
  pseudo_sp_teacher:configs/pseudo_fb33_superpixel.yaml:checkpoints/pseudo_fb33_superpixel.pth:sim \
  v0_server_ppd_original:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_original.pth \
  v0_server_ppd_corrected:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_corrected.pth \
  > $LOG/subclass_geometry_models.out 2> $LOG/subclass_geometry_models.err
step "background dark-region split"
gpu $PY -W ignore tools/verification/background_dark_split.py > $OUT/background_dark_split.txt 2> $LOG/background_dark_split.err
if ls runs/followup/*/DONE > /dev/null 2>&1; then
  step "follow-up runs: dark split and sub-class geometry per epoch"
  gpu $PY -W ignore tools/verification/background_dark_split.py \
    sp50_fixed:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp50_fixed/best.pth \
    sp800_fixed:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp800_fixed/best.pth \
    >> $OUT/background_dark_split.txt 2>> $LOG/background_dark_split.err
  [ -f runs/followup/geometry.json ] && [ ! -f $OUT/followup_geometry.json ] && cp runs/followup/geometry.json $OUT/followup_geometry.json
  gpu $PY -W ignore tools/verification/followup_geometry.py --out $OUT/followup_geometry.json > $LOG/followup_geometry.out 2> $LOG/followup_geometry.err
  $PY tools/summarize_runs.py runs/followup --out $OUT/followup_runs.md > /dev/null
fi
if [ -f runs/followup/v0_ppd_corrected/best.pth ] && [ -f checkpoints/followup_server_v0_ppd_corrected.pth ]; then
  step "figure V2: V0 original checkpoint and the four re-runs"
  gpu $PY -W ignore tools/verification/subclass_maps_figure.py --out docs/figures/verification_v0_ppd.jpg \
    --model "V0 original checkpoint:configs/nonlearnable_v0_fb33.yaml:checkpoints/nonlearnable_v0_fb33.pth" \
    --model "re-run 1, original PPD:configs/nonlearnable_v0_fb33.yaml:runs/followup/v0_ppd_original/best.pth" \
    --model "re-run 2, original PPD:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_original.pth" \
    --model "re-run 1, corrected PPD:configs/nonlearnable_v0_fb33.yaml:runs/followup/v0_ppd_corrected/best.pth" \
    --model "re-run 2, corrected PPD:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_corrected.pth" \
    > $LOG/figure_v2.out 2> $LOG/figure_v2.err
  step "figure: two corrected-PPD V0 runs, and their dark split"
  gpu $PY -W ignore tools/verification/subclass_maps_figure.py --out docs/figures/v0_two_runs.jpg \
    --model "V0, run 1:configs/nonlearnable_v0_fb33.yaml:runs/followup/v0_ppd_corrected/best.pth" \
    --model "V0, run 2:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_corrected.pth" \
    > $LOG/figure_v0_two_runs.out 2> $LOG/figure_v0_two_runs.err
  gpu $PY -W ignore tools/verification/background_dark_split.py \
    v0_corrected_run1:configs/nonlearnable_v0_fb33.yaml:runs/followup/v0_ppd_corrected/best.pth \
    v0_corrected_run2:configs/nonlearnable_v0_fb33.yaml:checkpoints/followup_server_v0_ppd_corrected.pth \
    >> $OUT/background_dark_split.txt 2>> $LOG/background_dark_split.err
fi
if [ -f runs/followup/pseudo_sp800_fixed/best.pth ]; then
  step "figure: pseudo-label, pixel-level vs two superpixel sizes (all per-image ids)"
  gpu $PY -W ignore tools/verification/subclass_maps_figure.py --out docs/figures/pseudo_superpixel_sizes.jpg \
    --model "pixel-level:configs/pseudo_fb33.yaml:runs/followup/pseudo_px30/best.pth" \
    --model "superpixel, ~3 d1 px:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp50_fixed/best.pth" \
    --model "superpixel, ~50 d1 px:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp800_fixed/best.pth" \
    > $LOG/figure_pseudo_sizes.out 2> $LOG/figure_pseudo_sizes.err
fi
step "GPU memory of 3-scale training (with and without activation checkpointing)"
gpu $PY -W ignore tools/verification/gpu_memory_probe.py configs/pvt_linear.yaml configs/pvt_proto_fb88.yaml \
  --set model.encoder.grad_checkpoint=true > $OUT/gpu_memory_probe.txt 2> $LOG/gpu_memory_probe.err
gpu $PY -W ignore tools/verification/gpu_memory_probe.py configs/pvt_linear.yaml >> $OUT/gpu_memory_probe.txt 2>> $LOG/gpu_memory_probe.err

flock -u 9
exec 9>&-

step "tables"
$PY tools/verification/export_tables.py $OUT
step "done -> $OUT"
