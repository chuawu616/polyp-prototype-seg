# Verification scripts (Nov 2026)

Scripts behind [`docs/verification.md`](../../docs/verification.md). Run them from anywhere; paths are resolved
against the repository root. They need the data in `data/polyp` and the checkpoints in `checkpoints/`.
`run_all.sh` regenerates every result into `docs/results/verification/` (GPU steps wait for `runs/.gpu.lock`, so it can
run while `scripts/run_followup.sh` trains):

```bash
PY=~/miniconda3/envs/polyp/bin/python bash tools/verification/run_all.sh
```

| Script | Checks | Section |
|---|---|---|
| `reevaluate_local.py <out_dir> [names]` | the 15 local checkpoints against `docs/results/reevaluation.csv` (unified + original protocol) | §2 |
| `decoder_equivalence.py` | first-refactor encoder (research-code PVTv2 copy + modified CASCADE, git `ffea48b`; full repository only) vs. official PVTv2 + EMCAD + hooks, every feature node | §2 |
| `followup_geometry.py` | the same η² for every saved epoch of the follow-up pseudo-label runs (`runs/followup/pseudo_*`) | §3.1, §5 |
| `superpixel_id_order.py <sp_dir> <n>` | GT-guided SLIC ids vs. superpixel centroid row / column (Spearman) | §3.1 |
| `gt_truncation.py` | foreground pixels lost by `gt.long()` after the training transform | §3.4 |
| `prototype_cosines.py` | pairwise cosine of stored prototypes (DINOv3 fb44, fb88, V3 node vs. projected) | §0 #8 |
| `v3_similarity_figure.py [out.png]` | the same V3 cosines as a heatmap, for the V3 checkpoint of the results table (`docs/figures/v3_prototype_similarity.png`) | §0 #11 |
| `subclass_geometry.py <out.json> <jobs>` | η² of row / column / boundary distance / colour given the sub-class, with colour-k-means and pure-geometry references | §4.3 |
| `background_dark_split.py` | whether the background colour split is the near-black frame / lumen | §4.3 |
| `seed_statistics.py <runs> <arm> ...` | multi-seed statistics from `train.log` files: validation-selected mDice, in-domain and out-of-domain means, per-seed differences, Welch and paired t-tests, optimism of test-set selection (server round: `docs/results/verification/followup_logs/server`) | §5.4 |
| `cross_machine.py [followup_logs]` | same settings on the lab server (Sep 2026) and locally (Nov 2026): test mDice at the validation-selected epoch split into in- / out-of-domain, validation Dice (same 145 images), and the last-10-epoch test mean where both runs scored the test sets every epoch | §5.4 |
| `log_statistics.py [train.log]` | best vs. last epoch of the logged runs, out-of-domain outlier, re-scoring statistics, test- vs. validation-selected epoch within one run | §4.1, §5.1 |
| `gpu_memory_probe.py <configs> [--set ...]` | peak GPU memory of a few training steps per scale, under a hard cap | §5 |
| `subclass_maps_figure.py --model title:config:ckpt ...` | side-by-side sub-class maps (`docs/figures/verification_*.jpg`, `v0_two_runs.jpg`, `pseudo_superpixel_sizes.jpg`) | §5.2, §5.3 |
| `export_tables.py <dir>` | JSON results -> CSV tables; the re-evaluation table also compares the legacy-protocol scores with the full-precision original logs (`archive/train_logs`, when present) | §2, §6 |
| `run_all.sh` | all of the above, into `docs/results/verification/` | §6 |

Two checks need no script of their own: `python tools/parse_logs.py --root archive/train_logs` rebuilds
`docs/results/experiments_raw.csv` from the original training logs (not published; the step is skipped without them), and
`python tools/summarize_runs.py docs/results/verification/followup_logs/server` rebuilds `docs/results/followup.md`.

`subclass_geometry.py` jobs are `name:config:checkpoint[:sim|multiclass]`, `colour_kmeans_<x>:M` or
`geo_<x>:rows|dist:M`, e.g.

```bash
python tools/verification/subclass_geometry.py runs/geometry.json \
  v0:configs/nonlearnable_v0_fb33.yaml:checkpoints/nonlearnable_v0_fb33.pth \
  pseudo_sp:configs/pseudo_fb33_superpixel.yaml:checkpoints/pseudo_fb33_superpixel.pth:multiclass \
  colour_kmeans_M3:3 geo_rows_M3:rows:3
```
