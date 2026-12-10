# Verification (Nov 2026)

After the project ended, the whole pipeline was checked again, from the methods to the conclusions, on a second machine
(RTX 5060 Ti, PyTorch 2.12; the original runs used an RTX A6000 with PyTorch 2.6). This page lists what was confirmed,
what was wrong, the follow-up experiments that settle each point, and how to regenerate every number. Scripts are in
[`tools/verification/`](../tools/verification/README.md); their outputs are in
[`results/verification/`](results/verification/).

## 0. Summary

**Confirmed**

- The 15 kept checkpoints reproduce the re-evaluation in [`results/reevaluation.csv`](results/reevaluation.csv) on the
  second machine, under the unified protocol and under each run's original protocol (differences ≤ 5.1×10⁻⁵, the
  rounding of the 4-decimal table). For the 14 with an original training log, the original-protocol Dice per dataset
  matches the full-precision logged value within 1.8×10⁻⁵.
- Replacing the research code's PVTv2 copy and modified CASCADE decoder by the official PVTv2 and official EMCAD with
  forward hooks gives identical outputs at every feature node (maximum absolute difference 0.0).
- [`results/experiments_raw.csv`](results/experiments_raw.csv) rebuilds exactly from the 125 original training logs
  (82 runs, 0 differing cells), and all 66 re-evaluated models marked as verified match their logged epoch. The logs
  themselves are not part of the public repository.
- The re-scoring statistics in [`results.md`](results.md), the superpixel granularity (≈ 3.2 d1 pixels per
  superpixel), the PPD temperature issue and fb88's prototype usage (top two foreground prototypes 87 %, background 91 %)
  agree with the code and checkpoints.
- **RQ1 holds** (prototype heads are on par with the linear head, not better): see §4.1 and the two rounds of seeds in §5.4.

**Found wrong** (details in §3)

| # | Issue | Effect | Status |
|---|---|---|---|
| 1 | Superpixel pseudo-labels grouped superpixels **with the same id across the images of a batch**; GT-guided SLIC numbers superpixels top to bottom | The "horizontal band" sub-classes are an implementation artifact, not a property of the features | Fixed (`legacy_sp_ids`); causal re-run confirms it (§5.2) |
| 2 | The edge weighting of the structure loss was inactive **only in the linear / MLP baselines** and active in every prototype script | The original prototype-vs-linear comparison changed the loss as well as the head | Fixed (`legacy_reduce`, set per config to reproduce each original run); both losses compared with three seeds (§5.4) |
| 3 | The baseline 0.866 was attributed to the EMCAD paper; it is **the TA's model scored with the TA's test script** | It is a soft-Dice score, comparable with the legacy protocol (fb88: 0.875), not with the unified one (0.876) | Documentation fixed (§3.3) |
| 4 | The linear-head range "0.872–0.876" mixed two decoders and left out a third re-training (best 0.8625) | The linear range was overstated | Documentation fixed |
| 5 | "Every mechanism learns geometric sub-classes" over-generalised | Most learnable heads collapse; only V0 is clearly geometric | Rewritten with η² (§4.3) |
| 6 | Non-learnable heads take labels with `gt.long()`, which drops 4.4 % of the foreground pixels (at the boundary) | Minor: boundary pixels enter Sinkhorn as background | Recorded |
| 7 | DINOv3 is loaded from the `main` branch with `torch.hub` (unpinned, extra packages) | Reproducibility risk; scores still match | Recorded |
| 8 | The DINOv3 prototype-similarity figure (0.97–0.99) is not the table's model | Its fine-tuned panel is the last-block-only fb44 model; the table's multi-layer model goes 0.64–0.84 (frozen) → 0.83–0.91 (fine-tuned, selected epoch) → 0.96–0.98 (last epoch): same trend | Explained |
| 9 | The fb88 re-run (0.866) has no training log | "Same settings" cannot be checked; run-to-run noise is estimated from seeds instead (std 0.003–0.008) | Done (§5.4) |
| 10 | The same V0 setting gives different layouts on different runs | A change from sectors to rings cannot be attributed to the PPD fix | Shown with four re-runs (§5.3) |
| 11 | The V3 similarity figure in [`journey.md`](journey.md) (0.38–0.90 → 0.61–0.95) comes from a different V3 run than the table's checkpoint | For the table's checkpoint: 0.45–0.91 → 0.60–0.97; same trend | Redrawn as [`figures/v3_prototype_similarity.png`](figures/v3_prototype_similarity.png) |
| 12 | `tools/make_tables.py` rounded the 4-decimal CSV a second time (8 rows, 13 cells; e.g. 0.93747 → 0.9375 → 0.938) | Tables in README, `results.md`, `checkpoints/README.md`, `journey.md` | Fixed: the 15 re-evaluated checkpoints are rounded from full precision |
| 13 | The non-learnable prototype scripts (V2, V3, V0, pseudo-label) train at a single scale; all other models at 0.75 / 1 / 1.25 | Part of the gap of V0 and the pseudo-label teacher to the linear head may come from this | Stated in `results.md` |

## 1. Scope

- Data: PraNet split, 1,450 training images (Kvasir 900 + ClinicDB 550) and 798 test images (62 / 100 / 60 / 380 / 196),
  counted one by one.
- Code: the package of this repository; 49 unit tests pass, 4 are skipped (DINOv3, needs the model code from
  `torch.hub`).

## 2. Reproducibility

| Item | Method | Result |
|---|---|---|
| Third-party code replacement | Research-code PVTv2 copy + modified CASCADE vs. official PVTv2 + EMCAD + hooks, same weights; x1–x4, dd1–dd4, d1 | Max abs. difference 0.0 |
| 15 checkpoints | Unified + original protocol vs. `reevaluation.csv` (4 decimals); original protocol vs. the full-precision logs | ≤ 5.1×10⁻⁵ (rounding); ≤ 1.8×10⁻⁵ vs. the logs |
| Parallel evaluation | DataLoader workers, same transforms and order | Bit-identical to the per-image loop |
| Result tables | `tools/make_tables.py` from `reevaluation.csv` vs. `results.md` | All generated rows identical (after the rounding fix, #12) |
| Training logs | `tools/parse_logs.py` on the 125 original logs vs. `experiments_raw.csv` | 82 runs identical; 66 verified rows match their epoch (±5×10⁻⁵) |

## 3. Issues in the methods and code

### 3.1 Superpixel ids grouped across images (major)

**Problem.** `tools/precompute_superpixels.py` numbers the superpixels of every image from 0. During training,
`_assign_superpixel` flattened the whole batch and grouped pixels with `torch.unique(sp)` without an image offset, so
**superpixel j of all 16 images in a batch became one unit**: its mean feature entered Sinkhorn as a single item. The
original research code (`networks_prototype_pseudo_v2.py`) and the refactored code behaved the same way.

**Why this gives horizontal bands.** GT-guided SLIC numbers superpixels from top to bottom: on 12 training images, the
Spearman correlation between superpixel id and centroid row is **+1.000** in foreground and background. "Id j" therefore
sits at about the same height in every image, the merged unit is "the batch's mean feature at that height", and
Sinkhorn can only split by height.

**Evidence.** Share of the background sub-class variance explained by the row (η², §4.3) on the test images:

| Model | Background η²(row) | Background η²(column) |
|---|---|---|
| Pseudo-label, per pixel (no superpixels) | 0.015 | 0.009 |
| Pseudo-label + superpixel (original) | **0.869** | 0.006 |

If "the features only carry position" caused the bands, the per-pixel version would show them too; it does not.

**Fix.** `PseudoLabelHead(legacy_sp_ids=False)` offsets the ids per image; `configs/pseudo_fb33_superpixel.yaml` sets
`legacy_sp_ids: true` to reproduce the original checkpoint. Unit test: `test_superpixel_ids_are_grouped_per_image`.
A causal re-run (§5.2) brings the bands back with the old grouping and removes them with the fix.

### 3.2 Edge weighting of the structure loss inactive only in the linear baseline (major)

**Problem.** Only the linear / MLP baseline scripts (`2_cascade/train_polyp.py`, `4_non_learnable/train_polyp.py`,
`train_dinov3.py`) call BCE with the deprecated `reduce='none'`, which PyTorch treats as `reduction='mean'`; the edge
weighting then disappears. **Every prototype script** (cascade, KL, DINOv3 prototype / specialise, V2, V3, V0) uses
`reduction='none'`, so the weighting is active. On the same inputs, the old call gives 0.79845 (the unweighted mean) and
the correct one 0.80217.

**Effect.** Every original prototype-vs-linear comparison changed the head and the BCE weighting together, and the
refactored code at first used the old call for all configs, so the prototype configs did not reproduce their runs.

**Fix.** `structure_loss(..., legacy_reduce=False)`; `pvt_linear`, `dinov3_frozen_mlp` and `dinov3_concat_ft_mlp` set
`legacy_reduce: true`. Unit test: `test_structure_loss_edge_weighting`. §5.4 compares the heads with each loss.

### 3.3 Where 0.866 comes from

The EMCAD paper (Rahman et al., CVPR 2024) trains and tests on ClinicDB, ColonDB, ETIS, Kvasir and BKAI **separately**
with 80:10:10 splits (PVT-EMCAD-B2 Dice 92–95); it reports no result under the PraNet cross-dataset protocol and no 0.866.
0.866 is **the TA's model scored with the TA's test script**, the project baseline. Three points matter when comparing:

1. **Scoring.** `archive/original_code/2_cascade/test_polyp.py` computes **soft Dice** (min-max normalised sigmoid, no
   threshold, GT binarised at 0.5), i.e. the `legacy_soft` protocol of this repository. The unified protocol (threshold
   0.5) is about 0.002 higher for such models, so 0.866 compares with fb88's legacy score **0.875** (unified 0.876).
2. **Variation of the baseline.** Three re-trainings of the linear head with the same kind of script score 0.8625,
   0.8707 and 0.8734 (legacy protocol, epoch selected on the test sets); 0.866 lies inside this range.
3. **Loss.** The TA's script uses the structure loss without edge weighting (§3.2); the `linear_legacy_s*` runs of
   §5.4 reproduce it exactly.

### 3.4 Other findings

- **GT truncation.** The trainer passes `y.squeeze(1).long()` to the non-learnable heads; `.long()` truncates, so only
  pixels at exactly 1.0 count as foreground. After bilinear resizing 95.6 % of the foreground survives; 182 images lose
  10–50 % (mostly small polyps). Only the Sinkhorn labels of V0 / V3 / pseudo-label are affected.
- **DINOv3 version.** `torch.hub.load('facebookresearch/dinov3', ...)` takes the `main` branch, whose `hubconf.py` also
  needs torchmetrics, ftfy, omegaconf, regex, submitit and termcolor. The ViT-S+ weights still load strictly and the
  scores match; pinning a commit is advisable.
- **fb88 re-run.** `baseline_prototype_fb_88_v2` has no training log, so its settings cannot be checked.
- **Single-scale training** of the non-learnable prototypes (#13): their scripts have no `size_rates` loop
  (`multiscale: [1]` in the configs).

## 4. Checks of the conclusions

### 4.1 RQ1: are prototype heads better than the linear head?

The original 70 models were selected on the test sets; the best and the last epoch differ by 0–0.03, the same order as
the differences between methods. From the original logs (legacy protocol):

| Group | n | Best epoch (test-selected) mean ± std | Last epoch mean ± std |
|---|---|---|---|
| Linear head (`train_polyp.py`) | 3 | 0.8689 ± 0.0057 | 0.8588 ± 0.0076 |
| Learnable prototypes fbXY (10 runs, 9 counts; fb11 twice) | 10 | 0.8669 ± 0.0037 | 0.8583 ± 0.0058 |

The difference is 0.002 (best) and 0.0005 (last): on par, not better. Caveats: one linear run uses an earlier decoder,
and the two groups weight the BCE differently (§3.2); §5.4 removes both.

**fb88's out-of-domain advantage is a single run.** Among the 10 learnable-prototype models (unified protocol), fb88's
out-of-domain 0.841 is an outlier: the next is 0.830, the fb88 re-run 0.826, and the mean 0.827 is below the two linear
heads' 0.833. Over three seeds the advantage does not hold (§5.4).

### 4.2 RQ2: does long-tail usage mean useful specialisation?

fb88's usage numbers match the checkpoint. An alternative explanation: on hard images all foreground prototypes have low,
similar similarities, so the argmax spreads out anyway. A flatter usage on hard images is therefore no proof that the
rarely used prototypes learned the hard cases.

### 4.3 RQ3: are the sub-classes a geometric partition?

**Measure.** For every test image (88×88), each pixel inside the ground-truth foreground or background gets the
sub-class of its most similar prototype. η² (correlation ratio; 0 = unrelated, 1 = fully determined by the sub-class) is
computed for the row, the column, the distance to the ground-truth boundary and the CIELab colour. References: colour
k-means inside each class region (pure appearance) and splits into M equal bands of row or boundary distance (pure
geometry). η² grows with the number of groups, so references use the same M. Images: the first 60 of Kvasir, ClinicDB
and ColonDB each.

| Model / reference | FG row | col | boundary dist. | colour | BG row | col | boundary dist. | colour | FG usage | BG usage |
|---|---|---|---|---|---|---|---|---|---|---|
| Reference: rows in thirds | **0.86** | 0.18 | 0.12 | 0.24 | **0.89** | 0.01 | 0.25 | 0.14 | equal | equal |
| Reference: boundary distance in thirds | 0.02 | 0.01 | **0.84** | 0.18 | 0.16 | 0.30 | **0.85** | 0.21 | equal | equal |
| Reference: colour k-means, M = 3 | 0.30 | 0.25 | 0.28 | **0.61** | 0.17 | 0.11 | 0.27 | **0.81** | .49/.33/.18 | .49/.31/.20 |
| Reference: colour k-means, M = 8 | 0.45 | 0.40 | 0.42 | 0.85 | 0.25 | 0.21 | 0.38 | 0.93 | – | – |
| Learnable fb88 | 0.14 | 0.21 | 0.25 | 0.14 | 0.08 | 0.07 | 0.24 | 0.09 | 2 ≈ 93 % | 2 ≈ 87 % |
| Learnable fb88 (re-run) | 0.12 | 0.11 | 0.09 | 0.11 | 0.08 | 0.08 | 0.34 | 0.60 | 1 = 89 % | 2 = 91 % |
| Learnable + KL fb33 | 0.21 | 0.35 | 0.14 | 0.15 | 0.08 | 0.10 | 0.30 | 0.21 | balanced | balanced |
| Specialise fhb524 | 0.18 | 0.26 | 0.22 | 0.16 | 0.04 | 0.06 | 0.10 | 0.04 | 3 | 2 |
| Specialise hybrid fhb424 | 0.06 | 0.07 | 0.06 | 0.05 | 0.03 | 0.07 | 0.08 | 0.09 | 1 = 89 % | 3 |
| DINOv3 fb44 | 0.05 | 0.06 | 0.13 | 0.07 | 0.04 | 0.04 | 0.25 | 0.42 | 1 = 87 % | 2 = 97 % |
| DINOv3 specialise fhb424 | 0.06 | 0.06 | 0.30 | 0.14 | 0.12 | 0.10 | 0.27 | 0.66 | 2 | 4 |
| V3 (pretrained init) | 0.02 | 0.01 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 1 = 99 % | 1 = 100 % |
| V3 (ImageNet init) | 0.17 | 0.34 | 0.11 | 0.13 | 0.06 | 0.05 | 0.07 | 0.05 | 2 | 3 |
| V0 fb33 | 0.08 | 0.05 | **0.42** | 0.17 | 0.11 | 0.12 | **0.47** | 0.64 | .10/.55/.35 | balanced |
| Pseudo-label, per pixel (student) | 0.05 | 0.02 | 0.14 | 0.06 | 0.02 | 0.01 | 0.02 | 0.04 | balanced | balanced |
| Pseudo-label + superpixel (original, student) | 0.14 | 0.03 | 0.01 | 0.04 | **0.87** | 0.01 | 0.22 | 0.13 | 1 = 90 % | balanced |

(The pseudo-label teacher gives almost the same numbers as the student.)

**The background "colour" split is the dark region.** Near-black pixels (L\* ≤ 15: the endoscope's black frame and the
dark lumen) are 33 % of the background; the fb88 re-run, V0 and DINOv3 specialise put 81 %, 94 % and 85 % of them into
one sub-class. Without the dark pixels, background colour η² drops to 0.07, 0.23 and 0.27.

**Revised RQ3 answer.**

1. **Collapse is the most common outcome**, not a geometric partition: in V3 (pretrained), hybrid, DINOv3 fb44 and most
   learnable heads one or two prototypes take the foreground.
2. **Foreground sub-classes never follow colour** (foreground colour η² ≤ 0.17 vs. 0.61 for colour k-means). Without
   collapse, they follow position: V0's rings are supported (boundary-distance η² 0.42), the learnable "body vs. rim" only
   weakly (0.25, like colour k-means' 0.28). V0 stays geometric with the corrected PPD (§5.3).
3. **Background sub-classes often follow appearance, but only "dark region vs. tissue".**
4. **The horizontal bands are the bug of §3.1**: only the superpixel version shows them (background η²(row) 0.87, almost
   the 0.89 of a pure row split); the per-pixel pseudo-label has none (0.02).
5. **The per-pixel pseudo-label** uses its sub-classes evenly, but neither position nor colour explains them (η² ≤ 0.14):
   a salt-and-pepper pattern.

The overall claim — with binary labels only, prototypes do not find meaningful intra-class sub-classes — stands; its
evidence is collapse, boundary-distance rings and the trivial dark-region split, not "every mechanism splits by position".

## 5. Follow-up experiments

Two rounds, all with fixed seeds and the epoch selected on a fixed 10 % validation split (145 images) of the training
set; the test sets are only used for reporting. **Round 1** ran on the lab server in Sep 2026 (V0 PPD, superpixels at
50 / 800 px, linear and fb88 with three seeds, test sets scored every epoch); at that time all models used the structure
loss without edge weighting and superpixels were still grouped across images. Its logs are in
[`results/verification/followup_logs/server/`](results/verification/followup_logs/server/) and summarised in
[`results/followup.md`](results/followup.md). **Round 2** ran on the second machine in Nov 2026
([`scripts/run_followup.sh`](../scripts/run_followup.sh); logs in
[`results/verification/followup_logs/local/`](results/verification/followup_logs/local/), summary in
[`results/verification/followup_runs.md`](results/verification/followup_runs.md)).

Three-scale training needs about 14 GiB at the 1.25 scale (448 px, batch 16). The round-2 runs therefore use activation
checkpointing (`model.encoder.grad_checkpoint=true`; outputs identical, gradients within 1e-6; peak 6.7 GiB, ~30 %
slower), a per-process memory cap (`PROTOSEG_GPU_MEM_FRACTION`), and resumable checkpoints (`state.pth` each epoch; a
resumed run ends with bit-identical weights in the unit test).

| Setting | 256 px | 352 px | 448 px |
|---|---|---|---|
| `pvt_linear` | 5.0 GiB | 9.8 GiB | over the 12.7 GiB cap |
| `pvt_linear` + activation checkpointing | 2.4 GiB | 3.8 GiB | 5.9 GiB |
| `pvt_proto_fb88` + activation checkpointing | 2.3 GiB | 4.2 GiB | 6.7 GiB |
| `pseudo_fb33` (single scale) | – | 9.6 GiB | – |

### 5.1 Per-pixel pseudo-label control (`pseudo_px30`)

- Validation-selected (epoch 30): test mDice **0.8335**. The run scored the test sets every epoch, so the optimism of
  test-set selection can be measured inside one run: the best test epoch (27) gives **0.8439, +0.010**, the same order as
  the differences between methods.
- Sub-classes (teacher): no bands at any epoch (background η²(row) ≤ 0.08); by epoch 30 all η² ≈ 0 with balanced usage,
  i.e. salt-and-pepper, as in the original `pseudo_fb33`.

| Epoch | BG η²(row) | BG η²(boundary) | BG η²(colour) | FG η²(boundary) | BG usage | FG usage |
|---|---|---|---|---|---|---|
| 1 | 0.05 | 0.12 | 0.07 | 0.12 | .52/.24/.24 | .76/.23/.01 |
| 3 | 0.08 | 0.04 | 0.10 | 0.21 | .33/.40/.27 | .71/.20/.09 |
| 5 | 0.07 | 0.09 | 0.28 | 0.20 | .34/.36/.31 | .67/.19/.14 |
| 10 | 0.00 | 0.00 | 0.01 | 0.11 | .24/.42/.35 | .24/.56/.20 |
| 30 | 0.00 | 0.00 | 0.00 | 0.02 | .28/.38/.34 | .39/.41/.19 |

### 5.2 Causal test of the superpixel grouping (50 px)

Four runs that differ only in the unit of the Sinkhorn assignment (same seed and split, 30 epochs):

| Run | Test mDice (val-selected, epoch) | BG η²(row): epoch 3 / 10 / 30 / selected | BG η²(col), selected | FG usage, selected |
|---|---|---|---|---|
| Per-pixel control `pseudo_px30` | 0.8335 (30) | 0.08 / 0.00 / 0.00 / **0.00** | 0.00 | .39/.41/.19 |
| Original grouping `pseudo_sp50_legacy` | 0.8364 (21) | 0.26 / 0.32 / 0.88 / **0.86** | 0.01 | .07/.05/**.88** (collapsed) |
| Fixed `pseudo_sp50_fixed` | 0.8323 (19) | 0.17 / 0.17 / 0.22 / **0.04** | 0.10 | .50/.30/.20 |
| Fixed, intended granularity `pseudo_sp800_fixed` (≈ 52 d1 px per superpixel) | 0.8304 (20) | 0.29 / 0.05 / 0.05 / **0.06** | 0.04 | .12/.64/.24 |

- **Reproduced:** with the original grouping the background turns into horizontal bands again (η²(row) 0.86–0.88,
  η²(col) ≈ 0) and the foreground collapses, as in the original checkpoint.
- **Causal:** the per-image id offset alone drops the background η²(row) from 0.86 to 0.04 and the foreground no longer
  collapses.
- **Segmentation unaffected:** the four test mDice values are within 0.006; the bug only distorted the sub-class analysis.
- **Intended granularity (800 px):** no bands either. From epoch 5 the background colour η² rises to 0.40–0.57, but
  without the near-black pixels it is 0.04 (85 % of them in one sub-class): dark region vs. tissue again. The foreground
  follows neither position nor colour (η² ≤ 0.09).

![superpixel grouping](figures/verification_superpixel_grouping.jpg)
*The same four test images (not cherry-picked) for the selected models of three runs (blue: background sub-classes,
red: foreground). Original grouping: the same three horizontal bands in every image. Fixed: the bands disappear.
Per-pixel control: salt-and-pepper.*

### 5.3 V0 with the original vs. corrected PPD

Same seed, 100 epochs; the runs differ only in whether PPD acts on the temperature-scaled logits
(`loss.ppd.legacy_scaled`).

| Run | Test mDice (val-selected, epoch) | FG η²: boundary / row / colour | BG η²: boundary / row / colour | FG usage |
|---|---|---|---|---|
| Original checkpoint `nonlearnable_v0_fb33` (test-selected) | 0.8445 | 0.42 / 0.08 / 0.17 | 0.47 / 0.11 / 0.64 | .10/.55/.35 |
| Round 2, original PPD | 0.8342 (66) | **0.46** / 0.13 / 0.18 | 0.19 / 0.15 / 0.61 | .51/.08/.41 |
| Round 2, corrected PPD | 0.8387 (53) | **0.32 / 0.44** / 0.18 | 0.34 / 0.21 / 0.49 | .43/.16/.42 |
| Round 1, original PPD | 0.8443 (70) | 0.05 / **0.48** / 0.18 | 0.39 / 0.26 / 0.11 | .22/.41/.37 |
| Round 1, corrected PPD | 0.8512 (70) | **0.40** / 0.14 / 0.21 | 0.61 / 0.17 / 0.35 | .42/.40/.19 |
| Reference: colour k-means, M = 3 | – | 0.28 / 0.30 / 0.61 | 0.27 / 0.17 / 0.81 | – |

- **The shape changes between runs:** with the original PPD the foreground forms rings in one run (boundary η² 0.46) and
  sectors in the other (row 0.48, column 0.38); with the corrected PPD a top cap in one (row 0.44) and rings in the other
  (boundary 0.40). The layout shape is run-to-run variation, not an effect of the PPD fix.
- **The conclusion does not depend on PPD:** in all four runs the foreground follows position, not colour (colour η²
  0.18–0.21 vs. 0.61 for colour k-means).

![V0 re-runs](figures/verification_v0_ppd.jpg)
*The same four test images for the original V0 checkpoint and the four re-runs (re-run 1: round 2, re-run 2: round 1).*

### 5.4 Seeds

**Round 1.** Linear and fb88, seeds 0–2, both with the structure loss without edge weighting (so this fb88 differs from
the original one). Recomputed from the logs with `seed_statistics.py`:

| Head | Seed 0 | Seed 1 | Seed 2 | Mean ± std | Out-of-domain | Optimism of test-set selection |
|---|---|---|---|---|---|---|
| Linear | 0.8649 | 0.8574 | 0.8633 | 0.8619 ± 0.0039 | 0.8195 ± 0.0043 | +0.0045, +0.0067, +0.0098 |
| fb88 | 0.8609 | 0.8712 | 0.8582 | 0.8634 ± 0.0069 | 0.8237 ± 0.0092 | +0.0056, +0.0016, +0.0061 |

fb88 − linear: +0.0015 (per seed −0.0040, +0.0137, −0.0051; Welch p = 0.76); out-of-domain p = 0.53. Selecting the epoch
on the test sets inflates mDice by 0.0057 on average (0.0016–0.0098).

**Round 2.** Both heads with the edge-weighted loss of the original fb88 runs, plus the round-1 linear setting as a
same-seed control:

| Head | Seed 0 | Seed 1 | Seed 2 | Mean ± std | In-domain | Out-of-domain |
|---|---|---|---|---|---|---|
| `linear` (edge-weighted) | 0.8520 | 0.8568 | 0.8563 | 0.8550 ± 0.0026 | 0.9206 ± 0.0038 | 0.8114 ± 0.0069 |
| `proto_fb88` (edge-weighted) | 0.8581 | 0.8587 | 0.8652 | 0.8607 ± 0.0039 | 0.9205 ± 0.0024 | 0.8208 ± 0.0058 |
| `linear_legacy` (no edge weighting) | 0.8669 | 0.8647 | 0.8526 | 0.8614 ± 0.0077 | 0.9209 ± 0.0030 | 0.8217 ± 0.0116 |

| Difference (same seed) | Per seed | Mean | Out-of-domain mean | Welch p | Paired p |
|---|---|---|---|---|---|
| fb88 − linear (both edge-weighted) | +0.0061, +0.0019, +0.0089 | +0.0056 | +0.0094 | 0.12 | 0.11 |
| Linear: with − without edge weighting | −0.0149, −0.0078, +0.0036 | −0.0064 | −0.0104 | 0.29 | 0.36 |
| fb88 (edge-weighted) − linear (without) | −0.0088, −0.0059, +0.0126 | −0.0007 | −0.0009 | 0.90 | 0.93 |

- With the edge-weighted loss fb88 is ahead in every seed, not significantly, and only out of domain.
- The gap is about the cost of edge weighting to the linear head; fb88 with it and the linear head without it — the
  original combination — are level once selected on validation over three seeds.
- The sub-classes of the three fb88 seeds collapse onto one or two prototypes (top usage 0.93, 0.75 + 0.21, 0.92) and do
  not follow colour (foreground colour η² 0.06–0.14), as in the original fb88.

**Same settings on both machines.** Three settings ran identically in both rounds (V0 original PPD, V0 corrected PPD,
superpixel original grouping); round 2 scored 0.010–0.013 lower, mostly out of domain, with no consistent difference
in-domain or on the validation set. The three linear seeds repeated with identical settings
(`linear_legacy_s*` vs. round-1 `linear_s*`) show no consistent gap: +0.0019, +0.0072, −0.0106 (mean −0.0005;
0.8614 vs. 0.8619). Over all six pairs the mean is −0.0058 (p = 0.15): no evidence of a systematic difference between
the machines; still, only runs from the same machine are compared. Code and configs were the same on both machines;
evaluation differs by ≤ 1.8×10⁻⁵ per checkpoint; training is not bit-deterministic (`deterministic: false`).

## 6. How to reproduce

Every number above can be regenerated. Prerequisites: `data/polyp` (PraNet split), `checkpoints/*.pth` (the 15 kept
models, distributed separately), `weights/*.pth` (PVTv2-b2, DINOv3 ViT-S+) and the superpixel cache of
`tools/precompute_superpixels.py`. One command regenerates the results (GPU steps wait for `runs/.gpu.lock`):

```bash
PY=python bash tools/verification/run_all.sh     # results go to docs/results/verification/
```

| Finding | Script | Output (`docs/results/verification/`) |
|---|---|---|
| 15 checkpoints reproduce (§2) | `reevaluate_local.py` → `export_tables.py` | `reevaluation_local.csv` |
| Third-party code replacement (§2; needs the original decoder, not in this repository) | `decoder_equivalence.py` | `decoder_equivalence.txt` |
| SLIC ids ordered by row (§3.1) | `superpixel_id_order.py` | `superpixel_id_order.txt` |
| GT truncation 4.4 % (§3.4) | `gt_truncation.py` | `gt_truncation.txt` |
| Prototype cosines (#8, #11) | `prototype_cosines.py`, `v3_similarity_figure.py` | `prototype_cosines.txt` |
| RQ1 statistics, test-selection optimism (§4.1, §5.1) | `log_statistics.py` | `log_statistics.txt` |
| η² and references (§4.3) | `subclass_geometry.py` | `subclass_geometry.csv` |
| Dark-region split (§4.3) | `background_dark_split.py` | `background_dark_split.txt` |
| Follow-up scores (§5) | `scripts/run_followup.sh` → `tools/summarize_runs.py` | `followup_runs.md`, `followup_logs/` |
| Follow-up η² per epoch (§5.1–5.3) | `followup_geometry.py` | `followup_geometry.csv` |
| Seed statistics (§5.4) | `seed_statistics.py` | `seed_statistics_server.txt`, `seed_statistics_local.txt` |
| Same settings on both machines (§5.4) | `cross_machine.py` | `cross_machine.txt` |
| GPU memory of three-scale training (§5) | `gpu_memory_probe.py` | `gpu_memory_probe.txt` |
| Sub-class figures (§5.2, §5.3) | `subclass_maps_figure.py` | `docs/figures/verification_*.jpg` |

The check of `experiments_raw.csv` against the original training logs (§2) needs those logs, which are not published;
`run_all.sh` skips it when `archive/train_logs/` is absent.
