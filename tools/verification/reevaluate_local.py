"""Re-evaluate the 15 local checkpoints (unified + their legacy protocol) and compare with docs/results/reevaluation.csv."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import csv, json, os, sys, time
from protoseg_polyp.config import load_config
from protoseg_polyp.engine.evaluate import DATASETS, evaluate
from protoseg_polyp.models import build_model, load_checkpoint
from protoseg_polyp import DEVICE
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
ROWS = [  # name, config, original run
 ('pvt_linear', 'pvt_linear', 'non_learnable/models/polyp/baseline_100epoch'),
 ('pvt_proto_fb88', 'pvt_proto_fb88', 'cascade/models/prototype_cascade/baseline_prototype_fb_88'),
 ('pvt_proto_fb88_rerun', 'pvt_proto_fb88', 'cascade/models/prototype_cascade/baseline_prototype_fb_88_v2'),
 ('pvt_proto_kl_fb33', 'pvt_proto_kl_fb33', 'cascade/models/prototype_cascade/prototype_kl_loss_0.1_fb_33'),
 ('pvt_specialize_fhb524_warm10', 'pvt_specialize_fhb524_warm10', 'cascade/models/prototype_cascade/baseline_prototype_fhb_524_warm_10'),
 ('pvt_specialize_hybrid_fhb424_warm10', 'pvt_specialize_hybrid_fhb424_warm10', 'cascade/models/prototype_cascade/baseline_prototype_hybrid_fhb_424_extract_warm'),
 ('nonlearnable_v3_dd4', 'nonlearnable_v3_dd4', 'non_learnable/models/prototype_cascade/prototypev3_fb55_dd4_ppc_1'),
 ('nonlearnable_v3_dd4_imagenet_init', 'nonlearnable_v3_dd4', 'non_learnable/models/prototype_cascade/prototypev3_fb55_dd4_ppc_1_wo_pretrained'),
 ('nonlearnable_v0_fb33', 'nonlearnable_v0_fb33', 'non_learnable/models/prototype_cascade/prototype_v0_fb33'),
 ('pseudo_fb33', 'pseudo_fb33', 'non_learnable/models/prototype_pseudo/prototype_pseudo_fb33'),
 ('pseudo_fb33_superpixel', 'pseudo_fb33_superpixel', 'non_learnable/models/prototype_pseudo/prototype_pseudo_fb33_sp'),
 ('dinov3_frozen_mlp', 'dinov3_frozen_mlp', 'dino_v3/models/polyp/vits16plus/baseline'),
 ('dinov3_concat_ft_mlp', 'dinov3_concat_ft_mlp', 'dino_v3/models/polyp/vits16plus/concat_24681012_fine'),
 ('dinov3_concat_ft_proto_fb44', 'dinov3_concat_ft_proto_fb44', 'dino_v3/models/prototype_cascade/vits16plus/baseline_prototype_fb_44_concat_fine'),
 ('dinov3_specialize_fhb424_warm10', 'dinov3_specialize_fhb424_warm10', 'dino_v3/models/prototype_cascade/vits16plus/baseline_prototype_fhb_424_specialize_warm_10'),
]
ref = {r['checkpoint']: r for r in csv.DictReader(open('docs/results/reevaluation.csv'))}
only = sys.argv[2:]
for name, cfg_name, run in ROWS:
    if only and name not in only: continue
    path = f'{OUT}/{name}.json'
    if os.path.exists(path): continue
    r = ref[run]; legacy = r['legacy_protocol']
    t0 = time.time()
    cfg = load_config(f'configs/{cfg_name}.yaml', [])
    model = build_model(cfg['model']).to(DEVICE)
    msg = str(load_checkpoint(model, f'checkpoints/{name}.pth'))
    res = evaluate(model, cfg['data']['test_root'], protocol=['unified', legacy], img_size=cfg['train']['img_size'])
    u, l = res['unified'], res[legacy]
    cmp = dict(name=name, run=run, load=msg, legacy_protocol=legacy, secs=round(time.time() - t0),
               unified_mDice=u['mDice'], ref_unified_mDice=float(r['mDice']),
               legacy_mDice=l['mDice'], ref_legacy_mDice=float(r['legacy_mDice']) if r['legacy_mDice'] else None,
               per_ds={ds: (u[ds]['dice'], float(r[ds])) for ds in DATASETS},
               max_abs_diff_unified=max(abs(u[ds]['dice'] - float(r[ds])) for ds in DATASETS),
               unified=u, legacy=l)
    json.dump(cmp, open(path, 'w'), indent=1)
    print(f"{name:38s} unified {u['mDice']:.4f} (ref {float(r['mDice']):.4f}, max|Δds| {cmp['max_abs_diff_unified']:.1e}) "
          f"| {legacy} {l['mDice']:.4f} (ref {r['legacy_mDice']}) | {cmp['secs']}s | {msg}", flush=True)
    del model; import torch; torch.cuda.empty_cache()
