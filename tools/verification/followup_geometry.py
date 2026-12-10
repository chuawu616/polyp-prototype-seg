"""Sub-class geometry of the follow-up runs with prototypes (pseudo-label control / superpixel grouping, V0 PPD).

For every finished run directory runs/followup/<pattern> and every saved checkpoint (epoch_N.pth, best.pth), the eta^2 of
row / column / boundary distance / colour given the sub-class is computed as in subclass_geometry.py, for the
prototype teacher ('sim') - the map shown in the original evolution figures.

  python tools/verification/followup_geometry.py [--pattern 'pseudo_*'] [--runs runs/followup] [--out runs/followup/geometry.json]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from subclass_geometry import run_model  # noqa: E402  (sets the repository root as cwd)

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402


CONFIGS = {  # follow-up run name (without _s<seed>) -> config; runs without prototypes are skipped
    'pseudo_px30': 'configs/pseudo_fb33.yaml', 'pseudo_sp50_legacy': 'configs/pseudo_fb33_superpixel.yaml',
    'pseudo_sp50_fixed': 'configs/pseudo_fb33_superpixel.yaml', 'pseudo_sp800_fixed': 'configs/pseudo_fb33_superpixel.yaml',
    'v0_ppd_original': 'configs/nonlearnable_v0_fb33.yaml', 'v0_ppd_corrected': 'configs/nonlearnable_v0_fb33.yaml',
    'proto_fb88': 'configs/pvt_proto_fb88.yaml'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs/followup')
    ap.add_argument('--out', default='runs/followup/geometry.json')
    ap.add_argument('--pattern', default='*')
    ap.add_argument('--source', default='sim', choices=['sim', 'multiclass'])
    args = ap.parse_args()
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for run in sorted(glob.glob(os.path.join(args.runs, args.pattern))):
        name = os.path.basename(run)
        cfg = CONFIGS.get(re.sub(r'_s\d+$', '', name))
        if cfg is None or not os.path.exists(os.path.join(run, 'DONE')):
            continue
        ckpts = sorted(glob.glob(os.path.join(run, 'epoch_*.pth')), key=lambda p: int(re.findall(r'\d+', p)[-1]))
        for ck in ckpts + [os.path.join(run, 'best.pth')]:
            key = f"{name}/{os.path.basename(ck)[:-4]}/{args.source}"
            if key not in results:
                results[key] = run_model(cfg, ck, args.source)
                json.dump(results, open(args.out, 'w'), indent=1)
            r = results[key]
            print(f"{key:44s} BG row {r['BG']['row']:.2f} col {r['BG']['col']:.2f} dist {r['BG']['dist']:.2f} "
                  f"colour {r['BG']['colour']:.2f} | FG row {r['FG']['row']:.2f} dist {r['FG']['dist']:.2f} "
                  f"colour {r['FG']['colour']:.2f} | use BG {r['BG']['share']} FG {r['FG']['share']}", flush=True)


if __name__ == '__main__':
    main()
