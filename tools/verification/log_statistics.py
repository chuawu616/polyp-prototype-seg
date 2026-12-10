"""Statistics behind the RQ1 discussion, computed from the files in docs/results (no model, no GPU).

  1. best (test-selected) vs. last epoch of every logged linear and learnable-prototype run   (experiments_raw.csv)
  2. out-of-domain Dice of the learnable-prototype checkpoints vs. the linear heads            (reevaluation.csv)
  3. re-scoring statistics: unified vs. original protocol                                     (reevaluation.csv)
  4. within one follow-up run that scored the test sets every epoch: test- vs. validation-selected epoch
     (a train.log of tools/train.py; default runs/followup/pseudo_px30/train.log or its copy in
     docs/results/verification/followup_logs/local)

  python tools/verification/log_statistics.py [train.log]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

DS = ['CVC-ClinicDB', 'Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def best_vs_last():
    rows = list(csv.DictReader(open('docs/results/experiments_raw.csv')))
    groups = {
        'linear head (train_polyp.py, >= 60 epochs)':
            [r for r in rows if r['script'] == 'train_polyp.py' and int(r['epochs_logged']) >= 60],
        'learnable prototypes fbXY (>= 60 epochs)':
            [r for r in rows if r['stage'] == 'cascade' and r['experiment'].startswith('baseline_prototype_fb_')
             and 'pretrain' not in r['experiment'] and int(r['epochs_logged']) >= 60],
    }
    print('1. best (test-selected) vs. last epoch, original soft-Dice protocol')
    for name, g in groups.items():
        b = np.array([float(r['best_mdice']) for r in g])
        l = np.array([float(r['last_mdice']) for r in g])
        print(f'   {name}: n={len(g)}  best {b.mean():.4f} ± {b.std(ddof=1):.4f}  last {l.mean():.4f} ± {l.std(ddof=1):.4f}'
              f'  best-last gap mean {np.mean(b - l):.4f} (range {np.min(b - l):.4f}–{np.max(b - l):.4f})')
        for r in g:
            print(f'      {r["stage"]:14s} {r["experiment"]:34s} best {float(r["best_mdice"]):.4f} (epoch {r["best_epoch"]})'
                  f'  last {float(r["last_mdice"]):.4f}')


def out_of_domain():
    rows = list(csv.DictReader(open('docs/results/reevaluation.csv')))
    proto = [r for r in rows if r['checkpoint'].startswith('cascade/models/prototype_cascade/baseline_prototype_fb_')
             and 'pretrain' not in r['checkpoint']]
    lin = [r for r in rows if r['checkpoint'] in ('cascade/models/polyp/baseline',
                                                  'non_learnable/models/polyp/baseline_100epoch')]
    print('\n2. out-of-domain Dice (unified protocol, test-selected checkpoints)')
    for name, g in (('learnable prototypes', proto), ('linear heads', lin)):
        o = np.array([float(r['out_domain']) for r in g])
        print(f'   {name}: n={len(g)}  mean {o.mean():.4f}  min {o.min():.4f}  max {o.max():.4f}')
    ranked = sorted(proto, key=lambda r: -float(r['out_domain']))
    print('   prototypes ranked:', ', '.join(f"{r['checkpoint'].split('/')[-1].replace('baseline_prototype_', '')} "
                                           f"{float(r['out_domain']):.3f}" for r in ranked))


def rescoring():
    rows = list(csv.DictReader(open('docs/results/reevaluation.csv')))
    d = np.array([float(r['mDice']) - float(r['legacy_mDice']) for r in rows])
    soft = np.array([float(r['mDice']) - float(r['legacy_mDice']) for r in rows if r['legacy_protocol'] == 'legacy_soft'])
    fg = np.array([float(r['mDice']) - float(r['legacy_mDice']) for r in rows if r['legacy_protocol'] == 'legacy_fg_only'])
    print('\n3. unified minus original protocol')
    print(f'   all {len(d)} checkpoints: |diff| < 0.003 for {int((abs(d) < 0.003).sum())}; min {d.min():+.4f}, max {d.max():+.4f}')
    print(f'   soft-Dice scripts (n={len(soft)}): all higher: {bool((soft > 0).all())}, median {np.median(soft):+.4f}, max {soft.max():+.4f}')
    print(f'   foreground-only V0/V3 scripts (n={len(fg)}): max {fg.max():+.4f}')


def within_run(log):
    print(f'\n4. test- vs. validation-selected epoch within one run ({log})')
    if not os.path.exists(log):
        print('   (log not found)')
        return
    text = open(log, errors='ignore').read()
    test = {}
    for e, ds, v in re.findall(r'epoch: (\d+), dataset: ([\w-]+), dice: ([\d.eE-]+)', text):
        test.setdefault(int(e), {})[ds] = float(v)
    val = {int(e): float(v) for e, v in re.findall(r'epoch: (\d+), val dice: ([\d.eE-]+)', text)}
    m = {e: np.mean([t[d] for d in DS]) for e, t in test.items() if all(d in t for d in DS)}
    if len(m) < len(val):
        print(f'   only {len(m)} of {len(val)} epochs have test scores; the comparison needs every epoch')
        return
    bt = max(m, key=m.get)
    bv = max(val, key=lambda e: (val[e], -e))
    print(f'   test-selected: epoch {bt}, test mDice {m[bt]:.4f} | validation-selected: epoch {bv}, test mDice {m[bv]:.4f}'
          f' | inflation {m[bt] - m[bv]:+.4f}')


def main():
    best_vs_last()
    out_of_domain()
    rescoring()
    log = sys.argv[1] if len(sys.argv) > 1 else next(
        (p for p in ('runs/followup/pseudo_px30/train.log', 'docs/results/verification/followup_logs/local/pseudo_px30/train.log')
         if os.path.exists(p)), 'runs/followup/pseudo_px30/train.log')
    within_run(log)


if __name__ == '__main__':
    main()
