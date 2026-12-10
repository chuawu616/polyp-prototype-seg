"""Same settings on two machines: the lab server's Sep 2026 follow-up runs vs. the local re-runs of Nov 2026
(verification 5.4). Reads train.log files only (no model, no GPU).

The two machines ran the same code (the lean repository of Sep 2026 vs. this one: same data pipeline, model and
training loop; the flags added since reproduce the old behaviour, and activation checkpointing gives the same
gradients) and the same validation split (np.random.RandomState(0) over the sorted file names, 145 images). A pair
therefore differs only in hardware, library versions and run-to-run nondeterminism (deterministic: false - a seed
does not reproduce a run even on one machine), so the two runs of a pair are two independent draws.

Per pair: the test mDice at the validation-selected epoch (first maximum, as the trainer selects it) with its
in-domain (CVC-ClinicDB, Kvasir) and out-of-domain (CVC-300, CVC-ColonDB, ETIS) means; the validation Dice (maximum
and mean of the last 10 epochs); and, when both runs scored the test sets every epoch, the mean test mDice and the
out-of-domain mean of the last 10 epochs.

  python tools/verification/cross_machine.py [docs/results/verification/followup_logs]
"""
import os
import re
import sys

import numpy as np
from scipy import stats

DS = ['CVC-ClinicDB', 'Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
# (server run, local run): identical settings
PAIRS = [('v0_ppd_original', 'v0_ppd_original'), ('v0_ppd_corrected', 'v0_ppd_corrected'),
         ('pseudo_sp50', 'pseudo_sp50_legacy'),
         ('linear_s0', 'linear_legacy_s0'), ('linear_s1', 'linear_legacy_s1'), ('linear_s2', 'linear_legacy_s2')]
LAST = 10


def read(path):
    text = open(path, errors='ignore').read()
    test = {}
    for e, ds, v in re.findall(r'epoch: (\d+), dataset: ([\w-]+), dice: ([\d.eE-]+)', text):
        test.setdefault(int(e), {})[ds] = float(v)
    test = {e: d for e, d in test.items() if all(k in d for k in DS)}
    val = {int(e): float(v) for e, v in re.findall(r'epoch: (\d+), val dice: ([\d.eE-]+)', text)}
    sel = max(val, key=lambda e: (val[e], -e))
    t = test[sel]
    n = max(val)
    r = dict(epoch=sel, epochs=n, mdice=np.mean([t[k] for k in DS]), ind=np.mean([t[k] for k in DS[:2]]),
             ood=np.mean([t[k] for k in DS[2:]]), val_max=val[sel], val_last=np.mean([val[e] for e in range(n - LAST + 1, n + 1)]))
    if all(e in test for e in range(n - LAST + 1, n + 1)):
        r['test_last'] = np.mean([np.mean([test[e][k] for k in DS]) for e in range(n - LAST + 1, n + 1)])
        r['ood_last'] = np.mean([np.mean([test[e][k] for k in DS[2:]]) for e in range(n - LAST + 1, n + 1)])
    return r


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else 'docs/results/verification/followup_logs'
    print('local - server, same settings (validation-selected epoch; validation Dice on the same 145 images)\n')
    print('| server run | local run | epoch (server / local) | test mDice | in-domain | out-of-domain | val Dice max '
          f'| val Dice last {LAST} | test mDice last {LAST} | out-of-domain last {LAST} |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    keys = ['mdice', 'ind', 'ood', 'val_max', 'val_last', 'test_last', 'ood_last']
    diffs = {k: [] for k in keys}
    for s_name, l_name in PAIRS:
        s_dir, l_dir = f'{root}/server/{s_name}', f'{root}/local/{l_name}'
        if not os.path.exists(f'{l_dir}/DONE'):
            print(f'| {s_name} | {l_name} | pending | | | | | | | |')
            continue
        s, l = read(f'{s_dir}/train.log'), read(f'{l_dir}/train.log')
        cells = []
        for k in keys:
            if k in s and k in l:
                diffs[k].append(l[k] - s[k])
                cells.append(f'{s[k]:.4f} / {l[k]:.4f} ({l[k] - s[k]:+.4f})')
            else:
                cells.append('-')
        print(f"| {s_name} | {l_name} | {s['epoch']} / {l['epoch']} | " + ' | '.join(cells) + ' |')
    print('\nmean difference local - server over the finished pairs (one-sample t-test against 0):')
    names = dict(mdice='test mDice (val-selected)', ind='in-domain', ood='out-of-domain', val_max='val Dice max',
                 val_last=f'val Dice last {LAST}', test_last=f'test mDice last {LAST}',
                 ood_last=f'out-of-domain last {LAST}')
    for k in keys:
        d = diffs[k]
        if not d:
            continue
        line = f'  {names[k]:26s} n={len(d)}  mean {np.mean(d):+.4f}  per pair ' + ', '.join(f'{x:+.4f}' for x in d)
        if len(d) >= 2:
            line += f'  | sd {np.std(d, ddof=1):.4f}, p = {stats.ttest_1samp(d, 0).pvalue:.3f}'
        print(line)


if __name__ == '__main__':
    main()
