"""Multi-seed statistics (docs/verification.md §5.4) from the train.log files of tools/train.py (no model, no GPU).

For every arm (run directories <runs>/<arm>_s0, _s1, _s2): the epoch with the best validation Dice (first one on
ties, as the trainer selects it), its test mDice and in-domain / out-of-domain means, and - when the test sets were
scored every epoch - the best test epoch, i.e. the optimism of selecting on the test sets. For every pair of arms:
the per-seed differences (same seed and validation split in both arms), a Welch t-test and a paired
t-test over the seeds.

  python tools/verification/seed_statistics.py docs/results/verification/followup_logs/server linear proto_fb88
  python tools/verification/seed_statistics.py docs/results/verification/followup_logs/local linear proto_fb88 linear_legacy
"""
import itertools
import re
import sys

import numpy as np
from scipy import stats

DS = ['CVC-ClinicDB', 'Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def summary(path):
    text = open(path, errors='ignore').read()
    test = {}
    for e, ds, v in re.findall(r'epoch: (\d+), dataset: ([\w-]+), dice: ([\d.eE-]+)', text):
        test.setdefault(int(e), {})[ds] = float(v)
    val = {int(e): float(v) for e, v in re.findall(r'epoch: (\d+), val dice: ([\d.eE-]+)', text)}
    full = {e: d for e, d in test.items() if all(k in d for k in DS)}
    bv = max(val, key=lambda e: (val[e], -e))
    mdice = lambda e: float(np.mean([full[e][k] for k in DS]))
    out = dict(val_epoch=bv, epochs=len(val), mdice=mdice(bv), ind=float(np.mean([full[bv][k] for k in DS[:2]])),
               ood=float(np.mean([full[bv][k] for k in DS[2:]])))
    if len(full) == len(val):                    # test sets scored every epoch
        bt = max(full, key=mdice)
        out.update(test_epoch=bt, test_best=mdice(bt))
    return out


def main():
    runs, arms = sys.argv[1], sys.argv[2:]
    res = {a: [summary(f'{runs}/{a}_s{s}/train.log') for s in range(3)] for a in arms}
    for a, r in res.items():
        m, i, o = [x['mdice'] for x in r], [x['ind'] for x in r], [x['ood'] for x in r]
        line = (f'{a:14s} val-selected mDice ' + ' '.join(f"{x['mdice']:.4f} (ep {x['val_epoch']}/{x['epochs']})" for x in r)
                + f' | mean {np.mean(m):.4f} ± {np.std(m, ddof=1):.4f} | in-domain {np.mean(i):.4f} ± {np.std(i, ddof=1):.4f}'
                + f' | out-of-domain {np.mean(o):.4f} ± {np.std(o, ddof=1):.4f}')
        if all('test_best' in x for x in r):
            line += (f" | test-selected mean {np.mean([x['test_best'] for x in r]):.4f}, optimism "
                     + ', '.join(f"{x['test_best'] - x['mdice']:+.4f}" for x in r))
        print(line)
    for a, b in itertools.combinations(arms, 2):
        A, B = res[a], res[b]
        p = stats.ttest_ind([x['mdice'] for x in B], [x['mdice'] for x in A], equal_var=False).pvalue
        po = stats.ttest_ind([x['ood'] for x in B], [x['ood'] for x in A], equal_var=False).pvalue
        d = [y['mdice'] - x['mdice'] for x, y in zip(A, B)]
        do = [y['ood'] - x['ood'] for x, y in zip(A, B)]
        pp = stats.ttest_rel([x['mdice'] for x in B], [x['mdice'] for x in A]).pvalue
        print(f'{b} - {a}: mean {np.mean(d):+.4f}, per seed ' + ', '.join(f'{v:+.4f}' for v in d)
              + f' | out-of-domain mean {np.mean(do):+.4f}, per seed ' + ', '.join(f'{v:+.4f}' for v in do)
              + f' | Welch p = {p:.2f} (mDice), {po:.2f} (out-of-domain) | paired p = {pp:.2f} (mDice)')
    both = [x for r in res.values() for x in r if 'test_best' in x]
    if both:
        g = [x['test_best'] - x['mdice'] for x in both]
        print(f'optimism of test-set selection over {len(g)} runs: mean {np.mean(g):+.4f} (range {min(g):+.4f} to {max(g):+.4f})')


if __name__ == '__main__':
    main()
