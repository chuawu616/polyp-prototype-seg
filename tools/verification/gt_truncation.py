"""How many GT-foreground pixels survive `gt.long()` after the training transform (as the trainer feeds the heads)?"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import sys, os, numpy as np, torch, torch.nn.functional as F
from protoseg_polyp.data import PolypDataset
ds = PolypDataset('data/polyp/TrainDataset', 352, augmentation=False)
rows = []
for i in range(len(ds)):
    _, gt, _ = ds[i]
    fg = gt > 0.5
    kept = (gt.long() == 1)
    d1 = F.interpolate(gt.long().unsqueeze(0).float(), size=(88, 88), mode='nearest')  # what the heads see
    d1_ref = F.interpolate((gt > 0.5).float().unsqueeze(0), size=(88, 88), mode='nearest')
    rows.append((os.path.basename(ds.images[i]), fg.sum().item(), kept.sum().item(), d1_ref.sum().item(), d1.sum().item()))
a = np.array([r[1:] for r in rows], float)
frac = np.where(a[:, 0] > 0, a[:, 1] / np.maximum(a[:, 0], 1), 1)
print(f'images: {len(rows)}; total FG px (>0.5): {a[:,0].sum():.0f}; kept by .long(): {a[:,1].sum():.0f} ({a[:,1].sum()/a[:,0].sum():.1%})')
print(f'd1 (88x88) FG: reference {a[:,2].sum():.0f}, after .long() {a[:,3].sum():.0f} ({a[:,3].sum()/a[:,2].sum():.1%})')
for lo, hi in [(0, .01), (.01, .5), (.5, .9), (.9, .99), (.99, 1.01)]:
    print(f'  images keeping {lo:.0%}-{min(hi,1):.0%} of FG: {((frac >= lo) & (frac < hi)).sum()}')
bad = [r for r, f in zip(rows, frac) if f < 0.5]
print('examples of images losing >50% FG:', [r[0] for r in bad[:8]])
