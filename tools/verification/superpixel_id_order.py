"""Do GT-guided SLIC ids encode position? Correlate id with superpixel centroid row / column, per class."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import os, sys, glob, numpy as np
from scipy.stats import spearmanr
files = sorted(glob.glob(sys.argv[1] + '/*.npy'))[:int(sys.argv[2])]
from PIL import Image
rr, cc = np.mgrid[0:352, 0:352]
for f in files:
    seg = np.load(f)
    stem = os.path.basename(f)[:-4]
    gt = (np.array(Image.open(f'data/polyp/TrainDataset/masks/{stem}.png').convert('L').resize((352, 352), Image.NEAREST)) > 128)
    out = []
    for name, m in (('BG', ~gt), ('FG', gt)):
        ids = np.unique(seg[m])
        if len(ids) < 5: out.append(f'{name}: n={len(ids)}'); continue
        rows = np.array([rr[(seg == i) & m].mean() for i in ids]); cols = np.array([cc[(seg == i) & m].mean() for i in ids])
        out.append(f'{name}: n={len(ids):4d} rho(id,row)={spearmanr(ids, rows)[0]:+.3f} rho(id,col)={spearmanr(ids, cols)[0]:+.3f}')
    print(f'{stem:28s}', ' | '.join(out))
