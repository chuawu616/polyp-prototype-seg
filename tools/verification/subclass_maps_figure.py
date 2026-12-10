"""Side-by-side sub-class maps of several checkpoints on the same test images (arg-max over all prototypes, as in the
original evolution figures; background sub-classes in blues, foreground in reds).

  python tools/verification/subclass_maps_figure.py --out docs/figures/verification_superpixel_grouping.jpg \
      --model "pixel-level:configs/pseudo_fb33.yaml:runs/followup/pseudo_px30/best.pth" \
      --model "superpixel, original grouping:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp50_legacy/best.pth" \
      --model "superpixel, per-image grouping:configs/pseudo_fb33_superpixel.yaml:runs/followup/pseudo_sp50_fixed/best.pth"
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from protoseg_polyp import DEVICE  # noqa: E402
from protoseg_polyp.config import load_config  # noqa: E402
from protoseg_polyp.data import MEAN, STD, TestDataset  # noqa: E402
from protoseg_polyp.models import build_model, load_checkpoint  # noqa: E402

BG_COLOURS = ['#08306b', '#2171b5', '#6baed6', '#c6dbef', '#4292c6', '#084594', '#9ecae1', '#deebf7']
FG_COLOURS = ['#a50f15', '#ef3b2c', '#fc9272', '#fee0d2', '#cb181d', '#67000d', '#fb6a4a', '#fcbba1']


@torch.no_grad()
def subclass_map(model, image):
    head = model.head
    out = model(image.to(DEVICE))
    sim = out['sim'][0]
    order = list(head.bg_channels) + list(head.fg_channels)   # display: BG sub-classes first, then FG
    lab = sim[order].argmax(0).cpu().numpy()
    return lab, len(head.bg_channels), len(head.fg_channels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True, help='title:config:checkpoint')
    ap.add_argument('--images', nargs='*', default=['Kvasir:0', 'Kvasir:10', 'CVC-ClinicDB:5', 'CVC-ColonDB:40'])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    models = []
    for spec in args.model:
        title, cfg, ck = spec.split(':')
        m = build_model(load_config(cfg, [])['model']).to(DEVICE).eval()
        load_checkpoint(m, ck)
        models.append((title, m))
    rows = []
    for item in args.images:
        ds, idx = item.split(':')
        rows.append(TestDataset(f'data/polyp/TestDataset/{ds}', 352)[int(idx)])
    fig, axes = plt.subplots(len(rows), 2 + len(models), figsize=(3 * (2 + len(models)), 3 * len(rows)))
    for r, (image, gt, name) in enumerate(rows):
        rgb = (image[0].permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)).clip(0, 1)
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(np.array(gt.resize((352, 352))), cmap='gray')
        for c, (title, m) in enumerate(models):
            lab, nb, nf = subclass_map(m, image)
            cmap = ListedColormap(BG_COLOURS[:nb] + FG_COLOURS[:nf])
            axes[r, 2 + c].imshow(lab, cmap=cmap, vmin=-0.5, vmax=nb + nf - 0.5, interpolation='nearest')
            if r == 0:
                axes[r, 2 + c].set_title(title, fontsize=10)
        if r == 0:
            axes[r, 0].set_title('image')
            axes[r, 1].set_title('ground truth')
    for a in axes.ravel():
        a.axis('off')
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    plt.savefig(args.out, dpi=90)
    print('saved', args.out)


if __name__ == '__main__':
    main()
