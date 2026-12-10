"""docs/figures/v3_prototype_similarity.png: pairwise cosine of the V3 prototypes on the dd4 node and after the MLP projection to d1, for the
V3 checkpoint of the results table (checkpoints/nonlearnable_v3_dd4.pth). The values are the ones printed by
prototype_cosines.py. CPU only, no images.

  python tools/verification/v3_similarity_figure.py [docs/figures/v3_prototype_similarity.png]
"""
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from protoseg_polyp.config import load_config
from protoseg_polyp.models import build_model, load_checkpoint


def cosine(P):
    """(classes, M, D) -> (classes*M, classes*M) cosine matrix, background prototypes first."""
    P = F.normalize(P.float().reshape(-1, P.shape[-1]), dim=-1)
    return (P @ P.t()).numpy()


def offdiag(C, idx):
    v = [C[i, j] for i, j in itertools.combinations(idx, 2)]
    return f'{min(v):.2f}-{max(v):.2f}'


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'docs/figures/v3_prototype_similarity.png'
    m = build_model(load_config('configs/nonlearnable_v3_dd4.yaml', [])['model'])
    load_checkpoint(m, 'checkpoints/nonlearnable_v3_dd4.pth')
    h = m.head.eval()
    with torch.no_grad():
        node = cosine(h.prototypes)                       # class 0 = background, class 1 = foreground
        proj = cosine(h.proto_proj_mlp(h.prototypes))
    M = h.prototypes.shape[1]
    labels = [f'BG_{i}' for i in range(M)] + [f'FG_{i}' for i in range(M)]
    bg, fg = range(M), range(M, 2 * M)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, C, title in ((axes[0], node, 'node prototypes (dd4)'), (axes[1], proj, 'projected to d1 (MLP)')):
        im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
        for i in range(2 * M):
            for j in range(2 * M):
                ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if abs(C[i, j]) > 0.75 else 'black')
        ax.axhline(M - 0.5, color='black', lw=1.5)
        ax.axvline(M - 0.5, color='black', lw=1.5)
        ax.set_xticks(range(2 * M), labels, rotation=45)
        ax.set_yticks(range(2 * M), labels)
        ax.set_title(f'V3 (table 1 model): {title}\nFG-FG cosine {offdiag(C, fg)}, BG-BG {offdiag(C, bg)}')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='cosine similarity')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f'saved {out}: dd4 FG {offdiag(node, fg)} -> d1 FG {offdiag(proj, fg)} | '
          f'dd4 BG {offdiag(node, bg)} -> d1 BG {offdiag(proj, bg)}')


if __name__ == '__main__':
    main()
