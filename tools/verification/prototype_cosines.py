"""Pairwise cosine between prototypes stored in checkpoints (docs/verification.md #8, #11)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch, torch.nn.functional as F, itertools
def offdiag(P):
    P = F.normalize(P.float(), dim=-1); C = P @ P.t()
    v = [C[i, j].item() for i, j in itertools.combinations(range(len(P)), 2)]
    return f'{min(v):.2f}-{max(v):.2f}' if v else '-'
sd = torch.load('checkpoints/dinov3_concat_ft_proto_fb44.pth', map_location='cpu')
k = [k for k in sd if 'prototypes' in k]; print('dinov3 fb44 keys:', k)
P = sd[k[0]]; print('  DINOv3 fb44 fine-tuned  FG cos', offdiag(P[:4]), ' BG cos', offdiag(P[4:]), ' FG-BG max', f"{(F.normalize(P[:4],dim=-1)@F.normalize(P[4:],dim=-1).t()).max():.2f}")
# the DINOv3 similarity figure of docs/journey.md and the frozen / last-epoch counterparts (fetched from the lab server in Nov 2026; skipped if absent)
for name, title in (('dinov3_ft_proto_fb44', 'last block, fine-tuned (figure 6, right)'),
                    ('dinov3_concat_frozen_proto_fb44', 'blocks 2,4,..,12, frozen'),
                    ('dinov3_concat_ft_proto_fb44_last', 'blocks 2,4,..,12, fine-tuned, last epoch')):
    path = f'checkpoints/{name}.pth'
    if os.path.exists(path):
        P = torch.load(path, map_location='cpu', weights_only=False)['prototypes']
        print(f'  DINOv3 fb44 {title:42s} FG cos', offdiag(P[:4]), ' BG cos', offdiag(P[4:]))
sd = torch.load('checkpoints/pvt_proto_fb88.pth', map_location='cpu')
k = [k for k in sd if 'prototypes' in k]; P = sd[k[0]]
print('  PVT fb88  FG cos', offdiag(P[:8]), ' BG cos', offdiag(P[8:]))
# V3: node prototypes vs. MLP-projected prototypes
import sys, os; from protoseg_polyp.config import load_config
from protoseg_polyp.models import build_model, load_checkpoint
for ck in ('nonlearnable_v3_dd4', 'nonlearnable_v3_dd4_imagenet_init'):
    m = build_model(load_config('configs/nonlearnable_v3_dd4.yaml', [])['model']); load_checkpoint(m, f'checkpoints/{ck}.pth')
    h = m.head.eval()
    with torch.no_grad():
        proj = F.normalize(h.proto_proj_mlp(h.prototypes), dim=-1)
    print(f'  {ck}: dd4 FG cos {offdiag(h.prototypes[1])} -> d1 FG cos {offdiag(proj[1])} | dd4 BG cos {offdiag(h.prototypes[0])} -> d1 BG cos {offdiag(proj[0])}')
