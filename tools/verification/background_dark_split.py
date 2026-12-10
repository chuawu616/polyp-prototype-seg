"""Is the background colour split just 'black endoscope frame vs. tissue'? Recompute BG colour eta^2 without dark pixels."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import os, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from subclass_geometry import eta2, lab88, SETS, N
from protoseg_polyp.config import load_config
from protoseg_polyp.models import build_model, load_checkpoint
from protoseg_polyp.data import TestDataset
from protoseg_polyp import DEVICE
# models: name:config:checkpoint on the command line, or the three checkpoints discussed in docs/verification.md
JOBS = [a.split(':') for a in sys.argv[1:]] or [
    ('fb88_rerun', 'configs/pvt_proto_fb88.yaml', 'checkpoints/pvt_proto_fb88_rerun.pth'),
    ('v0_fb33', 'configs/nonlearnable_v0_fb33.yaml', 'checkpoints/nonlearnable_v0_fb33.pth'),
    ('dinov3_specialize', 'configs/dinov3_specialize_fhb424_warm10.yaml', 'checkpoints/dinov3_specialize_fhb424_warm10.pth')]
for name, cfg, ck in JOBS:
    c = load_config(cfg, []); m = build_model(c['model']).to(DEVICE).eval(); load_checkpoint(m, ck)
    bg = list(m.head.bg_channels); full, lit, dark_share, dark_purity = [], [], [], []
    with torch.no_grad():
        for ds in SETS:
            for i, (img, gt, _) in enumerate(TestDataset(f'data/polyp/TestDataset/{ds}', 352)):
                if i >= N: break
                s = F.interpolate(m(img.to(DEVICE))['sim'], size=(88, 88), mode='bilinear', align_corners=False)[0, bg].argmax(0).cpu().numpy()
                g = np.array(gt.resize((88, 88))) > 128; L = lab88(img)
                mb = ~g; lab = s[mb]
                full.append(np.mean([eta2(L[..., k][mb], lab) for k in range(3)]))
                ml = mb & (L[..., 0] > 15)
                if ml.sum() > 50: lit.append(np.mean([eta2(L[..., k][ml], s[ml]) for k in range(3)]))
                dark = mb & (L[..., 0] <= 15); dark_share.append(dark.sum() / mb.sum())
                if dark.sum() > 20: dark_purity.append(np.bincount(s[dark]).max() / dark.sum())
    print(f'{name:20s} BG colour eta2: all {np.mean(full):.2f} | without L*<=15 {np.mean(lit):.2f} | dark share of BG {np.mean(dark_share):.2f} | dark px in one sub-class {np.mean(dark_purity):.2f}', flush=True)
