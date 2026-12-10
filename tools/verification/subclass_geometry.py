"""Is the sub-class assignment explained by geometry? Correlation ratio eta^2 of a pixel coordinate given its sub-class.

Per test image (88x88 grid), per class (FG pixels / BG pixels of the GT), sub-class = arg-max over that class's
prototype channels. eta^2(x | sub-class) = between-group variance / total variance of x, for
  row   : vertical position
  col   : horizontal position
  dist  : distance to the GT boundary (FG: normalised to 1 at the polyp core; BG: normalised by the image max)
Reference 'colour k-means': KMeans (same M) on CIELab colour of the class's pixels in that image - a partition by
appearance only, to show how much a purely appearance-driven split correlates with position.
Means over images; images where a class has < 50 pixels are skipped.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import os, sys, json, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from protoseg_polyp.config import load_config
from protoseg_polyp.models import build_model, load_checkpoint
from protoseg_polyp.data import TestDataset
from protoseg_polyp import DEVICE

SETS, N = ('Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB'), 60
rr, cc = np.mgrid[0:88, 0:88].astype(float)

def eta2(x, lab):
    if x.var() == 0 or len(np.unique(lab)) < 2: return 0.0
    return sum((lab == g).mean() * (x[lab == g].mean() - x.mean()) ** 2 for g in np.unique(lab)) / x.var()

def lab88(img):
    rgb = (img[0].permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])).clip(0, 1)
    lab = rgb2lab(rgb)
    if lab.shape[0] != 88:
        lab = torch.nn.functional.avg_pool2d(torch.from_numpy(lab).permute(2, 0, 1)[None].float(), lab.shape[0] // 88)[0].permute(1, 2, 0).numpy()
    return lab

def coords(g):
    din = distance_transform_edt(g); dout = distance_transform_edt(~g)
    return {'FG': {'row': rr, 'col': cc, 'dist': din / max(din.max(), 1)},
            'BG': {'row': rr, 'col': cc, 'dist': dout / max(dout.max(), 1)}}

def summarise(acc):
    out = {}
    for cls, d in acc.items():
        out[cls] = {k: float(np.mean(v)) for k, v in d.items() if k != 'share'}
        out[cls]['share'] = np.round(np.mean(d['share'], 0), 2).tolist()
    return out

def new_acc(): return {c: {'row': [], 'col': [], 'dist': [], 'colour': [], 'share': []} for c in ('FG', 'BG')}

def colour_eta(lab_img, m, lab):
    return float(np.mean([eta2(lab_img[..., ch][m], lab) for ch in range(3)]))

@torch.no_grad()
def run_model(cfg_path, ckpt, source='sim'):
    cfg = load_config(cfg_path, [])
    model = build_model(cfg['model']).to(DEVICE).eval(); load_checkpoint(model, ckpt)
    h = model.head; chans = {'FG': list(h.fg_channels), 'BG': list(h.bg_channels)}
    acc = new_acc()
    for ds in SETS:
        for i, (img, gt, name) in enumerate(TestDataset(f'data/polyp/TestDataset/{ds}', 352)):
            if i >= N: break
            out = model(img.to(DEVICE))
            s = F.interpolate(out[source], size=(88, 88), mode='bilinear', align_corners=False)[0].cpu().numpy()
            g = np.array(gt.resize((88, 88))) > 128
            co, li = coords(g), lab88(img)
            for cls, m in (('FG', g), ('BG', ~g)):
                if m.sum() < 50: continue
                lab = s[chans[cls]].argmax(0)[m]
                for k in ('row', 'col', 'dist'): acc[cls][k].append(eta2(co[cls][k][m], lab))
                acc[cls]['colour'].append(colour_eta(li, m, lab))
                acc[cls]['share'].append(np.bincount(lab, minlength=len(chans[cls])) / len(lab))
    return summarise(acc)

def run_colour_kmeans(M=3):
    acc = new_acc()
    for ds in SETS:
        for i, (img, gt, name) in enumerate(TestDataset(f'data/polyp/TestDataset/{ds}', 88)):
            if i >= N: break
            lab_img = lab88(img)
            g = np.array(gt.resize((88, 88))) > 128
            co = coords(g)
            for cls, m in (('FG', g), ('BG', ~g)):
                if m.sum() < 50: continue
                lab = KMeans(M, n_init=3, random_state=0).fit_predict(lab_img[m])
                for k in ('row', 'col', 'dist'): acc[cls][k].append(eta2(co[cls][k][m], lab))
                acc[cls]['colour'].append(colour_eta(lab_img, m, lab))
                acc[cls]['share'].append(np.sort(np.bincount(lab, minlength=M) / len(lab))[::-1])
    return summarise(acc)

def run_geometric_reference(kind, M=3):
    """A partition by geometry only: row (or boundary-distance) quantiles of the class region, M groups."""
    acc = new_acc()
    for ds in SETS:
        for i, (img, gt, name) in enumerate(TestDataset(f'data/polyp/TestDataset/{ds}', 88)):
            if i >= N: break
            lab_img = lab88(img)
            g = np.array(gt.resize((88, 88))) > 128
            co = coords(g)
            for cls, m in (('FG', g), ('BG', ~g)):
                if m.sum() < 50: continue
                x = co[cls]['row' if kind == 'rows' else 'dist'][m]
                lab = np.searchsorted(np.quantile(x, np.linspace(0, 1, M + 1)[1:-1]), x, side='right')
                for k in ('row', 'col', 'dist'): acc[cls][k].append(eta2(co[cls][k][m], lab))
                acc[cls]['colour'].append(colour_eta(lab_img, m, lab))
                acc[cls]['share'].append(np.bincount(lab, minlength=M) / len(lab))
    return summarise(acc)

def fmt(name, r):
    return (f"{name:22s} FG row {r['FG']['row']:.2f} col {r['FG']['col']:.2f} dist {r['FG']['dist']:.2f} colour {r['FG'].get('colour', float('nan')):.2f} | "
            f"BG row {r['BG']['row']:.2f} col {r['BG']['col']:.2f} dist {r['BG']['dist']:.2f} colour {r['BG'].get('colour', float('nan')):.2f} | "
            f"use FG {r['FG']['share']} BG {r['BG']['share']}")

if __name__ == '__main__':
    out_json = sys.argv[1]
    results = json.load(open(out_json)) if os.path.exists(out_json) else {}
    jobs = [a.split(':') for a in sys.argv[2:]]   # name:config:checkpoint[:source]  or  kmeans:M
    for job in jobs:
        name = job[0]
        if name in results: print(fmt(name, results[name]), flush=True); continue
        if name.startswith('geo_'):
            r = run_geometric_reference(job[1], int(job[2]))
        elif name.startswith('colour_kmeans'):
            r = run_colour_kmeans(int(job[1]))
        else:
            r = run_model(job[1], job[2], job[3] if len(job) > 3 else 'sim')
        results[name] = r
        json.dump(results, open(out_json, 'w'), indent=1)
        print(fmt(name, r), flush=True)
