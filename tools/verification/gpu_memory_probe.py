"""Peak GPU memory of a few training steps of a config (same model, loss and step as the trainer), under a hard cap.

The cap (torch.cuda.set_per_process_memory_fraction) turns an overrun into a clean CUDA out-of-memory error instead of
letting WSL page GPU memory, which hung the driver (and the Windows desktop on the same GPU) on 2026-11-11.

  python tools/verification/gpu_memory_probe.py configs/pvt_linear.yaml configs/pvt_proto_fb88.yaml [--fraction 0.8]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from protoseg_polyp.config import load_config  # noqa: E402
from protoseg_polyp.engine.losses import Criterion  # noqa: E402
from protoseg_polyp.models import build_model  # noqa: E402


def probe(cfg_path, fraction, steps=2, overrides=()):
    cfg = load_config(cfg_path, list(overrides))
    t = cfg['train']
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg['model']).cuda().train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t['lr'], weight_decay=1e-4)
    crit = Criterion(cfg['loss'], model.head)
    b, s0 = t['batchsize'], t['img_size']
    x0 = torch.randn(b, 3, s0, s0, device='cuda')
    y0 = torch.zeros(b, 1, s0, s0, device='cuda')
    y0[:, :, s0 // 4:3 * s0 // 4, s0 // 4:3 * s0 // 4] = 1
    sp0 = torch.full((b, s0, s0), -1, dtype=torch.long, device='cuda')
    peaks = {}
    for rate in t.get('multiscale', [1]):
        torch.cuda.reset_peak_memory_stats()
        size = int(round(s0 * rate / 32) * 32)
        x = F.interpolate(x0, size=(size, size), mode='bilinear', align_corners=True) if rate != 1 else x0
        y = F.interpolate(y0, size=(size, size), mode='bilinear', align_corners=True) if rate != 1 else y0
        tic = time.time()
        for _ in range(steps):
            opt.zero_grad()
            out = model(x, gt=y.squeeze(1).long(), sp=sp0, alpha=1.0)
            loss, _ = crit(out, y, epoch=10)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        peaks[size] = (torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30,
                       (time.time() - tic) / steps)
        a, r, dt = peaks[size]
        print(f'  {cfg_path} {size}px: alloc {a:.2f} / reserved {r:.2f} GiB, {dt:.2f} s/step', flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('configs', nargs='+')
    ap.add_argument('--fraction', type=float, default=0.8)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    args = ap.parse_args()
    if len(args.configs) > 1:  # one fresh process per config, so a failed probe cannot leave memory behind
        import subprocess
        for c in args.configs:
            subprocess.run([sys.executable, os.path.abspath(__file__), c, '--fraction', str(args.fraction), '--set', *args.set])
        return
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    print(f'GPU {torch.cuda.get_device_name(0)}: {total:.1f} GiB, cap {args.fraction:.0%} = {total * args.fraction:.1f} GiB')
    for c in args.configs:
        try:
            peaks = probe(c, args.fraction, overrides=args.set)
            print(c, ' | '.join(f'{s}px: alloc {a:.1f} / reserved {r:.1f} GiB, {dt:.2f} s/step' for s, (a, r, dt) in peaks.items()),
                  flush=True)
        except torch.cuda.OutOfMemoryError as e:
            print(c, 'OUT OF MEMORY under the cap:', str(e).splitlines()[0][:160], flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
