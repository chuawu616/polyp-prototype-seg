"""Training loop shared by every method (mirrors the original EMCAD polyp training script)."""
import json
import logging
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from .. import DEVICE
from ..data import get_loader, list_pairs, split_train_val
from .evaluate import DATASETS, evaluate, evaluate_pairs
from .losses import Criterion
from .trackers import PrototypeTracker


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for p in group['params']:
            if p.grad is not None:
                p.grad.data.clamp_(-grad_clip, grad_clip)


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _save(obj, path):
    """Write atomically, so a crash during the write cannot leave a truncated file behind."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _set_rng_state(s):
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])


def train(model, cfg, out_dir, device=DEVICE):
    """cfg: the full experiment config (see configs/). Writes check.pth, best.pth, epoch_N.pth, train.log.

    After every epoch the full training state (model, optimizer, epoch, best score, RNG states) is written to
    state.pth; a run started again in the same out_dir resumes after the last finished epoch (train.resume: true,
    the default) and sees the same data order as an uninterrupted run. state.pth is removed when training ends.
    """
    t, d = cfg['train'], cfg['data']
    os.makedirs(out_dir, exist_ok=True)
    # a dedicated logger per run (logging.basicConfig is a no-op once logging is configured in the process)
    log = logging.getLogger(f'protoseg.train.{os.path.abspath(out_dir)}')
    log.setLevel(logging.INFO)
    log.propagate = False
    handler = logging.FileHandler(os.path.join(out_dir, 'train.log'), mode='a')
    handler.setFormatter(logging.Formatter('[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                                           datefmt='%Y-%m-%d %I:%M:%S %p'))
    log.addHandler(handler)
    log.info('config: ' + json.dumps(cfg))

    if t.get('seed') is not None:
        seed_everything(t['seed'], t.get('deterministic', False))

    # Model selection: on a held-out part of the training set when data.val_fraction > 0; otherwise on the
    # test sets, which reproduces the original research code (and makes the reported numbers optimistic).
    val_fraction = d.get('val_fraction', 0.0)
    train_idx, val_pairs = None, None
    if val_fraction > 0:
        train_idx, val_idx = split_train_val(d['train_root'], val_fraction, seed=d.get('val_seed', 0))
        images, gts = list_pairs(d['train_root'])
        val_pairs = ([images[i] for i in val_idx], [gts[i] for i in val_idx])
        log.info(f'train/val split: {len(train_idx)} / {len(val_idx)} images')
    else:
        log.info('no validation split: best.pth is selected on the test sets (original protocol)')

    loader = get_loader(d['train_root'], t['batchsize'], t['img_size'], t.get('augmentation', False),
                        d.get('superpixel_root'), indices=train_idx)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=t['lr'], weight_decay=t.get('weight_decay', 1e-4))
    criterion = Criterion(cfg['loss'], model.head)
    tracker = PrototypeTracker(model.head) if hasattr(model.head, 'fg_channels') else None
    rates = t.get('multiscale', [1])
    select = cfg.get('eval', {}).get('select_protocol', 'unified')
    best, start = -1.0, 1
    state_path = os.path.join(out_dir, 'state.pth')
    if t.get('resume', True) and os.path.exists(state_path):
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        optimizer.load_state_dict(st['optimizer'])
        best, start = st['best'], st['epoch'] + 1
        _set_rng_state(st['rng'])
        log.info(f'resumed after epoch {st["epoch"]} (best {best}); prototype diagnostics cover the resumed epochs only')
        print(f'resumed after epoch {st["epoch"]}', flush=True)

    for epoch in range(start, t['epochs'] + 1):
        model.train()
        warm = t.get('hard_warmup_epochs')
        alpha = min(1.0, epoch / warm) if warm else 1.0
        for step, (images, gts, sp) in enumerate(loader, start=1):
            for rate in rates:
                optimizer.zero_grad()
                x, y, s = images.to(device), gts.to(device), sp.to(device)
                if rate != 1:
                    size = int(round(t['img_size'] * rate / 32) * 32)
                    x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=True)
                    y = F.interpolate(y, size=(size, size), mode='bilinear', align_corners=True)
                out = model(x, gt=y.squeeze(1).long(), sp=s, alpha=alpha)
                loss, terms = criterion(out, y, epoch)
                loss.backward()
                clip_gradient(optimizer, t.get('clip', 0.5))
                optimizer.step()
            if tracker is not None and 'sim' in out:
                tracker.update(out['sim'].detach(), y, epoch)
            if step % 20 == 0 or step == len(loader):
                msg = f'Epoch [{epoch:03d}/{t["epochs"]:03d}], Step [{step:04d}/{len(loader):04d}], ' + \
                      ', '.join(f'{k}: {v:.4f}' for k, v in terms.items())
                print(msg, flush=True)
                log.info(msg)

        _save(model.state_dict(), os.path.join(out_dir, 'check.pth'))
        if epoch in t.get('save_epochs', []):
            _save(model.state_dict(), os.path.join(out_dir, f'epoch_{epoch}.pth'))

        score, name, res = None, 'test mDice', None
        if val_pairs is not None:
            score, name = evaluate_pairs(model, val_pairs, select, t['img_size'], device)['dice'], 'val Dice'
            log.info(f'epoch: {epoch}, val dice: {score}')
        # With a validation split the test sets are only reported, so they can be scored just where it matters:
        # whenever best.pth changes, at save_epochs and at the last epoch (eval.test_each_epoch: false).
        if (val_pairs is None or cfg.get('eval', {}).get('test_each_epoch', True) or score > best
                or epoch in t.get('save_epochs', []) or epoch == t['epochs']):
            res = evaluate(model, d['test_root'], protocol=select, img_size=t['img_size'], device=device)
            for ds in DATASETS:
                log.info(f'epoch: {epoch}, dataset: {ds}, dice: {res[ds]["dice"]}')
            log.info(f'mDice: {res["mDice"]}')
            if val_pairs is None:
                score = res['mDice']
        print(f'epoch {epoch}: ' + (f'test mDice {res["mDice"]:.4f}' if res is not None else 'test not scored') +
              (f' | val Dice {score:.4f}' if val_pairs is not None else ''), flush=True)
        if score > best:
            best = score
            _save(model.state_dict(), os.path.join(out_dir, 'best.pth'))
            log.info(f'best {name} improved to {best} (epoch {epoch})')
        _save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, best=best,
                   rng=_rng_state()), state_path)

    if os.path.exists(state_path):
        os.remove(state_path)
    if tracker is not None:
        tracker.plot(out_dir)
    log.removeHandler(handler)
    handler.close()
    return best
