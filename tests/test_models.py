import pytest
import torch

from conftest import DINO_CONFIGS, PVT_CONFIGS, RUN_DINOV3, offline_config
from protoseg_polyp.engine.losses import Criterion
from protoseg_polyp.models import build_model
from protoseg_polyp.models.encoders import PVTEMCAD
from protoseg_polyp.ops import l2_normalize


def _batch(sp=False, size=64):
    x = torch.randn(2, 3, size, size)
    y = torch.zeros(2, 1, size, size)
    y[:, :, size // 4:3 * size // 4, size // 5:4 * size // 5] = 1
    s = torch.randint(0, 30, (2, size, size)) if sp else torch.full((2, size, size), -1)
    return x, y, s


def _train_step(cfg):
    model = build_model(cfg['model']).train()
    x, y, s = _batch(sp=bool(cfg['data'].get('superpixel_root')))
    out = model(x, gt=y.squeeze(1).long(), sp=s, alpha=0.5)
    loss, terms = Criterion(cfg['loss'], model.head)(out, y, epoch=8)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    return model, out, loss, terms, grads


@pytest.mark.parametrize('name', PVT_CONFIGS)
def test_config_trains_one_step(name):
    cfg = offline_config(name)
    model, out, loss, terms, grads = _train_step(cfg)
    assert torch.isfinite(loss)
    assert set(terms) == {k for k in cfg['loss']}          # every configured loss is active
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert out['fg_prob'].shape == (2, 1, 64, 64)
    model.eval()
    with torch.no_grad():
        p = model(_batch()[0])['fg_prob']
    assert p.shape == (2, 1, 64, 64) and 0 <= p.min() and p.max() <= 1


@pytest.mark.parametrize('name', [n for n in PVT_CONFIGS if n.startswith(('nonlearnable', 'pseudo'))])
def test_nonlearnable_prototypes_move_by_ema_only(name):
    cfg = offline_config(name)
    model = build_model(cfg['model'])
    assert 'prototypes' not in dict(model.head.named_parameters())   # not optimised by gradients
    # every forward re-normalises the prototypes (as the original code did); only training moves them
    before = l2_normalize(model.head.prototypes.clone())
    model.eval()
    with torch.no_grad():
        model(_batch()[0])
    assert torch.allclose(model.head.prototypes, before, atol=1e-6)  # eval: normalisation only
    model.train()
    x, y, s = _batch()
    model(x, gt=y.squeeze(1).long(), sp=s)
    assert not torch.allclose(model.head.prototypes, before)          # training step does (EMA)
    assert torch.allclose(model.head.prototypes.norm(dim=-1), torch.ones(before.shape[:2]), atol=1e-5)


def test_pvt_emcad_feature_nodes():
    enc = PVTEMCAD().eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        f = enc(x)
    shapes = {k: tuple(v.shape[1:]) for k, v in f.items()}
    assert shapes['d1'] == (64, 16, 16) and shapes['dd4'] == (512, 2, 2)
    assert shapes['dd3'][0] == 320 and shapes['dd2'][0] == 128 and shapes['dd1'][0] == 64
    assert torch.equal(f['dd4'], f['x4'])
    assert not f['dd3'].requires_grad


def test_detach_taps_controls_gradient_through_dd4():
    for detach in (True, False):
        dd4 = PVTEMCAD(detach_taps=detach)(torch.randn(1, 3, 64, 64))['dd4']
        assert dd4.requires_grad != detach
    # not dd4.sum(): dd4 leaves a freshly initialised LayerNorm, whose channel sum is constant, so that gradient
    # is only rounding noise (exactly 0 on some CPUs)
    enc = PVTEMCAD(detach_taps=False)
    dd4 = enc(torch.randn(1, 3, 64, 64))['dd4']
    (dd4 * torch.randn_like(dd4)).sum().backward()
    assert enc.backbone.patch_embed1.proj.weight.grad.abs().sum() > 0


@pytest.mark.skipif(not RUN_DINOV3, reason='set PROTOSEG_TEST_DINOV3=1 (downloads DINOv3 code via torch.hub)')
@pytest.mark.parametrize('name', DINO_CONFIGS)
def test_dinov3_config_trains_one_step(name):
    _, out, loss, _, _ = _train_step(offline_config(name))
    assert torch.isfinite(loss) and out['fg_prob'].shape == (2, 1, 64, 64)


def test_superpixel_ids_are_grouped_per_image():
    """Superpixel ids restart at 0 in every image; only legacy_sp_ids pools equal ids across the batch."""
    from protoseg_polyp.models.nonlearnable import PseudoLabelHead
    torch.manual_seed(0)
    feats = {'d1': torch.randn(2, 64, 8, 8)}
    feats['d1'][1] = -feats['d1'][0]                          # image 2 = opposite features, same superpixel ids
    gt = torch.zeros(2, 8, 8, dtype=torch.long)               # everything background
    sp = torch.arange(4).repeat_interleave(16).view(1, 8, 8).repeat(2, 1, 1)  # 4 row bands, ids 0..3 in both images
    labels = {}
    for legacy in (True, False):
        head = PseudoLabelHead(in_dim=64, num_prototype=2, legacy_sp_ids=legacy).train()
        lab = head(feats, (8, 8), gt=gt, sp=sp)['pseudo_labels'].view(2, 8, 8)
        labels[legacy] = lab
        for img in range(2):                                  # a superpixel always gets a single label
            for i in range(4):
                assert lab[img][sp[img] == i].unique().numel() == 1
    # legacy: superpixel i of image 1 and of image 2 are one unit, hence identical labels in both images
    assert torch.equal(labels[True][0], labels[True][1])


def test_grad_checkpoint_gives_identical_gradients():
    """Activation checkpointing of the PVTv2 blocks must not change outputs or gradients (incl. stochastic depth)."""
    cfg = offline_config('pvt_proto_fb88.yaml')
    grads, outs = [], []
    for ckpt in (False, True):
        c = dict(cfg['model'])
        c['encoder'] = dict(c['encoder'], grad_checkpoint=ckpt)
        torch.manual_seed(0)
        model = build_model(c).train()
        x, y, s = _batch(size=64)
        torch.manual_seed(1)                      # same drop-path masks in both runs
        out = model(x, gt=y.squeeze(1).long(), sp=s)
        loss, _ = Criterion(cfg['loss'], model.head)(out, y, epoch=1)
        loss.backward()
        outs.append(out['fg_logit'].detach())
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert torch.equal(outs[0], outs[1])
    assert grads[0].keys() == grads[1].keys()
    assert max((grads[0][n] - grads[1][n]).abs().max().item() for n in grads[0]) < 1e-6
