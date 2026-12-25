"""Correctness tests for the CNN (E1) and the hybrid Fourier-CNN (E4).

Most tests need no GPU, checkpoint or full dataset: they use randomly initialised models and the
24 TIP2018 pairs in data/tip2018_sample. The last tests also try the trained models in checkpoints/
(skipped if missing).
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio

from src.cnn.model import THUMB_HW, MoireCNN, full_box
from src.data import Sample
from src.evaluation import predict, psnr
from src.hybrid.custom_fft import fft2d
from src.hybrid.model import HybridFourierCNN
from src.inference import load_model, restore, stages
from src.training import EXPERIMENTS, Config, build_model, high_band

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "tip2018_sample"
CKPT = ROOT / "checkpoints"

# parameter counts from the report (6.9 Efficiency)
CONFIGS = {
    "CNN E1": (EXPERIMENTS["cnn_e1"], MoireCNN, 2_788_533),
    "Hybrid E4": (EXPERIMENTS["hybrid_e4"], HybridFourierCNN, 7_619_592),
}


def build(**kw):
    torch.manual_seed(0)
    return build_model(Config(**kw)).eval()


def images(n=2, size=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, size, size, generator=g)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_parameter_count_matches_report(name):
    kw, cls, expected = CONFIGS[name]
    model = build(**kw)
    assert type(model) is cls
    assert sum(p.numel() for p in model.parameters()) == expected


@pytest.mark.parametrize("name", list(CONFIGS))
def test_output_shape_and_range(name):
    x = images()
    y = predict(build(**CONFIGS[name][0]), x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1


def test_tone_head_starts_as_identity():
    """The tone head starts at zero: tone(x) == x before training."""
    model, x = build(), images()
    with torch.no_grad():
        _, tone = model(x, return_tone=True)
    assert torch.allclose(tone, x, atol=1e-5)


def test_thumbnail_and_box_defaults():
    """model(x) and model(x, thumbnail, full-frame box) give the same result."""
    model, x = build(), images()
    with torch.no_grad():
        a = model(x)
        b = model(x, torch.nn.functional.adaptive_avg_pool2d(x, THUMB_HW), full_box(2, x.device))
    assert torch.equal(a, b)


def test_fourier_filter_starts_near_identity_and_keeps_dc():
    """Mask bias -6.9 -> mask ~0.999 everywhere; the DC coefficient is protected (mask = 1)."""
    model, x = build(fourier_front=True), images()
    with torch.no_grad():
        y = model.fourier(x)
    assert torch.isfinite(y).all() and y.dtype == x.dtype
    assert (y - x).abs().max() < 0.01
    assert torch.allclose(y.mean(dim=(-2, -1)), x.mean(dim=(-2, -1)), atol=1e-5)


def test_fourier_filter_removes_a_learned_frequency():
    """When the mask is forced to zero outside DC, only the mean of each channel must remain."""
    model, x = build(fourier_front=True), images(n=1)
    last = [m for m in model.fourier.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(+20.0)          # sigmoid(-20) ~ 0 -> every frequency except DC is removed
        y = model.fourier(x)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    assert torch.allclose(y, mean.expand_as(x), atol=1e-4)


def test_gradients_reach_the_fourier_filter():
    model = build(fourier_front=True).train()
    model(images(n=1)).mean().backward()
    grads = [p.grad for p in model.fourier.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_hybrid_needs_power_of_two_size():
    with pytest.raises(ValueError):
        predict(build(fourier_front=True), images(n=1, size=200))


def test_fourier_bypass_switches_the_filter_off():
    """fourier_bypass=True (E4 ablation) must give the output of the unfiltered model with the same weights."""
    model, x = build(fourier_front=True, fourier_init_bias=-1.0), images(n=1)   # mask ~0.73: the effect is visible
    plain = MoireCNN()
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("fourier.")})
    with torch.no_grad():
        on = model(x)
        model.fourier_bypass = True
        off = model(x)
        ref = plain.eval()(x)
    assert (on - off).abs().max() > 1e-3
    assert torch.allclose(off, ref)


def test_high_band_removes_slow_variations():
    """high_band (E4 auxiliary loss) keeps fine texture and drops slow tone changes."""
    yy, xx = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
    smooth = (0.5 + 0.3 * torch.sin(2 * np.pi * xx / 256))[None, None]       # period 256 px (tone)
    fine = 0.1 * torch.sin(2 * np.pi * (xx + yy) / 6)[None, None]              # period ~4 px (moire band)
    hb = high_band(smooth + fine)
    inner = (slice(None), slice(None), slice(32, -32), slice(32, -32))
    assert high_band(smooth)[inner].abs().max() < 0.01
    assert torch.allclose(hb[inner], fine[inner], atol=0.02)


def test_custom_fft_matches_torch():
    x = images(n=1)
    re, im = fft2d(x, torch.zeros_like(x))
    ref = torch.fft.fft2(x, norm="ortho")      # fft2d is orthonormal by default
    assert torch.allclose(re, ref.real, atol=1e-3) and torch.allclose(im, ref.imag, atol=1e-3)


@pytest.mark.skipif(not (SAMPLE / "test" / "manifest.csv").exists(), reason="no TIP2018 sample")
def test_sample_data_and_psnr_metric():
    """The sample shard is read as in training; our PSNR matches skimage and the manifest."""
    s = Sample(SAMPLE)
    assert len(s.names) == 24
    for n in s.names[:6]:
        src, tgt = s.pair(n)
        assert src.shape == tgt.shape == (256, 256, 3) and src.dtype == np.uint8
        assert psnr(src, tgt) == pytest.approx(peak_signal_noise_ratio(tgt, src, data_range=255), abs=1e-6)
        assert psnr(src, tgt) == pytest.approx(float(s.rows[n]["psnr_in"]), abs=1e-3)
        assert s.classical(n, "full_dc").shape == (256, 256, 3)


def _sample_gain(model, sample):
    gains = []
    for n in sample.names:
        x, y = sample.pair(n)
        gains.append(psnr(restore(model, x), y) - psnr(x, y))
    return float(np.mean(gains))


@pytest.mark.skipif(not ((CKPT / "cnn_e1.pt").exists() and (CKPT / "hybrid_e4.pt").exists()),
                    reason="no trained models in checkpoints/")
def test_trained_checkpoints_on_the_sample():
    """The final models must clearly remove moire on the 24 samples and hybrid E4 must beat CNN E1."""
    sample = Sample(SAMPLE)
    cnn, step1 = load_model(CKPT / "cnn_e1.pt")
    hyb, step4 = load_model(CKPT / "hybrid_e4.pt")
    assert type(cnn) is MoireCNN and type(hyb) is HybridFourierCNN
    assert (step1, step4) == (58000, 100000)
    g1, g4 = _sample_gain(cnn, sample), _sample_gain(hyb, sample)
    assert g1 > 5.0
    assert g4 > g1


@pytest.mark.skipif(not (CKPT / "hybrid_e4.pt").exists(), reason="hybrid_e4.pt missing")
def test_hybrid_stages_and_negligible_mask():
    """The stages shown in the live demo; the report's finding: on a real photo the learned mask removes
    a very small share of the energy (below ~0.01% for E4)."""
    model, _ = load_model(CKPT / "hybrid_e4.pt")
    img, _ = Sample(SAMPLE).pair("image_test_part006_00006367")
    st = stages(model, img)
    assert {"spectrum", "mask", "filtered", "tone", "output"} <= set(st)
    assert st["mask"].shape == (256, 256) and 0 < st["mask"].min() <= st["mask"].max() <= 1
    assert 0 <= st["removed_energy_%"] < 0.1
    assert np.array_equal(st["output"], restore(model, img))
