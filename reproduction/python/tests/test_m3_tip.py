"""Correctness checks for the CNN (M3, run E1) and the hybrid Fourier-CNN (runs E3 / E2b / E4).

Most tests need no GPU, no checkpoint and no full dataset: they use randomly initialised
models and the 24-pair TIP2018 sample in data/tip2018_sample. The last test also checks the
trained checkpoints in checkpoints/ (skipped if they are missing).
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio

import m3_tip as T
from transforms.custom_fft import fft2d

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "tip2018_sample" / "test"

# parameter counts reported in the report (Section "Efficiency")
CONFIGS = {
    "E1 CNN": (dict(), 2_788_533),
    "E3 hybrid": (dict(fourier_front=True), 2_794_056),
    "E2b / E4 hybrid (final)": (dict(fourier_front=True, tex_depth=3, features=56), 7_619_592),
}


def build(**kw):
    torch.manual_seed(0)
    return T.build_model(T.Config(**kw)).eval()


def images(n=2, size=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, size, size, generator=g)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_parameter_count_matches_report(name):
    kw, expected = CONFIGS[name]
    assert sum(p.numel() for p in build(**kw).parameters()) == expected


@pytest.mark.parametrize("name", list(CONFIGS))
def test_output_shape_and_range(name):
    x = images()
    y = T._forward(build(**CONFIGS[name][0]), x, torch.device("cpu"))
    assert y.shape == x.shape
    assert torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1


def test_tone_head_starts_as_identity():
    """The tone head is zero-initialised, so before training tone(x) == x."""
    model, x = build(), images()
    th = torch.nn.functional.adaptive_avg_pool2d(x, T.THUMB_HW)
    with torch.no_grad():
        _, tone = model(x, th, T.full_box(x.shape[0], x.device), return_tone=True)
    assert torch.allclose(tone, x, atol=1e-5)


def test_fourier_front_starts_near_identity_and_keeps_dc():
    """Mask bias -6.9 -> mask ~ 0.999 everywhere; the DC bin is protected (mask = 1)."""
    model, x = build(fourier_front=True), images()
    with torch.no_grad():
        y = model.fourier(x)
    assert torch.isfinite(y).all() and y.dtype == x.dtype
    assert (y - x).abs().max() < 0.01
    # DC = mean brightness of every channel is preserved exactly (up to float error)
    assert torch.allclose(y.mean(dim=(-2, -1)), x.mean(dim=(-2, -1)), atol=1e-5)


def test_fourier_front_removes_a_learned_frequency():
    """Force the mask to zero away from DC: only the mean of each channel must survive."""
    model, x = build(fourier_front=True), images(n=1)
    last = [m for m in model.fourier.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(+20.0)          # sigmoid(-20) ~ 0 -> every non-DC bin removed
        y = model.fourier(x)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    assert torch.allclose(y, mean.expand_as(x), atol=1e-4)


def test_gradients_reach_the_fourier_filter():
    model = build(fourier_front=True).train()
    x = images(n=1)
    th = torch.nn.functional.adaptive_avg_pool2d(x, T.THUMB_HW)
    out = model(x, th, T.full_box(1, x.device))
    out.mean().backward()
    grads = [p.grad for p in model.fourier.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_hybrid_needs_power_of_two_size():
    model, x = build(fourier_front=True), images(n=1, size=200)
    with pytest.raises(ValueError):
        T._forward(model, x, torch.device("cpu"))


def test_custom_fft_inside_the_filter_matches_torch():
    x = images(n=1)
    re, im = fft2d(x, torch.zeros_like(x))
    ref = torch.fft.fft2(x, norm="ortho")      # our fft2d is orthonormal by default
    assert torch.allclose(re, ref.real, atol=1e-3) and torch.allclose(im, ref.imag, atol=1e-3)


@pytest.mark.skipif(not (SAMPLE / "manifest.csv").exists(), reason="TIP2018 sample not present")
def test_sample_data_and_psnr_metric():
    """Reads the sample shard exactly like training does; our PSNR equals skimage's and the manifest."""
    rows = T._read_manifest(SAMPLE / "manifest.csv")
    store = T.ShardStore(SAMPLE)
    assert len(rows) == 24
    for r in rows[:6]:
        src, tgt = (np.asarray(a) for a in store.get(f"shard_{int(r['shard']):05d}", int(r["row"])))
        assert src.shape == tgt.shape == (256, 256, 3) and src.dtype == np.uint8
        ours = 10 * np.log10(1.0 / np.mean(((src / 255.0) - (tgt / 255.0)) ** 2))
        assert ours == pytest.approx(peak_signal_noise_ratio(tgt, src, data_range=255), abs=1e-6)
        assert ours == pytest.approx(float(r["psnr_in"]), abs=1e-3)


def test_fourier_bypass_switches_the_filter_off():
    """fourier_bypass=True (used by the E4 ablation) must give the output of the model without the mask."""
    model, x = build(fourier_front=True, fourier_init_bias=-1.0), images(n=1)   # mask ~ 0.73: visible effect
    th = torch.nn.functional.adaptive_avg_pool2d(x, T.THUMB_HW)
    box = T.full_box(1, x.device)
    with torch.no_grad():
        on = model(x, th, box)
        model.fourier_bypass = True
        off = model(x, th, box)
        model.fourier_bypass = False
        model.fourier_front = False          # same weights, no filter at all
        plain = model(x, th, box)
    assert (on - off).abs().max() > 1e-3
    assert torch.allclose(off, plain)


def test_high_band_removes_slow_variations():
    """high_band (E4 auxiliary loss) keeps fine texture and drops smooth tone changes."""
    yy, xx = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
    smooth = (0.5 + 0.3 * torch.sin(2 * np.pi * xx / 256))[None, None]       # period 256 px (tone)
    fine = 0.1 * torch.sin(2 * np.pi * (xx + yy) / 6)[None, None]              # period ~4 px (moire band)
    hb = T.high_band(smooth + fine)
    inner = (slice(None), slice(None), slice(32, -32), slice(32, -32))
    assert T.high_band(smooth)[inner].abs().max() < 0.01
    assert torch.allclose(hb[inner], fine[inner], atol=0.02)


def _sample_pairs():
    rows = T._read_manifest(SAMPLE / "manifest.csv")
    store = T.ShardStore(SAMPLE)
    xs, ys = zip(*(store.get(f"shard_{int(r['shard']):05d}", int(r["row"])) for r in rows))
    to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255
    return to_t(xs), to_t(ys)


CKPT = Path(__file__).resolve().parents[2] / "checkpoints"


@pytest.mark.skipif(not (CKPT / "e4_best_ema.pt").exists() or not (CKPT / "e1_best_ema.pt").exists(),
                    reason="trained checkpoints not in checkpoints/")
def test_trained_checkpoints_on_the_sample():
    """The final models must clearly remove moire on the 24 sample pairs, and E4 must beat E1."""
    from tip_panels import load_run
    x, y = _sample_pairs()
    gain = {}
    for name in ("e1_best_ema", "e4_best_ema"):
        model, _ = load_run(CKPT / f"{name}.pt", torch.device("cpu"))
        with torch.no_grad():
            out = T._forward(model, x, torch.device("cpu"))
        q = (out * 255).round() / 255
        p_out = -10 * torch.log10(((q - y) ** 2).mean((1, 2, 3)))
        p_in = -10 * torch.log10(((x - y) ** 2).mean((1, 2, 3)))
        gain[name] = float((p_out - p_in).mean())
    assert gain["e1_best_ema"] > 5.0
    assert gain["e4_best_ema"] > gain["e1_best_ema"]
