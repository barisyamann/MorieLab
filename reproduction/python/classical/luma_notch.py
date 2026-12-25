"""Chroma-guided luma notch (MSF_CRMD Stage 1b prototype) and shared evaluation metrics.

Idea: screen moire is CFA / sub-pixel aliasing, so the same spatial frequency shows up
in chroma (where natural images have little energy) and in luma (where it hides among
real detail). Peaks are detected in the chroma spectrum of each 512x512 Hann tile; the
luma spectrum is attenuated only at those bins and only where luma also has excess
energy, toward a smoothed local background ("spectral median replacement").
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

M = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
MI = np.linalg.inv(M)

TILE, STRIDE = 512, 256


def rgb2ycc(x):
    return x @ M.T


def ycc2rgb(x):
    return np.clip(x @ MI.T, 0, 1)


def _reflect_pad(a, p):
    return np.pad(a, ((p, p), (p, p)), mode="reflect")


def luma_notch(x: np.ndarray, tau_c=np.log(10.0), tau_y=np.log(3.0), rmin=0.03, rmax=0.45,
               bg=15, strength=1.0, fft2=np.fft.fft2, ifft2=np.fft.ifft2, return_info=False):
    """x: HxWx3 RGB in [0,1]. Returns RGB with only luma AC modified (chroma, DC untouched)."""
    ycc = rgb2ycc(x)
    H, W = x.shape[:2]
    p = STRIDE
    Y, Cb, Cr = (_reflect_pad(ycc[..., k], p) for k in range(3))
    Hp, Wp = Y.shape
    h1 = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(TILE) / (TILE - 1))
    win = np.outer(h1, h1)
    f = np.fft.fftfreq(TILE)
    FR = np.hypot(*np.meshgrid(f, f))
    band = (FR >= rmin) & (FR <= rmax)
    ys = list(range(0, Hp - TILE + 1, STRIDE))
    xs = list(range(0, Wp - TILE + 1, STRIDE))
    if ys[-1] != Hp - TILE:
        ys.append(Hp - TILE)
    if xs[-1] != Wp - TILE:
        xs.append(Wp - TILE)
    out = np.zeros((Hp, Wp))
    wsum = np.zeros((Hp, Wp))
    touched = []
    for y0 in ys:
        for x0 in xs:
            sl = (slice(y0, y0 + TILE), slice(x0, x0 + TILE))
            ty = Y[sl]
            m = ty.mean()
            Fy = fft2((ty - m) * win)
            Fb = fft2((Cb[sl] - Cb[sl].mean()) * win)
            Fr = fft2((Cr[sl] - Cr[sl].mean()) * win)
            lc = np.log(np.abs(Fb) ** 2 + np.abs(Fr) ** 2 + 1e-12)
            ly = np.log(np.abs(Fy) ** 2 + 1e-12)
            # circular (periodic) smoothing = local spectral background
            bc = uniform_filter(lc, bg, mode="wrap")
            by = uniform_filter(ly, bg, mode="wrap")
            peak = band & (lc - bc > tau_c) & (lc == maximum_filter(lc, 3, mode="wrap"))
            peak = maximum_filter(peak, 3, mode="wrap") & band  # +-1 bin support
            excess = ly - by
            sel = peak & (excess > tau_y)
            sel |= sel[(-np.arange(TILE)) % TILE][:, (-np.arange(TILE)) % TILE]  # conjugate symmetry
            gain = np.ones((TILE, TILE))
            gain[sel] = np.exp(-0.5 * np.maximum(excess[sel], 0) * strength)  # |F| -> background
            touched.append(sel.mean())
            ry = np.real(ifft2(Fy * gain)) + m * win
            out[sl] += ry * win
            wsum[sl] += win * win
    Yo = (out / np.maximum(wsum, 1e-12))[p:p + H, p:p + W]
    Yo += ycc[..., 0].mean() - Yo.mean()
    ycc_o = ycc.copy()
    ycc_o[..., 0] = Yo
    res = ycc2rgb(ycc_o)
    return (res, {"touched_frac": float(np.mean(touched))}) if return_info else res


# ---------------------------------------------------------------- metrics
def psnr(a, b):
    return 10 * np.log10(1.0 / max(((a - b) ** 2).mean(), 1e-12))


def tone_normalized_psnr(out, ref, sub=2):
    """PSNR after the best 3x3+bias colour map out->ref (oracle). Isolates texture/moire error
    from per-shot tone; NOT a blind metric, used only as a diagnostic."""
    o = out[::sub, ::sub].reshape(-1, 3)
    r = ref[::sub, ::sub].reshape(-1, 3)
    A = np.c_[o, np.ones(len(o))]
    C, *_ = np.linalg.lstsq(A, r, rcond=None)
    full = np.clip(np.c_[out.reshape(-1, 3), np.ones(out.shape[0] * out.shape[1])] @ C, 0, 1)
    return psnr(full.reshape(out.shape), ref)


def band_power(x, lo, hi, chroma: bool):
    """Full-frame spectral energy of luma (chroma=False) or Cb+Cr in radial band [lo,hi] cyc/px."""
    ycc = rgb2ycc(x)
    H, W = x.shape[:2]
    FR = np.hypot(*np.meshgrid(np.fft.fftfreq(W), np.fft.fftfreq(H)))
    msk = (FR >= lo) & (FR <= hi)
    chans = (1, 2) if chroma else (0,)
    return sum((np.abs(np.fft.fft2(ycc[..., k] - ycc[..., k].mean())) ** 2)[msk].sum() for k in chans)
