"""Blind per-image tone-curve + vignette calibration for MSF_CRMD (Stage 2, 'tone' variant).

Classical, closed-form model (no deep learning, no reference at inference):

    out_c(p) = sum_k hat_k(x_c(p)) * theta_ck            piecewise-linear tone curve per channel
             + sum_{c'!=c} x_c'(p) * beta_cc'             cross-channel colour mixing
             + sum_j s_j(p) * (a_cj + g_cj * x_c(p))      smooth additive / multiplicative vignette field

Every coefficient (theta, beta, a, g) is a linear function of a per-image global
feature vector phi(x) computed from 8x8 block means. The model is therefore
linear in its weights and is fitted with ridge regression directly on pixel MSE
using accumulated normal equations (kron(D^T D, phi phi^T)).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KNOTS = np.array([0.0, 0.03, 0.07, 0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
LEVELS = np.array([0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98])
STEP = 8


def block_means(x: np.ndarray, step: int = STEP) -> np.ndarray:
    h, w, _ = x.shape
    hc, wc = -(-h // step), -(-w // step)
    iy = np.minimum(np.arange(hc * step), h - 1)
    ix = np.minimum(np.arange(wc * step), w - 1)
    p = x[iy][:, ix]
    return p.reshape(hc, step, wc, step, 3).mean((1, 3))


def _quantile_linear(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Quantiles along axis 0 with linear interpolation (matches MATLAB port)."""
    s = np.sort(v, axis=0)
    n = s.shape[0]
    idx = q * (n - 1)
    lo = np.floor(idx).astype(int)
    hi = np.ceil(idx).astype(int)
    f = (idx - lo)[:, None]
    return s[lo] * (1 - f) + s[hi] * f


def global_features(x: np.ndarray) -> np.ndarray:
    """Per-image feature vector (without intercept). x: HxWx3 in [0,1]."""
    z = block_means(x)
    hc, wc, _ = z.shape
    zf = z.reshape(-1, 3)
    pct = _quantile_linear(zf, LEVELS).T.ravel()  # channel-major, 21
    mu = zf.mean(0)
    sd = zf.std(0)
    chroma = (z.max(2) - z.min(2)).ravel()
    cst = [chroma.mean(), chroma.std(), _quantile_linear(chroma[:, None], np.array([0.9]))[0, 0]]
    dark = (x < 0.02).mean((0, 1))
    bright = (x > 0.98).mean((0, 1))
    # 3x3 regional luma means relative to the global mean (illumination layout / vignetting)
    y = z @ np.array([0.299, 0.587, 0.114])
    ry = np.array_split(np.arange(hc), 3)
    rx = np.array_split(np.arange(wc), 3)
    reg = np.array([y[np.ix_(a, b)].mean() for a in ry for b in rx]) - y.mean()
    return np.concatenate([pct, mu, sd, cst, dark, bright, reg])  # 21+3+3+3+3+3+9 = 45


def spatial_bases(h: int, w: int) -> np.ndarray:
    u = (np.arange(w) + 0.5) / w * 2 - 1
    v = (np.arange(h) + 0.5) / h * 2 - 1
    U, V = np.meshgrid(u, v)
    return np.stack([U, V, U * U - 1 / 3, V * V - 1 / 3, U * V], -1)  # HxWx5, ~zero mean


def hat_weights(xc: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation weights onto KNOTS. xc: (...,) -> (..., K)."""
    x = np.clip(xc, 0, 1)
    k = np.clip(np.searchsorted(KNOTS, x, side="right") - 1, 0, len(KNOTS) - 2)
    t = (x - KNOTS[k]) / (KNOTS[k + 1] - KNOTS[k])
    out = np.zeros(x.shape + (len(KNOTS),))
    np.put_along_axis(out, k[..., None], (1 - t)[..., None], -1)
    np.put_along_axis(out, (k + 1)[..., None], t[..., None], -1)
    return out


# Column layout of the full per-channel design (28 columns):
#   0-12 hat(x_c) tone-curve knots | 13-14 other channels | 15-19 spatial additive
#   20-24 spatial * x_c (gain field) | 25 const | 26 x_c | 27 x_c^2
N_COLS = 28
FEAT_COLS = {"full": list(range(N_COLS)),
             "dc": [25],                      # control: per-image offset only (as MSF v2 DC branch)
             "dc_vig": [15, 16, 17, 18, 19, 25],  # control: offset + additive vignette
             "struct": [15, 16, 17, 18, 19, 25, 26, 27]}


def design(x: np.ndarray, c: int, S: np.ndarray) -> np.ndarray:
    """Per-pixel design matrix for channel c. x: HxWx3 -> (H*W, 28)."""
    xc = x[..., c:c + 1]
    others = [k for k in range(3) if k != c]
    cols = [hat_weights(x[..., c]), x[..., others], S, S * xc, np.ones_like(xc), xc, xc * xc]
    return np.concatenate(cols, -1).reshape(-1, N_COLS)


def feature_map(f, fmean, fstd, quad):
    z = np.clip((f - fmean) / fstd, -4, 4)
    return np.concatenate([[1.0], z, z * z - 1]) if quad else np.concatenate([[1.0], z])


class ToneModel:
    def __init__(self, W: list[np.ndarray], fmean, fstd, quad: bool, meta: dict | None = None):
        self.W, self.fmean, self.fstd, self.quad, self.meta = W, fmean, fstd, quad, meta or {}

    def phi(self, x):
        return feature_map(global_features(x), self.fmean, self.fstd, self.quad)

    def apply(self, x: np.ndarray, phi_src: np.ndarray | None = None) -> np.ndarray:
        """Apply to image x. phi_src: features from the original input (defaults to x)."""
        phi = self.phi(x) if phi_src is None else phi_src
        h, w, _ = x.shape
        S = spatial_bases(h, w)
        out = np.empty_like(x)
        for c in range(3):
            D = design(x, c, S)
            coef = self.W[c] @ phi  # (P,)
            out[..., c] = (D @ coef).reshape(h, w)
        return np.clip(out, 0, 1)

    def save(self, path: Path):
        Path(path).write_text(json.dumps({
            "algorithm": "MSF_CRMD_ToneCurve", "knots": KNOTS.tolist(), "levels": LEVELS.tolist(),
            "step": STEP, "quad": self.quad, "feature_mean": self.fmean.tolist(),
            "feature_std": self.fstd.tolist(), "W": [w.tolist() for w in self.W], **self.meta}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "ToneModel":
        d = json.loads(Path(path).read_text())
        return cls([np.array(w) for w in d["W"]], np.array(d["feature_mean"]),
                   np.array(d["feature_std"]), d["quad"], {k: d[k] for k in d if k not in ("W",)})
