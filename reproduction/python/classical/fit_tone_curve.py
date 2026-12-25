"""Fit the MSF_CRMD tone-curve stage on data/real_full/train only (5-fold CV model selection).

Usage:  .venv/bin/python -m python.classical.fit_tone_curve --out outputs/msf_crmd/tone_curve
Validation images are never read here. Per-image normal equations are cached in
<out>/train_normal_equations.npz so that model selection can be re-run cheaply.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from python.classical.tone_curve import FEAT_COLS, N_COLS, ToneModel, design, feature_map, global_features, spatial_bases

ROOT = Path(__file__).resolve().parents[2]
SUB = 4  # pixel subsampling stride for the normal equations
SEED = 20261216


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0


def accumulate(cache: Path):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    cs = sorted((ROOT / "data/real_full/train/corrupted").glob("*.png"))
    ts = sorted((ROOT / "data/real_full/train/clean").glob("*.png"))
    assert [c.name for c in cs] == [t.name for t in ts]
    recs = []
    for i, (c, t) in enumerate(zip(cs, ts)):
        x, y = load(c), load(t)
        S = spatial_bases(*x.shape[:2])[::SUB, ::SUB]
        xs, ys = x[::SUB, ::SUB], y[::SUB, ::SUB]
        r = {"name": c.name, "f": global_features(x), "raw": ((xs - ys) ** 2).mean(), "n": xs.shape[0] * xs.shape[1]}
        for ch in range(3):
            D = design(xs, ch, S)
            yc = ys[..., ch].ravel()
            r[ch] = (D.T @ D, D.T @ yc, yc @ yc)
        recs.append(r)
        if i % 25 == 0:
            print(f"accumulated {i + 1}/{len(cs)}", flush=True)
    cache.write_bytes(pickle.dumps(recs))
    return recs


def _mask(F, kind):
    """Boolean (N_COLS, F): which (design column, feature) weights are free."""
    m = np.zeros((N_COLS, F), bool)
    m[:, 0] = True  # every column has a fixed (train-wide) intercept term
    m[FEAT_COLS[kind], :] = True
    return m


def fit(recs, idx, kind, quad, lam, fmean, fstd, weight_pow):
    idx = list(idx)
    Phi = np.stack([feature_map(recs[i]["f"], fmean, fstd, quad) for i in idx])  # (N, F)
    N, F = Phi.shape
    wts = np.array([(1.0 / recs[i]["raw"]) ** weight_pow / recs[i]["n"] for i in idx])
    free = _mask(F, kind).ravel()
    PP = np.einsum("if,ig->ifg", Phi, Phi).reshape(N, F * F)
    W = []
    for ch in range(3):
        Ms = np.stack([recs[i][ch][0] for i in idx]).reshape(N, -1) * wts[:, None]   # (N, P*P)
        vs = np.stack([recs[i][ch][1] for i in idx]) * wts[:, None]                   # (N, P)
        # G[(p,f),(q,g)] = sum_i w_i M_i[p,q] phi_i[f] phi_i[g]
        G = (Ms.T @ PP).reshape(N_COLS, N_COLS, F, F).transpose(0, 2, 1, 3).reshape(N_COLS * F, N_COLS * F)
        b = (vs.T @ Phi).reshape(-1)
        G, b = G[np.ix_(free, free)], b[free]
        scale = np.trace(G) / len(G)
        pen = np.full(len(G), lam * scale)
        pen[np.flatnonzero(free) % F == 0] = 1e-5 * scale  # intercept terms ~unpenalised
        coef = np.zeros(N_COLS * F)
        coef[free] = np.linalg.solve(G + np.diag(pen), b)
        W.append(coef.reshape(N_COLS, F))
    return W


def eval_gain(recs, idx, quad, W, fmean, fstd):
    out = []
    for i in idx:
        r = recs[i]
        phi = feature_map(r["f"], fmean, fstd, quad)
        mse = 0.0
        for ch in range(3):
            M, v, yy = r[ch]
            c = W[ch] @ phi
            mse += (yy - 2 * c @ v + c @ M @ c) / r["n"]
        out.append(10 * np.log10(r["raw"] / max(mse / 3, 1e-10)))
    return np.array(out)


def norm_stats(recs, idx):
    F = np.stack([recs[i]["f"] for i in idx])
    return F.mean(0), F.std(0) + 1e-8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/msf_crmd/tone_curve")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    recs = accumulate(out / "train_normal_equations.pkl")
    n = len(recs)
    folds = np.array_split(np.random.default_rng(SEED).permutation(n), 5)
    rows = []
    grid = itertools.product(["dc", "dc_vig", "struct", "full"], [False, True], [0.1, 0.3, 1.0, 3.0, 10.0, 30.0], [0.0, 1.0])
    for kind, quad, lam, wp in grid:
        g = np.zeros(n)
        for k in range(5):
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            fm, fs = norm_stats(recs, tr)
            W = fit(recs, tr, kind, quad, lam, fm, fs, wp)
            g[folds[k]] = eval_gain(recs, folds[k], quad, W, fm, fs)
        row = dict(kind=kind, quad=quad, lam=lam, weight_pow=wp, cv_mean_dpsnr=round(g.mean(), 4),
                   cv_median=round(float(np.median(g)), 4), cv_regress_frac=round((g < -0.1).mean(), 4),
                   cv_p10=round(float(np.percentile(g, 10)), 4))
        rows.append(row)
        print(json.dumps(row), flush=True)
    best = max(rows, key=lambda r: r["cv_mean_dpsnr"] - 2.0 * r["cv_regress_frac"])
    fm, fs = norm_stats(recs, range(n))
    W = fit(recs, range(n), best["kind"], best["quad"], best["lam"], fm, fs, best["weight_pow"])
    ToneModel(W, fm, fs, best["quad"], {
        "fitted_on": "data/real_full/train (249 images, zero validation access)",
        "selection": "5-fold CV on train (seed 20261216), score = mean dPSNR - 2*regression fraction (<-0.1 dB)",
        "selected": best}).save(out / "tone_curve_model.json")
    with open(out / "cv_selection.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
