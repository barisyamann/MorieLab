"""Classical baseline (MSF_CRMD, MATLAB) on the TIP2018 test set, scored exactly like the CNN runs.

    python tip_classical.py export <p256_root> <png_dir>
        writes <png_dir>/<name>.png (256x256 moire inputs of the 11,851 test pairs)
    (MATLAB) run_msf_crmd_tip2018(<png_dir>, <results_root>)
    python tip_classical.py score <p256_root> <results_root> <mode> [<mode> ...] [--subset <png_dir>]
        writes <results_root>/<mode>/../<mode>_metrics.csv and <mode>_summary.json

Metrics match m3_tip.evaluate (per-image PSNR on 8-bit images, skimage SSIM, in25 group)
and tip_analysis.band_error_reduction (tone / moire error split at 0.02 cyc/px).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "2026-12-20a"


def _test_items(root: Path):
    with open(root / "test" / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [(f"test/shard_{int(r['shard']):05d}", int(r["row"]), r["name"]) for r in rows]


def _shards(root: Path):
    cache = {}

    def get(shard, row):
        if shard not in cache:
            cache[shard] = (np.load(root / f"{shard}_src.npy", mmap_mode="r"),
                            np.load(root / f"{shard}_tgt.npy", mmap_mode="r"))
        s, t = cache[shard]
        return np.asarray(s[row]), np.asarray(t[row])
    return get


def export(root, png_dir):
    root, png_dir = Path(root), Path(png_dir)
    png_dir.mkdir(parents=True, exist_ok=True)
    get, n = _shards(root), 0
    for shard, row, name in _test_items(root):
        p = png_dir / f"{name}.png"
        if not p.exists():
            Image.fromarray(get(shard, row)[0]).save(p)
            n += 1
    print(f"export: wrote {n} PNGs to {png_dir}", flush=True)


# BT.601 RGB -> YCbCr (no offset), same matrix as tip_analysis._YCC
_YCC = np.array([[0.299, 0.587, 0.114],
                 [-0.168736, -0.331264, 0.5],
                 [0.5, -0.418688, -0.081312]])


def _band(err, low):
    e = np.einsum("ij,hwj->ihw", _YCC, err)
    P = np.abs(np.fft.fft2(e)) ** 2
    return (P * low).sum((-2, -1)), (P * (1 - low)).sum((-2, -1))     # [3], [3]


def score(root, results_root, mode, lo=0.02, subset=None):
    """subset: optional folder of <name>.png; only those images are scored (tag added to file names)."""
    from skimage.metrics import structural_similarity
    root, res_root = Path(root), Path(results_root)
    out_dir = res_root / mode
    get = _shards(root)
    f = np.fft.fftfreq(256)
    low = (np.sqrt(f[:, None] ** 2 + f[None, :] ** 2) < lo).astype(np.float64)
    rows, acc, med_l, med_h = [], np.zeros((2, 2, 2)), [], []      # acc[in/out, low/high, y/c]
    missing = 0
    only = {f[:-4] for f in os.listdir(subset)} if subset else None
    tag = f"_{Path(subset).name}" if subset else ""
    for shard, row, name in _test_items(root):
        if only is not None and name not in only:
            continue
        p = out_dir / f"{name}.png"
        if not p.exists():
            missing += 1
            continue
        s, t = get(shard, row)
        x, y = s / 255.0, t / 255.0
        o = np.asarray(Image.open(p).convert("RGB")) / 255.0
        mse_o = max(((o - y) ** 2).mean(), 1e-12)
        mse_i = max(((x - y) ** 2).mean(), 1e-12)
        po, pi = -10 * np.log10(mse_o), -10 * np.log10(mse_i)
        so = float(structural_similarity(o.astype(np.float32), y.astype(np.float32), channel_axis=2, data_range=1.0))
        rows.append({"name": name, "psnr_in": pi, "psnr_out": po, "dpsnr": po - pi, "ssim_out": so})
        il, ih = _band(x - y, low)
        ol, oh = _band(o - y, low)
        for k, (a, b) in enumerate(((il, ih), (ol, oh))):
            acc[k, 0] += [a[0], a[1:].sum()]
            acc[k, 1] += [b[0], b[1:].sum()]
        med_l.append(1 - ol.sum() / max(il.sum(), 1e-12))
        med_h.append(1 - oh.sum() / max(ih.sum(), 1e-12))
    if not rows:
        raise RuntimeError(f"no outputs in {out_dir}")
    d = np.array([r["dpsnr"] for r in rows])
    pin = np.array([r["psnr_in"] for r in rows])
    hi = pin >= 25
    red = lambda i, o: round(100 * (1 - o / max(i, 1e-12)), 2)
    summ = {
        "mode": mode, "subset": Path(subset).name if subset else "all", "n": len(rows), "missing": missing,
        "PSNR_in": float(pin.mean()), "PSNR": float(np.mean([r["psnr_out"] for r in rows])),
        "dPSNR": float(d.mean()), "dPSNR_median": float(np.median(d)),
        "regress_frac": float((d < -0.1).mean()), "worst": float(d.min()),
        "n_in25": int(hi.sum()),
        "dPSNR_in25": float(d[hi].mean()) if hi.any() else float("nan"),
        "regress_in25": float((d[hi] < -0.1).mean()) if hi.any() else float("nan"),
        "SSIM": float(np.mean([r["ssim_out"] for r in rows])),
        "band": {
            "lo_cyc_per_px": lo,
            "share_of_input_error_low_pct": round(100 * acc[0, 0].sum() / acc[0].sum(), 2),
            "tone_reduction_pct": red(acc[0, 0].sum(), acc[1, 0].sum()),
            "moire_reduction_pct": red(acc[0, 1].sum(), acc[1, 1].sum()),
            "moire_reduction_luma_pct": red(acc[0, 1, 0], acc[1, 1, 0]),
            "moire_reduction_chroma_pct": red(acc[0, 1, 1], acc[1, 1, 1]),
            "tone_reduction_median_pct": round(100 * float(np.median(med_l)), 2),
            "moire_reduction_median_pct": round(100 * float(np.median(med_h)), 2),
        },
    }
    with open(res_root / f"{mode}{tag}_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (res_root / f"{mode}{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print("CLASSICAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}),
          flush=True)
    return summ


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export(sys.argv[2], sys.argv[3])
    elif cmd == "score":
        args = sys.argv[4:]
        sub = None
        if "--subset" in args:
            i = args.index("--subset")
            sub = args[i + 1]
            args = args[:i] + args[i + 2:]
        for m in args:
            score(sys.argv[2], sys.argv[3], m, subset=sub)
    else:
        raise SystemExit(__doc__)
