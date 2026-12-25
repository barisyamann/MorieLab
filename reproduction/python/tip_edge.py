"""Edge / detail preservation metrics for TIP2018 outputs (luma, 8-bit images).

* GMSD (Xue et al., IEEE TIP 2014): standard deviation of the gradient-magnitude similarity map
  between output and reference. 0 = identical edges, larger = worse.
* Gradient energy ratio GER = sum |grad out|^2 / sum |grad ref|^2 on luma.
  < 1: the output is smoother than the reference (detail lost);
  > 1: the output has extra high-frequency energy (residual moire / artefacts).
  |log2 GER| is reported as the deviation from the ideal 1.
* Edge F1: Sobel magnitude above the 90th percentile of the reference = edge pixels;
  F1 between output and reference edge maps with a 1-pixel tolerance.

Scores the sub10 subset for the input, classical PNG folders and (optionally) M3 checkpoints:
    python python/tip_edge.py --p256 data/tip2018_p256 --subset data/tip2018_p256/test_png_sub10 \
        --png Classical_FullDC=outputs/tip2018_classical/full_dc \
        --run E1=ckpt/TIP_E1/best_ema.pt --out outputs/tip2018_edge
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, convolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_tip as T  # noqa: E402

VERSION = "2026-12-21a"
PREWITT_X = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], np.float64) / 3
SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], np.float64)


def luma(a):
    a = a.astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def gmsd(out, ref, c=170.0):
    """GMSD as in Xue et al. 2014 (images in 0..255, 2x average-pool downsampling, Prewitt)."""
    def prep(y):
        y = convolve(y, np.ones((2, 2)) / 4, mode="nearest")[::2, ::2]
        gx, gy = convolve(y, PREWITT_X, mode="nearest"), convolve(y, PREWITT_X.T, mode="nearest")
        return np.sqrt(gx ** 2 + gy ** 2)
    go, gr = prep(luma(out)), prep(luma(ref))
    gms = (2 * go * gr + c) / (go ** 2 + gr ** 2 + c)
    return float(gms.std())


def sobel_mag(y):
    return np.hypot(convolve(y, SOBEL_X, mode="nearest"), convolve(y, SOBEL_X.T, mode="nearest"))


def edge_scores(out, ref):
    so, sr = sobel_mag(luma(out)), sobel_mag(luma(ref))
    ger = float((so ** 2).sum() / max((sr ** 2).sum(), 1e-12))
    thr = np.percentile(sr, 90)
    eo, er = so > thr, sr > thr
    k = np.ones((3, 3), bool)
    prec = (eo & binary_dilation(er, k)).sum() / max(eo.sum(), 1)
    rec = (er & binary_dilation(eo, k)).sum() / max(er.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"gmsd": gmsd(out, ref), "ger": ger, "abs_log2_ger": abs(float(np.log2(max(ger, 1e-6)))),
            "edge_f1": float(f1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p256", required=True)
    ap.add_argument("--subset", required=True, help="folder whose *.png names define the image subset")
    ap.add_argument("--png", action="append", default=[], help="LABEL=folder of <name>.png outputs")
    ap.add_argument("--run", action="append", default=[], help="LABEL=best_ema.pt (TTA, CPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.p256) / "test"
    man = {r["name"]: r for r in T._read_manifest(root / "manifest.csv")}
    names = sorted(p.stem for p in Path(a.subset).glob("*.png") if p.stem in man)
    if a.limit:
        names = names[:a.limit]
    store = T.ShardStore(root)
    srcs = {"Input": None}
    srcs.update({s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in a.png})
    runs = []
    if a.run:
        from tip_panels import load_run, run_tta
        for s in a.run:
            lab, p = s.split("=", 1)
            runs.append((lab, load_run(p, torch.device("cpu"))[0]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, n in enumerate(names):
        r = man[n]
        s, t = (np.array(v) for v in store.get(f"shard_{int(r['shard']):05d}", int(r["row"])))
        imgs = {}
        for lab, d in srcs.items():
            imgs[lab] = s if d is None else np.array(Image.open(d / f"{n}.png").convert("RGB"))
        for lab, m in runs:
            o = run_tta(m, T._to_t(s)[None], torch.device("cpu"))[0].permute(1, 2, 0).numpy()
            imgs[lab] = (o * 255).round().clip(0, 255).astype(np.uint8)
        for lab, im in imgs.items():
            rows.append({"name": n, "method": lab, **edge_scores(im, t)})
        if (k + 1) % 100 == 0:
            print(k + 1, flush=True)
    labels = list(dict.fromkeys(r["method"] for r in rows))
    tag = "_".join(labels).replace(" ", "")
    with open(out / f"edge_metrics_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"n": len(names), "version": VERSION}
    for lab in labels:
        rr = [r for r in rows if r["method"] == lab]
        summ[lab] = {k: round(float(np.mean([r[k] for r in rr])), 4)
                     for k in ("gmsd", "ger", "abs_log2_ger", "edge_f1")}
        summ[lab]["ger_median"] = round(float(np.median([r["ger"] for r in rr])), 4)
    json.dump(summ, open(out / f"edge_summary_{tag}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
