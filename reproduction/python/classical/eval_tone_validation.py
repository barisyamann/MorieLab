"""One-shot validation of the frozen MSF_CRMD tone stage (run after fit_tone_curve.py).

Inputs: data/real_full/validation and Stage 1 (MSF_CRMD_MoireOnly) outputs produced by the
unchanged MATLAB msf_crmd_restore (16-bit TIFF directory given by --stage1; Pillow truncates 16-bit RGB PNG).
Writes per-image metrics + summary to outputs/msf_crmd/tone_curve/.
Tone-normalised PSNR is an oracle diagnostic (best 3x3+bias colour map onto the reference);
it isolates texture / moire error from per-shot tone and is never used for selection.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from skimage.metrics import structural_similarity

from python.classical.luma_notch import band_power, psnr, tone_normalized_psnr
from python.classical.tone_curve import ToneModel

ROOT = Path(__file__).resolve().parents[2]


def luma_ssim(a, b):
    w = np.array([0.299, 0.587, 0.114])
    return structural_similarity(a @ w, b @ w, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--out", default="outputs/msf_crmd/tone_curve")
    a = ap.parse_args()
    out = ROOT / a.out
    tm = ToneModel.load(out / "tone_curve_model.json")
    vd = ROOT / "data/real_full/validation"
    names = sorted(p.name for p in (vd / "corrupted").glob("*.png"))
    rows = []
    for i, n in enumerate(names):
        x = np.asarray(Image.open(vd / "corrupted" / n).convert("RGB"), np.float64) / 255
        y = np.asarray(Image.open(vd / "clean" / n).convert("RGB"), np.float64) / 255
        s1 = tifffile.imread(Path(a.stage1) / n.replace(".png", ".tif")).astype(np.float64) / 65535
        phi = tm.phi(x)
        outs = {"Identity": x, "MSF_MoireOnly": s1, "Tone_only": tm.apply(x, phi), "MSF_Full_Tone": tm.apply(s1, phi)}
        cb0 = band_power(x - y, 0.04, 0.45, True)
        for m, o in outs.items():
            rows.append(dict(Image=n, Method=m, PSNR=psnr(o, y), SSIM_Y=luma_ssim(o, y),
                             ToneNormPSNR=tone_normalized_psnr(o, y),
                             ChromaErrBandRed_Pct=100 * (1 - band_power(o - y, 0.04, 0.45, True) / cb0)))
        # clean-input control: the stage applied to the reference itself
        c = tm.apply(y)
        rows.append(dict(Image=n, Method="Tone_on_clean", PSNR=psnr(c, y), SSIM_Y=luma_ssim(c, y),
                         ToneNormPSNR=np.nan, ChromaErrBandRed_Pct=np.nan))
        print(f"{i + 1}/{len(names)} {n}", flush=True)
    with open(out / "validation_metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    base = {r["Image"]: r for r in rows if r["Method"] == "Identity"}
    summ = []
    for m in ["Identity", "MSF_MoireOnly", "Tone_only", "MSF_Full_Tone", "Tone_on_clean"]:
        R = [r for r in rows if r["Method"] == m]
        d = np.array([r["PSNR"] - base[r["Image"]]["PSNR"] for r in R])
        summ.append(dict(Method=m, N=len(R), PSNR=np.mean([r["PSNR"] for r in R]), dPSNR=d.mean(),
                         dPSNR_median=np.median(d), Regress_lt_m0p1=(d < -0.1).mean(),
                         SSIM_Y=np.mean([r["SSIM_Y"] for r in R]),
                         dSSIM_Y=np.mean([r["SSIM_Y"] - base[r["Image"]]["SSIM_Y"] for r in R]),
                         ToneNormPSNR=np.nanmean([r["ToneNormPSNR"] for r in R]),
                         dToneNormPSNR=np.nanmean([r["ToneNormPSNR"] - base[r["Image"]]["ToneNormPSNR"] for r in R]),
                         ChromaErrBandRed_Pct=np.nanmean([r["ChromaErrBandRed_Pct"] for r in R])))
    with open(out / "validation_summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)
    for s in summ:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == "__main__":
    main()
