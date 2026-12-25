"""Live demo: every processing stage of the hybrid Fourier-CNN on one image (CPU is enough).

Stages shown:
  1 input  2 log |FFT| (custom radix-2 FFT)  3 learned frequency mask  4 image after the mask
  5 tone-mapped image (ToneHead)  6 final output (tone + texture residual)  [7 reference]

    # any photo of a screen (centre-cropped and resized to 256x256 like the TIP2018 protocol)
    python python/demo_hybrid.py --ckpt ckpt/TIP_E2b/best_ema.pt --image my_screen_photo.jpg
    # a TIP2018 test pair by name (shows the reference and PSNR too)
    python python/demo_hybrid.py --ckpt ckpt/TIP_E2b/best_ema.pt --tip image_test_part003_00005652
Writes demo_<name>.png and opens it (unless --no-show).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_tip as T  # noqa: E402
from m3_final import THUMB_HW, full_box  # noqa: E402
from tip_panels import load_run  # noqa: E402
from transforms.custom_fft import fft2d, fftshift2d, log_magnitude  # noqa: E402

VERSION = "2026-12-21a"


def protocol_256(path):
    """TIP2018 protocol: central 2/3 crop, bilinear resize to 256x256."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    im = im.crop((w // 6, h // 6, w * 5 // 6, h * 5 // 6)).resize((256, 256), Image.BILINEAR)
    return np.array(im)


def tip_pair(p256, name):
    root = Path(p256) / "test"
    r = next(r for r in T._read_manifest(root / "manifest.csv") if r["name"] == name)
    s, t = T.ShardStore(root).get(f"shard_{int(r['shard']):05d}", int(r["row"]))
    return np.array(s), np.array(t)


def psnr(a, b):
    return -10 * np.log10(max(((a / 255.0 - b / 255.0) ** 2).mean(), 1e-12))


@torch.inference_mode()
def stages(model, img):
    x = T._to_t(img)[None]
    out = {"input": img}
    re, im = fft2d(x, norm="ortho")
    sr, si = fftshift2d(re, im)
    out["spectrum"] = log_magnitude(sr, si)[0].mean(0).numpy()
    t0 = time.perf_counter()
    xf = x
    if getattr(model, "fourier_front", False):
        f = model.fourier
        mask = f.predict_mask(re, im)                                  # [1,3,H,W], FFT order
        out["mask"] = torch.roll(mask, (128, 128), (-2, -1))[0].mean(0).numpy()
        xf = f(x)
        out["filtered"] = xf
        out["removed_energy_%"] = float(100 * (1 - (re ** 2 + im ** 2).mul(mask ** 2).sum()
                                               / (re ** 2 + im ** 2).sum()))
    th = F.adaptive_avg_pool2d(x, THUMB_HW)
    y, tone = model(x, th, full_box(1, x.device), return_tone=True)
    out["ms"] = 1000 * (time.perf_counter() - t0)
    to8 = lambda t: (t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    out["tone"] = to8(tone)
    out["output"] = to8(y)
    if "filtered" in out:
        out["filtered"] = to8(out["filtered"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--tip", help="TIP2018 test image name (needs --p256)")
    ap.add_argument("--p256", default="data/tip2018_p256")
    ap.add_argument("--out", default=".")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    import matplotlib
    if a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, step = load_run(a.ckpt, torch.device("cpu"))
    if a.image:
        img, ref, name = protocol_256(a.image), None, Path(a.image).stem
    else:
        img, ref = tip_pair(a.p256, a.tip)
        name = a.tip
    s = stages(model, img)
    panels = [("1 input", s["input"], None), ("2 log |F| (custom FFT)", s["spectrum"], "magma")]
    if "mask" in s:
        panels += [("3 learned mask (mean RGB)", s["mask"], "gray"),
                   (f"4 after mask (−{s['removed_energy_%']:.2f}% energy)", s["filtered"], None)]
    panels += [("5 tone(x) (ToneHead)", s["tone"], None), ("6 output", s["output"], None)]
    if ref is not None:
        panels += [("7 reference", ref, None)]
        panels[0] = (f"1 input  {psnr(img, ref):.2f} dB", img, None)
        panels[-2] = (f"6 output  {psnr(s['output'], ref):.2f} dB", s["output"], None)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.0))
    for ax, (ttl, im, cmap) in zip(axes, panels):
        if cmap == "gray":
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        elif cmap:
            ax.imshow(im, cmap=cmap, vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.9))
        else:
            ax.imshow(im)
        ax.set_title(ttl, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{Path(a.ckpt).parent.name} (step {step}) · {name} · {s['ms']:.0f} ms on CPU", fontsize=10)
    fig.tight_layout()
    path = Path(a.out) / f"demo_{name}.png"
    fig.savefig(path, dpi=150)
    print("wrote", path, f"| {s['ms']:.0f} ms", f"| mask removed {s.get('removed_energy_%', 0):.3f}% energy")
    if not a.no_show:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            plt.show()


if __name__ == "__main__":
    main()
