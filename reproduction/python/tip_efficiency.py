"""Computational efficiency of the TIP2018 models (parameters, CPU latency) and of the custom FFT.

Latency is measured with random weights: run time does not depend on the weight values.
    python python/tip_efficiency.py [--threads 4] [--out outputs/tip2018_efficiency.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_tip as T  # noqa: E402
from transforms.custom_fft import fft2d, ifft2d  # noqa: E402

VERSION = "2026-12-21a"
MODELS = {
    "E1 (CNN)": dict(),
    "E3 (hybrid)": dict(fourier_front=True),
    "E2b (hybrid, deep)": dict(tex_depth=3, features=56, fourier_front=True),
}


def timeit(fn, reps, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default="outputs/tip2018_efficiency.json")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    x = torch.rand(1, 3, 256, 256)
    res = {"version": VERSION, "device": f"CPU {platform.processor() or platform.machine()}, "
                                           f"{a.threads} threads, torch {torch.__version__}",
           "image": "1x3x256x256", "models": {}, "fft": {}}
    for name, kw in MODELS.items():
        m = T.build_model(T.Config(**kw)).eval()
        n = sum(p.numel() for p in m.parameters())
        nf = sum(p.numel() for p in m.fourier.parameters()) if getattr(m, "fourier_front", False) else 0
        t1 = timeit(lambda: T._forward(m, x, dev), a.reps)
        res["models"][name] = {"params": n, "fourier_params": nf, "ms_per_image": round(1000 * t1, 1),
                               "ms_per_image_tta4": round(4000 * t1, 1)}
        print(name, res["models"][name], flush=True)
    xr, xi = x.double(), torch.zeros_like(x.double())
    xr32 = x.float()
    res["fft"]["custom_fft2d_ms"] = round(1000 * timeit(lambda: fft2d(xr32, norm="ortho"), a.reps), 2)
    res["fft"]["custom_fft2d_ifft2d_ms"] = round(1000 * timeit(
        lambda: ifft2d(*fft2d(xr32, norm="ortho"), norm="ortho"), a.reps), 2)
    res["fft"]["torch_fft2_ms"] = round(1000 * timeit(lambda: torch.fft.fft2(xr32, norm="ortho"), a.reps), 2)
    re, im = fft2d(xr32, norm="ortho")
    ref = torch.fft.fft2(xr32, norm="ortho")
    res["fft"]["max_abs_err_vs_torch"] = float(max((re - ref.real).abs().max(), (im - ref.imag).abs().max()))
    back, _ = ifft2d(re, im, norm="ortho")
    res["fft"]["roundtrip_max_abs_err"] = float((back - xr32).abs().max())
    del xr, xi
    print(json.dumps(res["fft"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
