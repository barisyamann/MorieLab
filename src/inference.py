"""Loading the trained models and running them on a single image (a CPU is enough).

    from src.inference import load_model, stages, run_classical
    model, step = load_model("checkpoints/hybrid_e4.pt")
    st = stages(model, img)          # img: uint8 256x256x3 -> spectrum, mask, tone, output ...
"""
from __future__ import annotations

import glob
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import to_tensor, to_uint8
from .hybrid.custom_fft import fft2d, fftshift2d, log_magnitude
from .hybrid.model import HybridFourierCNN
from .training import build_model, config_from_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL_MODES = {"moire_only": "Fourier filter only", "full_dc": "Fourier + colour correction"}


def load_model(path, device="cpu"):
    """Checkpoint (config + EMA weights) -> (model, training step)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(config_from_checkpoint(st.get("config", {})))
    model.load_state_dict(st["ema"])
    return model.to(device).eval(), st.get("step")


def is_hybrid(model):
    return isinstance(model, HybridFourierCNN)


@torch.inference_mode()
def restore(model, img, tta=False):
    """uint8 HxWx3 -> uint8 HxWx3 (sides must be powers of two, e.g. 256x256)."""
    from .evaluation import predict
    return to_uint8(predict(model, to_tensor(img)[None], tta))


@torch.inference_mode()
def stages(model, img):
    """All intermediate stages of the model on one image (for the live demo and main.py)."""
    model.eval()
    x = to_tensor(img)[None]
    H, W = img.shape[:2]
    out = {"input": img}
    re, im = fft2d(x, norm="ortho")                                  # our own FFT
    sr, si = fftshift2d(re, im)
    out["spectrum"] = log_magnitude(sr, si)[0].mean(0).numpy()
    t0 = time.perf_counter()
    if is_hybrid(model):
        f = model.fourier
        mask = f.predict_mask(re, im)                                # [1,3,H,W], in FFT order
        out["mask"] = torch.roll(mask, (H // 2, W // 2), (-2, -1))[0].mean(0).numpy()
        out["filtered"] = to_uint8(f(x))
        e = re ** 2 + im ** 2
        out["removed_energy_%"] = float(100 * (1 - (e * mask ** 2).sum() / e.sum()))
    y, tone = model(x, return_tone=True)
    out["ms"] = 1000 * (time.perf_counter() - t0)
    out["tone"] = to_uint8(tone)
    out["output"] = to_uint8(y)
    return out


# ----------------------------------------------------------------------------- classical method (MATLAB)
def find_matlab():
    for c in [shutil.which("matlab")] + sorted(glob.glob("/Applications/MATLAB_*.app/bin/matlab"))[::-1]:
        if c and Path(c).exists():
            return c
    return None


def run_classical(img, mode="full_dc", matlab=None):
    """Runs MSF_CRMD in MATLAB on one image -> (uint8 output or None, note)."""
    matlab = matlab or find_matlab()
    if not matlab:
        return None, "MATLAB not found"
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "in", Path(tmp) / "out"
        src.mkdir()
        Image.fromarray(img).save(src / "image.png")
        cmd = f"cd('{ROOT}'); setup; run_msf_crmd_tip2018('{src}', '{out}', {{'{mode}'}}, 0)"
        t0 = time.perf_counter()
        r = subprocess.run([matlab, "-batch", cmd], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=600)
        res = out / mode / "image.png"
        if r.returncode or not res.exists():
            return None, "MATLAB error: " + (r.stderr or r.stdout)[-300:]
        return (np.array(Image.open(res).convert("RGB")),
                f"run in MATLAB ({time.perf_counter() - t0:.0f} s, including start-up)")
