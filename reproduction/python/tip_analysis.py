"""TIP2018 analysis helpers (Colab):
  * esdnet_reference: published ESDNet / ESDNet-L TIP weights on the same shards and metric
    as m3_tip.evaluate (8-bit PSNR averaged per image, central-2/3 + 256 protocol).
  * worst_cases: per-image val metrics of a checkpoint, worst-N panel and a diagnosis
    (tone-normalised PSNR: if an oracle 3x3+bias colour fit recovers the image, the failure
    is tone; if not, it is structure / misalignment).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import m3_tip as T
from m3_final import M3Final, _tone_norm_psnr

VERSION = "2026-12-19a"
ESDNET_IDS = {"esdnet": ("1CcYDakV9r6sZTsJvdkzC-uutAlOrexW8", 1),
              "esdnet_l": ("1oqmpBM-3gDwEKRMKoS6cKT0-3_EzBPAf", 2)}


class _NoTone(nn.Module):
    """Adapter so a plain x->y network fits m3_tip.evaluate (model(x, thumb, box)). fp32."""

    def __init__(self, net, pick=lambda o: o):
        super().__init__()
        self.net, self.pick = net, pick

    def forward(self, x, thumb=None, box=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.pick(self.net(x.float()))


def _load_esdnet(repo, ckpt, sam):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from model.nets import my_model  # CVMI-Lab/UHDM
    net = my_model(48, 32, 64, 32, sam_number=sam)
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(st, dict):
        for k in ("state_dict", "model", "net", "params"):
            if k in st and isinstance(st[k], dict):
                st = st[k]
                break
    st = {k.replace("module.", "", 1): v for k, v in st.items()}
    missing, unexpected = net.load_state_dict(st, strict=False)
    print(f"  loaded {Path(ckpt).name}: missing {len(missing)}, unexpected {len(unexpected)}", flush=True)
    if missing:
        raise RuntimeError(f"checkpoint does not match ESDNet: {missing[:5]}")
    return net


def esdnet_reference(cfg, ref_dir="/content/drive/MyDrive/MoireLab/refs/esdnet",
                     repo="/content/UHDM", variants=("esdnet", "esdnet_l"), split="test"):
    """Evaluate published ESDNet TIP weights on our shards. split: 'test' (official) or 'val'."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_dir = Path(ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    if not Path(repo, "model", "nets.py").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/CVMI-Lab/UHDM.git", str(repo)], check=True)
    root = T._data_root(cfg)
    _, va, te, _ = T.build_splits(root, cfg.val_mod, 0, cfg.seed)
    items = te if split == "test" else va
    res = {}
    for v in variants:
        fid, sam = ESDNET_IDS[v]
        ck = ref_dir / f"tip_{v}.pth"
        if not ck.exists():
            subprocess.run(["pip", "-q", "install", "gdown"], check=True)
            subprocess.run(["gdown", "-q", f"https://drive.google.com/uc?id={fid}", "-O", str(ck)], check=True)
        net = _load_esdnet(repo, ck, sam).to(device)
        model = _NoTone(net, pick=lambda o: o[0]).to(device)
        s = T.evaluate(model, root, items, device, ssim=True, workers=4,
                       csv_path=ref_dir / f"{v}_{split}_metrics.csv")
        s["band"] = band_error_reduction(model, root, items, device)
        res[v] = s
        print("REF", v, split, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in s.items()}),
              flush=True)
    (ref_dir / f"reference_{split}_summary.json").write_text(json.dumps(res, indent=2))
    return res


@torch.inference_mode()
def worst_cases(cfg, n=20, split="val", ckpt=None, out_sub="analysis"):
    """Per-image metrics of best_ema.pt on val (default), worst-N panel + diagnosis CSV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir) / out_sub
    out.mkdir(parents=True, exist_ok=True)
    st = torch.load(ckpt or Path(cfg.out_dir) / "best_ema.pt", map_location="cpu", weights_only=False)
    model = T.build_model(cfg).to(device)
    model.load_state_dict(st["ema"])
    model.eval()
    root = T._data_root(cfg)
    _, va, te, _ = T.build_splits(root, cfg.val_mod, 0, cfg.seed)
    items = va if split == "val" else te
    s = T.evaluate(model, root, items, device, workers=4, csv_path=out / f"{split}_per_image.csv")
    print("ALL", split, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in s.items()}))
    with open(out / f"{split}_per_image.csv") as f:
        rows = list(csv.DictReader(f))
    order = np.argsort([float(r["dpsnr"]) for r in rows])[:n]

    # QC info from manifests
    qc = {}
    for m in Path(root).glob("train/b*/manifest.csv") if split == "val" else [Path(root) / "test/manifest.csv"]:
        with open(m) as f:
            for r in csv.DictReader(f):
                qc[r["name"]] = r
    by_name = {it[2]: it for it in items}
    store = T.ShardStore(root)
    tiles, diag = [], []
    for k in order:
        r = rows[k]
        shard, row, name = by_name[r["name"]]
        a, b = store.get(shard, row)
        o_ = (a.shape[0] - T.SIZE) // 2
        a = np.array(a[o_:o_ + T.SIZE, o_:o_ + T.SIZE])
        b = np.array(b[o_:o_ + T.SIZE, o_:o_ + T.SIZE])
        x = torch.from_numpy(a).permute(2, 0, 1).float().div(255)[None].to(device)
        y = T._forward(model, x, device)[0].permute(1, 2, 0).float().cpu().numpy()
        af, bf = a / 255.0, b / 255.0
        q = qc.get(name, {})
        d = {"name": name, "psnr_in": round(float(r["psnr_in"]), 2), "psnr_out": round(float(r["psnr_out"]), 2),
             "dpsnr": round(float(r["dpsnr"]), 2),
             "tonenorm_in": round(_tone_norm_psnr(af, bf), 2), "tonenorm_out": round(_tone_norm_psnr(y, bf), 2),
             "shift_mag": q.get("shift_mag"), "flags": q.get("flags"),
             "mean_diff_rgb": [q.get(f"mean_diff_{c}") for c in "rgb"]}
        d["diagnosis"] = ("tone" if d["tonenorm_out"] - d["psnr_out"] > 6 else
                          "structure/misalignment" if d["tonenorm_in"] < 20 else "texture")
        diag.append(d)
        tiles.append(np.concatenate([a, np.clip(y * 255, 0, 255).astype(np.uint8), b], 1))
    grid = np.concatenate([np.pad(t, ((0, 4), (0, 0), (0, 0))) for t in tiles], 0)
    Image.fromarray(grid).save(out / f"{split}_worst{n}.png")
    with open(out / f"{split}_worst{n}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diag[0]))
        w.writeheader()
        w.writerows(diag)
    from collections import Counter
    print("DIAGNOSIS", dict(Counter(d["diagnosis"] for d in diag)))
    for d in diag:
        print(d)
    return diag


# =============================================================================
# Tone vs moire error split (spectral)
# =============================================================================
_YCC = torch.tensor([[0.299, 0.587, 0.114],
                     [-0.168736, -0.331264, 0.5],
                     [0.5, -0.418688, -0.081312]])


@torch.inference_mode()
def band_error_reduction(model, root, items, device, lo=0.02, batch=64, workers=4):
    """Split the error (img - target) by spatial frequency.
    low band  (< lo cyc/px, incl. DC): exposure / white balance / vignetting  -> 'tone'
    high band (>= lo cyc/px):          moire pattern, texture, misalignment  -> 'moire'
    Returns % of error energy removed by the model in each band (luma / chroma / all),
    aggregated over all images, plus the per-image median."""
    model.eval()
    dl = torch.utils.data.DataLoader(T.EvalSet(root, items), batch_size=batch, num_workers=workers)
    M = _YCC.to(device)
    fy = torch.fft.fftfreq(T.SIZE, device=device)
    R = torch.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2)
    low = (R < lo).float()
    acc = {k: 0.0 for k in ("in_low_y", "in_high_y", "in_low_c", "in_high_c",
                            "out_low_y", "out_high_y", "out_low_c", "out_high_c")}
    per_img_low, per_img_high = [], []
    for x, y, _ in dl:
        x, y = x.to(device), y.to(device)
        o = T._forward(model, x, device)
        o = (o * 255).round() / 255
        e = {}
        for tag, img in (("in", x), ("out", o)):
            err = torch.einsum("ij,bjhw->bihw", M, img - y)
            P = torch.fft.fft2(err).abs() ** 2               # B,3,H,W
            pl, ph = (P * low).sum((-2, -1)), (P * (1 - low)).sum((-2, -1))
            e[tag] = (pl, ph)
            acc[f"{tag}_low_y"] += float(pl[:, 0].sum())
            acc[f"{tag}_high_y"] += float(ph[:, 0].sum())
            acc[f"{tag}_low_c"] += float(pl[:, 1:].sum())
            acc[f"{tag}_high_c"] += float(ph[:, 1:].sum())
        il, ih = e["in"][0].sum(1), e["in"][1].sum(1)
        ol, oh = e["out"][0].sum(1), e["out"][1].sum(1)
        per_img_low += (1 - ol / il.clamp_min(1e-12)).tolist()
        per_img_high += (1 - oh / ih.clamp_min(1e-12)).tolist()
    red = lambda i, o: round(100 * (1 - o / max(i, 1e-12)), 2)
    res = {
        "n": len(per_img_low), "lo_cyc_per_px": lo,
        "share_of_input_error_low_pct": round(100 * (acc["in_low_y"] + acc["in_low_c"]) /
                                              sum(acc[k] for k in acc if k.startswith("in_")), 2),
        "tone_reduction_pct": red(acc["in_low_y"] + acc["in_low_c"], acc["out_low_y"] + acc["out_low_c"]),
        "moire_reduction_pct": red(acc["in_high_y"] + acc["in_high_c"], acc["out_high_y"] + acc["out_high_c"]),
        "moire_reduction_luma_pct": red(acc["in_high_y"], acc["out_high_y"]),
        "moire_reduction_chroma_pct": red(acc["in_high_c"], acc["out_high_c"]),
        "tone_reduction_median_pct": round(100 * float(np.median(per_img_low)), 2),
        "moire_reduction_median_pct": round(100 * float(np.median(per_img_high)), 2),
    }
    return res


def moire_metric(cfg, split="test", ckpt=None, lo=0.02):
    """band_error_reduction for best_ema.pt of cfg.out_dir; writes <out_dir>/band_<split>.json."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(ckpt or Path(cfg.out_dir) / "best_ema.pt", map_location="cpu", weights_only=False)
    model = T.build_model(cfg).to(device)
    model.load_state_dict(st["ema"])
    root = T._data_root(cfg)
    _, va, te, _ = T.build_splits(root, cfg.val_mod, 0, cfg.seed)
    res = band_error_reduction(model, root, te if split == "test" else va, device, lo=lo)
    res["step"] = st["step"]
    (Path(cfg.out_dir) / f"band_{split}.json").write_text(json.dumps(res, indent=2))
    print("BAND", split, json.dumps(res), flush=True)
    return res
