"""M3 on TIP2018 (256x256 protocol). Reuses the M3Final model/loss from m3_final.py.

Data: shards written by python/data_prep/tip2018_prepare.py
    <data_root>/train/bNN/shard_*_{src,tgt}.npy  uint8 [N,264,264,3] + manifest.csv
    <data_root>/test/shard_*_{src,tgt}.npy       uint8 [N,256,256,3] + manifest.csv
Split (written to <out_dir>/splits.json):
    * pairs with any QC flag are dropped from train/val (test is kept complete: official protocol)
    * train pairs whose target dHash also occurs in test are dropped (leak guard)
    * val = ~2% of train, chosen by target-dHash group (duplicates stay on one side)
Selection on val, one-shot report on the full official test set.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import torch.nn as nn

from m3_final import (EMA, THUMB_HW, M3Final, ResBlock, charbonnier, full_box, photometric_aug,
                      regional_log_mse)

VERSION = "2026-12-22b"
SIZE = 256


@dataclass
class Config:
    data_root: str = "/content/drive/MyDrive/MoireLab/datasets/TIP2018/p256"
    local_cache: str = "/content/tip_p256"      # shards are copied here (fast random access)
    out_dir: str = "/content/drive/MyDrive/MoireLab/runs/TIP_E1"
    seed: int = 2026
    val_mod: int = 50                # val = crc32(target dHash) % val_mod == 0  (~2%)
    train_limit: int = 0             # >0: use only this many train pairs (data-scaling runs)
    batch: int = 32
    iters: int = 60000
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup: int = 1000
    ema: float = 0.999
    features: int = 48
    knots: int = 16
    w_tone: float = 0.25
    w_log: float = 0.05
    log_region: int = 32
    photo_aug_p: float = 0.3
    eval_every: int = 2000
    eval_n: int = 2000               # val pairs used at each periodic evaluation
    tone_gate: bool = False          # E2a: global gate a in (0,1): tone = x + a*(tone(x) - x)
    identity_p: float = 0.0          # E2a: fraction of training samples with input = target
    tex_depth: int = 2               # E2b: 3 -> TextureNet with an extra 1/8 level (32x32 at 256)
    fourier_front: bool = False      # E3: learnable Fourier filter (Custom FFT) in front of tone + texture
    fourier_features: int = 16       # E3: width of the mask-predicting CNN on the log spectrum
    fourier_init_bias: float = -6.9  # E4: -4 -> mask ~0.98 at init (less saturated sigmoid, ~18x larger gradient)
    fourier_lr_mult: float = 1.0     # E4: learning-rate multiplier for the Fourier filter (no weight decay)
    w_fourier: float = 0.0           # E4: aux loss on the filtered image's high band (> ~1/32 cyc/px) vs target,
                                     #     so the frequency mask itself must remove moire (not only the CNN)
    workers: int = 8
    amp: bool = True
    resume: str = ""                 # "auto" -> out_dir/last.pt if it exists
    init_from: str = ""              # warm start: EMA weights of an earlier run with the same architecture
                                     # (used only when not resuming; the Fourier mask bias is reset to
                                     # fourier_init_bias so the filter starts from a trainable point)


# =============================================================================
# Model
# =============================================================================
class TextureNetDeep(nn.Module):
    """E2b: TextureNet with three downsamplings (1, 1/2, 1/4, 1/8). Channels f, 2f, 3f, 3f.
    The dilated middle runs at 1/8 (32x32 at 256 px) -> receptive field covers the whole crop,
    so the residual can also fix slowly varying local tone, not only texture."""

    def __init__(self, f=64, g=128):
        super().__init__()
        c1, c2, c3 = f, 2 * f, 3 * f
        self.stem = nn.Conv2d(6, c1, 3, padding=1)
        self.e1 = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(ResBlock(c2), ResBlock(c2, 2))
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.e3 = nn.Sequential(ResBlock(c3), ResBlock(c3, 2))
        self.d3 = nn.Conv2d(c3, c3, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[ResBlock(c3, d) for d in (1, 2, 4, 8, 1, 2)])
        self.film = nn.Linear(g, 2 * c3)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.u3 = nn.Conv2d(2 * c3, c3, 3, padding=1)
        self.r3 = ResBlock(c3)
        self.u2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.r2 = ResBlock(c2)
        self.u1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.r1 = ResBlock(c1)
        self.out = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _up(a, ref):
        return F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x, tone, g):
        s1 = self.e1(F.gelu(self.stem(torch.cat([x, tone], 1))))
        s2 = self.e2(F.gelu(self.d1(s1)))
        s3 = self.e3(F.gelu(self.d2(s2)))
        m = self.mid(F.gelu(self.d3(s3)))
        sc, sh = self.film(g).chunk(2, 1)
        m = m * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        u = self.r3(F.gelu(self.u3(torch.cat([self._up(m, s3), s3], 1))))
        u = self.r2(F.gelu(self.u2(torch.cat([self._up(u, s2), s2], 1))))
        u = self.r1(F.gelu(self.u1(torch.cat([self._up(u, s1), s1], 1))))
        return self.out(u)


class M3Tip(M3Final):
    """M3Final + options: global tone gate (E2a), deeper TextureNet (E2b), learnable Fourier
    front-end (E3: per-image frequency mask predicted from the log spectrum, Custom FFT).
    With all options off it is exactly M3Final (same state_dict keys): E1 checkpoints load unchanged."""

    def __init__(self, features=48, knots=16, tone_gate=False, tex_depth=2, fourier_front=False,
                 fourier_features=16, fourier_init_bias=-6.9):
        super().__init__(features, knots)
        self.tone_gate = tone_gate
        self.fourier_front = fourier_front
        if fourier_front:
            # models/learnable_fourier.py + transforms/custom_fft.py (radix-2, differentiable, no torch.fft)
            from models.learnable_fourier import LearnableFourierFilter
            self.fourier = LearnableFourierFilter(3, fourier_features, initial_bias=fourier_init_bias)
        self.fourier_bypass = False      # True -> skip the filter (ablation: how much does it contribute?)
        self.last_filtered = None        # filtered image of the last forward (for the auxiliary loss)
        self.last_mask = None
        self.pad_to = 4
        if tex_depth == 3:
            self.tex = TextureNetDeep(features)
            self.pad_to = 8
        elif tex_depth != 2:
            raise ValueError(f"tex_depth must be 2 or 3, got {tex_depth}")
        if tone_gate:
            self.gate = nn.Linear(128, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, 3.0)      # a = sigmoid(3) ~ 0.95 at init

    def forward(self, x, thumb, box, return_tone=False):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.pad_to, (-W) % self.pad_to
        fmap, g = self.enc(thumb)
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.fourier_front and not self.fourier_bypass:   # x -> per-image frequency mask -> filtered x
                if (H & (H - 1)) or (W & (W - 1)):
                    raise ValueError(f"fourier_front needs power-of-two sizes, got {H}x{W}")
                x, det = self.fourier(x.float(), return_details=True)
                self.last_filtered, self.last_mask = x, det["mask"]
            P = self.tone.params(fmap.float(), g.float())
            tone = self.tone.apply(x.float(), box.float(), *P)
            if self.tone_gate:
                a = torch.sigmoid(self.gate(g.float()))[:, :, None, None]
                tone = x.float() + a * (tone - x.float())
        xt = torch.cat([x, tone.to(x.dtype)], 1)
        xp = F.pad(xt, (0, pw, 0, ph), mode="reflect") if (ph or pw) else xt
        res = self.tex(xp[:, :3], xp[:, 3:], g)[..., :H, :W]
        out = tone + res.float()
        return (out, tone) if return_tone else out


def build_model(cfg):
    return M3Tip(cfg.features, cfg.knots, cfg.tone_gate, getattr(cfg, "tex_depth", 2),
                 getattr(cfg, "fourier_front", False), getattr(cfg, "fourier_features", 16),
                 getattr(cfg, "fourier_init_bias", -6.9))


# =============================================================================
# Data
# =============================================================================
def _read_manifest(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def cache_shards(src_root: Path, dst_root: Path, subdirs):
    """Copy shard folders to local disk (skip files already copied with the same size)."""
    t0, n = time.time(), 0
    for sd in subdirs:
        s, d = src_root / sd, dst_root / sd
        d.mkdir(parents=True, exist_ok=True)
        for f in sorted(s.iterdir()):
            g = d / f.name
            if not g.exists() or g.stat().st_size != f.stat().st_size:
                shutil.copy(f, str(g) + ".part")
                os.replace(str(g) + ".part", g)
                n += f.stat().st_size
    print(f"cache: copied {n / 1e9:.1f} GB in {time.time() - t0:.0f}s", flush=True)


def build_splits(root: Path, val_mod: int, train_limit: int, seed: int):
    test_rows = _read_manifest(root / "test" / "manifest.csv")
    test_hash = {r["tgt_dhash"] for r in test_rows}
    test_names = {r["name"] for r in test_rows}
    train, val = [], []
    stats = {"train_total": 0, "dropped_flag": 0, "dropped_leak": 0}
    for b in sorted(p for p in (root / "train").iterdir() if p.is_dir()):
        for r in _read_manifest(b / "manifest.csv"):
            stats["train_total"] += 1
            if r["flags"]:
                stats["dropped_flag"] += 1
                continue
            if r["tgt_dhash"] in test_hash or r["name"] in test_names:
                stats["dropped_leak"] += 1
                continue
            item = (f"train/{b.name}/shard_{int(r['shard']):05d}", int(r["row"]), r["name"])
            (val if zlib.crc32(r["tgt_dhash"].encode()) % val_mod == 0 else train).append(item)
    if train_limit and train_limit < len(train):
        rng = np.random.default_rng(seed)
        train = [train[i] for i in sorted(rng.choice(len(train), train_limit, replace=False))]
    test = [(f"test/shard_{int(r['shard']):05d}", int(r["row"]), r["name"]) for r in test_rows]
    stats.update(train=len(train), val=len(val), test=len(test),
                 test_flagged=sum(bool(r["flags"]) for r in test_rows))
    return train, val, test, stats


class ShardStore:
    """Lazy per-process memory maps of shard files."""

    def __init__(self, root):
        self.root, self.mm = Path(root), {}

    def get(self, shard, row):
        if shard not in self.mm:
            self.mm[shard] = (np.load(self.root / f"{shard}_src.npy", mmap_mode="r"),
                              np.load(self.root / f"{shard}_tgt.npy", mmap_mode="r"))
        s, t = self.mm[shard]
        return s[row], t[row]


def _to_t(a):
    return torch.from_numpy(np.array(a, dtype=np.uint8)).permute(2, 0, 1).float().div(255)


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, root, items, length, seed, identity_p=0.0):
        self.store, self.items, self.length, self.seed = ShardStore(root), items, length, seed
        self.identity_p = identity_p

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        shard, row, _ = self.items[int(rng.integers(len(self.items)))]
        s, t = self.store.get(shard, row)
        m = s.shape[0] - SIZE
        y0, x0 = (int(rng.integers(m + 1)), int(rng.integers(m + 1))) if m > 0 else (0, 0)
        s, t = s[y0:y0 + SIZE, x0:x0 + SIZE], t[y0:y0 + SIZE, x0:x0 + SIZE]
        if rng.random() < 0.5:
            s, t = s[:, ::-1], t[:, ::-1]
        if rng.random() < 0.5:
            s, t = s[::-1], t[::-1]
        if self.identity_p and rng.random() < self.identity_p:
            s = t                      # clean input: the model must leave it unchanged
        return _to_t(s), _to_t(t)


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, root, items):
        self.store, self.items = ShardStore(root), items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        shard, row, _ = self.items[i]
        s, t = self.store.get(shard, row)
        o = (s.shape[0] - SIZE) // 2   # train shards are 264: centre crop ~ test protocol
        return _to_t(s[o:o + SIZE, o:o + SIZE]), _to_t(t[o:o + SIZE, o:o + SIZE]), i


# =============================================================================
# Evaluation
# =============================================================================
def _forward(model, x, device):
    th = F.adaptive_avg_pool2d(x, THUMB_HW)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(x, th, full_box(x.shape[0], x.device)).float().clamp(0, 1)


@torch.inference_mode()
def evaluate(model, root, items, device, batch=64, tta=False, ssim=False, csv_path=None, workers=4):
    model.eval()
    dl = torch.utils.data.DataLoader(EvalSet(root, items), batch_size=batch, num_workers=workers)
    rows = []
    for x, y, idx in dl:
        x, y = x.to(device), y.to(device)
        if tta:
            outs = []
            for dims in ([], [-1], [-2], [-1, -2]):
                xi = x.flip(dims) if dims else x
                o = _forward(model, xi, device)
                outs.append(o.flip(dims) if dims else o)
            out = torch.stack(outs).mean(0)
        else:
            out = _forward(model, x, device)
        # metrics on 8-bit rounded images (as saved outputs would be)
        q = lambda a: (a * 255).round() / 255
        mse_o = ((q(out) - y) ** 2).mean((1, 2, 3)).clamp_min(1e-12)
        mse_i = ((x - y) ** 2).mean((1, 2, 3)).clamp_min(1e-12)
        po, pi = (-10 * torch.log10(mse_o)).cpu().numpy(), (-10 * torch.log10(mse_i)).cpu().numpy()
        so = [None] * len(po)
        if ssim:
            from skimage.metrics import structural_similarity
            oc, yc = q(out).permute(0, 2, 3, 1).cpu().numpy(), y.permute(0, 2, 3, 1).cpu().numpy()
            so = [float(structural_similarity(a, b, channel_axis=2, data_range=1.0)) for a, b in zip(oc, yc)]
        for k, i in enumerate(idx.tolist()):
            rows.append({"name": items[i][2], "psnr_in": float(pi[k]), "psnr_out": float(po[k]),
                         "dpsnr": float(po[k] - pi[k]), "ssim_out": so[k]})
    d = np.array([r["dpsnr"] for r in rows])
    summ = {"n": len(rows), "PSNR_in": float(np.mean([r["psnr_in"] for r in rows])),
            "PSNR": float(np.mean([r["psnr_out"] for r in rows])), "dPSNR": float(d.mean()),
            "dPSNR_median": float(np.median(d)), "regress_frac": float((d < -0.1).mean()),
            "worst": float(d.min())}
    pin = np.array([r["psnr_in"] for r in rows])
    hi = pin >= 25                     # nearly clean inputs (E1's worst cases)
    summ["n_in25"] = int(hi.sum())
    summ["dPSNR_in25"] = float(d[hi].mean()) if hi.any() else float("nan")
    summ["regress_in25"] = float((d[hi] < -0.1).mean()) if hi.any() else float("nan")
    if ssim:
        summ["SSIM"] = float(np.mean([r["ssim_out"] for r in rows]))
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return summ


# =============================================================================
# Train / final evaluation
# =============================================================================
def high_band(a, k=16):
    """Image minus its k x k box-blurred version: keeps periods shorter than ~2k px (moire band)."""
    low = F.interpolate(F.avg_pool2d(a, k), size=a.shape[-2:], mode="bilinear", align_corners=False)
    return a - low


@torch.inference_mode()
def fourier_stats(model, root, items, device, n=64):
    """Mean mask value and share of non-DC spectral energy the learned mask removes (val images)."""
    if not getattr(model, "fourier_front", False):
        return {}
    from transforms.custom_fft import fft2d
    model.eval()
    x = torch.stack([EvalSet(root, items)[i][0] for i in range(min(n, len(items)))]).to(device)
    _forward(model, x, device)
    m = model.last_mask.float()
    re, im = fft2d(x.float(), norm="ortho")
    e = re ** 2 + im ** 2
    e[..., 0, 0] = 0
    removed = 1 - ((m ** 2) * e).sum() / e.sum()
    return {"mask_mean": float(m.mean()), "mask_min": float(m.amin((-2, -1)).mean()),
            "energy_removed": float(removed)}


def _data_root(cfg, need_test=True):
    """Use the local cache if it is populated, else read shards straight from Drive."""
    loc = Path(cfg.local_cache)
    if loc.exists() and (loc / "test" / "manifest.csv").exists() and (loc / "train").exists():
        return loc
    return Path(cfg.data_root)


def prepare_cache(cfg):
    root = Path(cfg.data_root)
    subs = ["test"] + [f"train/{p.name}" for p in sorted((root / "train").iterdir()) if p.is_dir()]
    need = sum(f.stat().st_size for s in subs for f in (root / s).iterdir())
    free = shutil.disk_usage(Path(cfg.local_cache).parent).free
    print(f"shards {need / 1e9:.1f} GB, free local disk {free / 1e9:.1f} GB", flush=True)
    if free > need + 10e9:
        cache_shards(root, Path(cfg.local_cache), subs)
    else:
        print("not enough local disk: reading shards from Drive (slower)", flush=True)


def train(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    root = _data_root(cfg)
    tr, va, te, stats = build_splits(root, cfg.val_mod, cfg.train_limit, cfg.seed)
    print("SPLITS", json.dumps(stats), flush=True)
    if not tr or not va:
        raise RuntimeError("train/val split is empty: train shards missing (check rar_listing.json n_pairs)")
    (out / "splits.json").write_text(json.dumps({"stats": stats, "val": [v[2] for v in va]}))
    rng = np.random.default_rng(cfg.seed)
    va_eval = [va[i] for i in sorted(rng.choice(len(va), min(cfg.eval_n, len(va)), replace=False))]

    model = build_model(cfg).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    if getattr(model, "fourier_front", False) and cfg.fourier_lr_mult != 1.0:
        f_par = [p for n, p in model.named_parameters() if n.startswith("fourier.")]
        rest = [p for n, p in model.named_parameters() if not n.startswith("fourier.")]
        groups = [{"params": rest},
                  {"params": f_par, "lr": cfg.lr * cfg.fourier_lr_mult, "weight_decay": 0.0}]
    else:
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * (
        0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.iters)))) + 1e-3)
    ema = EMA(model, cfg.ema)
    start, best, history = 0, -1e9, []
    resume = str(out / "last.pt") if cfg.resume == "auto" else cfg.resume
    if resume and Path(resume).exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema.m.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, best, history = st["step"], st["best"], st["history"]
        print(f"resumed at step {start}, best val dPSNR {best:.4f}", flush=True)
    elif cfg.init_from:
        st = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(st["ema"])
        if getattr(model, "fourier_front", False):
            with torch.no_grad():
                model.fourier.frequency_cnn.output_conv.bias.fill_(cfg.fourier_init_bias)
        ema.m.load_state_dict(model.state_dict())
        print(f"warm start from {cfg.init_from} (step {st.get('step')}), Fourier bias -> "
              f"{cfg.fourier_init_bias}", flush=True)
    if start >= cfg.iters:
        print("training already finished", flush=True)
        return out

    def save(path, step):
        torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), step=step, best=best, history=history,
                        config=asdict(cfg)), str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

    ds = TrainSet(root, tr, max(1, cfg.iters - start) * cfg.batch, cfg.seed + start, cfg.identity_p)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, shuffle=False, num_workers=cfg.workers,
                                     pin_memory=device.type == "cuda", drop_last=True,
                                     persistent_workers=cfg.workers > 0)
    it = iter(dl)
    model.train()
    t0, run_loss, run_aux, run_mask = time.time(), 0.0, 0.0, 0.0
    use_aux = cfg.w_fourier > 0 and getattr(model, "fourier_front", False)
    for step in range(start, cfg.iters):
        x, y = (v.to(device, non_blocking=True) for v in next(it))
        th = F.adaptive_avg_pool2d(x, THUMB_HW)
        x, th = photometric_aug(x, th, cfg.photo_aug_p)
        box = full_box(x.shape[0], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=cfg.amp and device.type == "cuda"):
            pred, tone = model(x, th, box, return_tone=True)
        pred, tone = pred.float(), tone.float()
        loss = (charbonnier(pred, y) + cfg.w_tone * charbonnier(tone, y)
                + cfg.w_log * regional_log_mse(pred, y, cfg.log_region))
        if use_aux:
            aux = charbonnier(high_band(model.last_filtered.float()), high_band(y))
            loss = loss + cfg.w_fourier * aux
            run_aux += aux.item()
            run_mask += model.last_mask.detach().float().mean().item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        run_loss += loss.item()
        if (step + 1) % 100 == 0:
            extra = f" aux {run_aux / 100:.5f} mask {run_mask / 100:.4f}" if use_aux else ""
            print(f"step {step + 1}/{cfg.iters} loss {run_loss / 100:.5f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / 100:.3f}s/it{extra}", flush=True)
            run_loss, run_aux, run_mask, t0 = 0.0, 0.0, 0.0, time.time()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.iters:
            summ = evaluate(ema.m, root, va_eval, device, workers=min(4, cfg.workers))
            summ.update(fourier_stats(ema.m, root, va_eval, device))
            summ["step"] = step + 1
            history.append(summ)
            print("VAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}),
                  flush=True)
            with open(out / "history.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(history[-1]))
                wr.writeheader()
                wr.writerows(history)
            if summ["dPSNR"] > best:
                best = summ["dPSNR"]
                torch.save(dict(ema=ema.m.state_dict(), step=step + 1, val=summ, config=asdict(cfg)),
                           out / "best_ema.pt")
                print("  -> new best_ema.pt", flush=True)
            save(out / "last.pt", step + 1)
            model.train()
    return out


def final_eval(cfg: Config, tta=True):
    """One-shot: best_ema.pt on the full official TIP2018 test set (protocol 256)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    st = torch.load(out / "best_ema.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(st["ema"])
    root = _data_root(cfg)
    _, _, te, _ = build_splits(root, cfg.val_mod, 0, cfg.seed)
    res = {}
    for t in ([False, True] if tta else [False]):
        s = evaluate(model, root, te, device, tta=t, ssim=True, workers=min(4, cfg.workers),
                     csv_path=out / f"test_metrics{'_tta' if t else ''}.csv")
        s["step"] = st["step"]
        res["tta" if t else "plain"] = s
        print("TEST", "tta" if t else "plain", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in s.items()}), flush=True)
    (out / "test_summary.json").write_text(json.dumps(res, indent=2))
    return res


def fourier_contribution(cfg: Config, split="test"):
    """Ablation of the trained hybrid: the same best_ema.pt with the Fourier filter on vs bypassed.
    The difference is what the learnable frequency mask contributes to the final PSNR."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    st = torch.load(out / "best_ema.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg).to(device)
    model.load_state_dict(st["ema"])
    root = _data_root(cfg)
    _, va, te, _ = build_splits(root, cfg.val_mod, 0, cfg.seed)
    items = te if split == "test" else va
    res = {"step": st["step"], "split": split}
    for bypass in (False, True):
        model.fourier_bypass = bypass
        s = evaluate(model, root, items, device, workers=min(4, cfg.workers))
        res["bypass" if bypass else "with_filter"] = s
    model.fourier_bypass = False
    res.update(fourier_stats(model, root, items, device, n=256))
    res["filter_gain_dB"] = res["with_filter"]["dPSNR"] - res["bypass"]["dPSNR"]
    (out / f"fourier_ablation_{split}.json").write_text(json.dumps(res, indent=2))
    print("FOURIER", json.dumps({"with_filter": round(res["with_filter"]["dPSNR"], 4),
                                 "bypass": round(res["bypass"]["dPSNR"], 4),
                                 "filter_gain_dB": round(res["filter_gain_dB"], 4),
                                 "mask_mean": round(res["mask_mean"], 4),
                                 "energy_removed": round(res["energy_removed"], 4)}), flush=True)
    return res
