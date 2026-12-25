"""MoireLab M3 Final: full-frame-context tone head + multi-scale texture CNN.

Self-contained training / full-frame evaluation script (Colab A100 or local CPU smoke test).

Design (from the FHDMi error budget, outputs/msf_crmd/tone_curve/report.md):
  * Most of the PSNR gap is per-shot tone / white balance / exposure, which varies
    spatially (vignetting). Oracle ceilings on the 61 validation frames:
    offset +3.5, diagonal gain+offset +4.5, 3x3 colour +5.0, tone curve +6.0,
    gain+offset per 512 region +6.5 dB.
  * The tone head therefore ALWAYS sees a thumbnail of the WHOLE frame, even when
    training on crops, and predicts: 3x3 colour matrix + bias, a monotone 16-knot
    per-channel curve, and a coarse spatial gain/offset grid that is sampled at
    the crop position.
  * A multi-scale texture CNN (FiLM-conditioned on the global context) predicts
    the remaining residual (moire, local detail).
  * Photometric augmentation is applied to the INPUT only, so the tone head is
    trained to undo exposure / white balance / gamma errors blindly.

Protocol: checkpoint selection on an inner hold-out of the train split
(never on data/real_full/validation). The validation split is evaluated once, full frame.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

THUMB_HW = (144, 256)


# =============================================================================
# Config
# =============================================================================
@dataclass
class Config:
    data_root: str = "/content/MoireLab/data/real_full"
    out_dir: str = "/content/drive/MyDrive/MoireLab/runs/M3F"
    seed: int = 2026
    inner_val: int = 40            # train images held out for checkpoint selection
    crop: int = 512
    batch: int = 8
    iters: int = 40000
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup: int = 1000
    ema: float = 0.999
    features: int = 48
    knots: int = 16
    w_tone: float = 0.25           # auxiliary loss on tone-only output
    w_log: float = 0.05            # regional log-MSE (mean-PSNR proxy)
    photo_aug_p: float = 0.5
    use_thumb: bool = True         # ablation: False -> tone head sees only the crop
    eval_every: int = 2000
    workers: int = 4
    amp: bool = True
    eval_limit: int = 0            # >0 only for smoke tests
    tta: bool = True               # flips at final evaluation
    resume: str = ""


# =============================================================================
# Data
# =============================================================================
def _load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def make_thumb(img_u8: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(img_u8).permute(2, 0, 1).float().div(255).unsqueeze(0)
    return F.adaptive_avg_pool2d(t, THUMB_HW)[0]


def list_pairs(root: Path, split: str):
    cs = sorted((root / split / "corrupted").glob("*.png"))
    ts = sorted((root / split / "clean").glob("*.png"))
    assert [c.name for c in cs] == [t.name for t in ts], f"pair mismatch in {split}"
    return [(c.name, c, t) for c, t in zip(cs, ts)]


def split_train(root: Path, inner_val: int, seed: int):
    pairs = list_pairs(root, "train")
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(len(pairs), size=inner_val, replace=False).tolist()) if inner_val else set()
    tr = [p for i, p in enumerate(pairs) if i not in hold]
    iv = [p for i, p in enumerate(pairs) if i in hold]
    return tr, iv


class CropDataset(torch.utils.data.Dataset):
    """Random crops from preloaded full frames, with the full-frame thumbnail and crop box."""

    def __init__(self, pairs, crop, length, seed):
        t0 = time.time()
        self.x = [_load(c) for _, c, _ in pairs]
        self.y = [_load(t) for _, _, t in pairs]
        self.th = [make_thumb(x) for x in self.x]
        self.crop, self.length, self.seed = crop, length, seed
        print(f"loaded {len(pairs)} train pairs in {time.time() - t0:.1f}s", flush=True)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        k = int(rng.integers(len(self.x)))
        x, y, th = self.x[k], self.y[k], self.th[k]
        H, W = x.shape[:2]
        c = self.crop
        y0, x0 = int(rng.integers(H - c + 1)), int(rng.integers(W - c + 1))
        xc, yc = x[y0:y0 + c, x0:x0 + c], y[y0:y0 + c, x0:x0 + c]
        box = [x0 / W, y0 / H, c / W, c / H]
        th = th.clone()
        if rng.random() < 0.5:  # horizontal flip of the whole frame
            xc, yc, th = xc[:, ::-1], yc[:, ::-1], th.flip(-1)
            box[0] = 1 - box[0] - box[2]
        if rng.random() < 0.5:  # vertical flip of the whole frame
            xc, yc, th = xc[::-1], yc[::-1], th.flip(-2)
            box[1] = 1 - box[1] - box[3]
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div(255)
        return to_t(xc), to_t(yc), th, torch.tensor(box, dtype=torch.float32)


def photometric_aug(x, th, p, gen=None):
    """Input-only exposure / white balance / gamma jitter (same params for crop and thumbnail)."""
    B = x.shape[0]
    dev = x.device
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    ev = 2 ** ((torch.rand(B, 1, 1, 1, device=dev) * 0.8 - 0.4) * on)
    wb = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 0.16 - 0.08) * on
    gm = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.3 - 0.15) * on
    f = lambda a: (a.clamp_min(1e-6) ** gm * ev * wb).clamp(0, 1)
    return f(x), f(th)


# =============================================================================
# Model
# =============================================================================
class ResBlock(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(x)))


class ThumbEncoder(nn.Module):
    def __init__(self, g=128):
        super().__init__()
        chs = [3, 32, 64, 96, 128]
        layers = []
        for a, b in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GELU(), ResBlock(b)]
        self.net = nn.Sequential(*layers)               # 144x256 -> 9x16
        self.mlp = nn.Sequential(nn.Linear(128 + 6, g), nn.GELU(), nn.Linear(g, g))

    def forward(self, th):
        fmap = self.net(th)
        stats = torch.cat([th.mean((-2, -1)), th.std((-2, -1))], 1)
        g = self.mlp(torch.cat([fmap.mean((-2, -1)), stats], 1))
        return fmap, g


class ToneHead(nn.Module):
    """3x3 colour + bias -> monotone per-channel curve -> spatial gain/offset grid."""

    def __init__(self, g=128, K=16):
        super().__init__()
        self.K = K
        self.mat = nn.Linear(g, 12)
        self.curve = nn.Linear(g, 3 * K)
        self.grid = nn.Conv2d(128, 6, 3, padding=1)
        for m in (self.mat, self.curve, self.grid):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def params(self, fmap, g):
        B = g.shape[0]
        mb = self.mat(g).view(B, 3, 4)
        M = torch.eye(3, device=g.device).unsqueeze(0) + 0.5 * torch.tanh(mb[:, :, :3])
        b = 0.3 * torch.tanh(mb[:, :, 3])
        raw = self.curve(g).view(B, 3, self.K)
        inc = torch.exp(raw[:, :, 1:].clamp(-4, 3)) / (self.K - 1)
        c0 = 0.2 * torch.tanh(raw[:, :, :1])
        knots = torch.cat([c0, c0 + inc.cumsum(-1)], -1)          # identity at init
        grid = self.grid(fmap)
        return M, b, knots, 0.5 * torch.tanh(grid[:, :3]), 0.2 * torch.tanh(grid[:, 3:])

    def apply(self, x, box, M, b, knots, gain, off):
        B, _, H, W = x.shape
        z = torch.einsum("bij,bjhw->bihw", M, x) + b[:, :, None, None]
        pos = z.clamp(0, 1) * (self.K - 1)
        i = pos.floor().clamp(0, self.K - 2)
        t = pos - i
        il = i.long().view(B, 3, -1)
        lo = torch.gather(knots, 2, il).view(B, 3, H, W)
        hi = torch.gather(knots, 2, il + 1).view(B, 3, H, W)
        curve = lo + t * (hi - lo)
        # slope continuation outside [0,1] keeps gradients for over/under-shoot
        curve = curve + torch.where(z < 0, z, torch.zeros_like(z)) + torch.where(z > 1, z - 1, torch.zeros_like(z))
        # sample the full-frame grid at this crop's pixel centres
        ys = (torch.arange(H, device=x.device) + 0.5) / H
        xs = (torch.arange(W, device=x.device) + 0.5) / W
        gx = (box[:, 0, None] + box[:, 2, None] * xs[None]) * 2 - 1      # B,W
        gy = (box[:, 1, None] + box[:, 3, None] * ys[None]) * 2 - 1      # B,H
        coords = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)
        go = F.grid_sample(torch.cat([gain, off], 1), coords, mode="bilinear",
                           padding_mode="border", align_corners=False)
        return curve * (1 + go[:, :3]) + go[:, 3:]


class TextureNet(nn.Module):
    def __init__(self, f=48, g=128):
        super().__init__()
        self.stem = nn.Conv2d(6, f, 3, padding=1)
        self.e1 = nn.Sequential(ResBlock(f), ResBlock(f))
        self.d1 = nn.Conv2d(f, 2 * f, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(ResBlock(2 * f), ResBlock(2 * f, 2))
        self.d2 = nn.Conv2d(2 * f, 2 * f, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[ResBlock(2 * f, d) for d in (1, 2, 4, 8, 1, 2)])
        self.film = nn.Linear(g, 4 * f)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.u2 = nn.Conv2d(4 * f, 2 * f, 3, padding=1)
        self.r2 = ResBlock(2 * f)
        self.u1 = nn.Conv2d(3 * f, f, 3, padding=1)
        self.r1 = ResBlock(f)
        self.out = nn.Conv2d(f, 3, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, tone, g):
        s1 = self.e1(F.gelu(self.stem(torch.cat([x, tone], 1))))
        s2 = self.e2(F.gelu(self.d1(s1)))
        m = self.mid(F.gelu(self.d2(s2)))
        sc, sh = self.film(g).chunk(2, 1)
        m = m * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        u = F.interpolate(m, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.r2(F.gelu(self.u2(torch.cat([u, s2], 1))))
        u = F.interpolate(u, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.r1(F.gelu(self.u1(torch.cat([u, s1], 1))))
        return self.out(u)


class M3Final(nn.Module):
    def __init__(self, features=48, knots=16):
        super().__init__()
        self.enc = ThumbEncoder()
        self.tone = ToneHead(K=knots)
        self.tex = TextureNet(features)

    def forward(self, x, thumb, box, return_tone=False):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        fmap, g = self.enc(thumb)
        with torch.autocast(device_type=x.device.type, enabled=False):
            P = self.tone.params(fmap.float(), g.float())
            tone = self.tone.apply(x.float(), box.float(), *P)
        xp = F.pad(torch.cat([x, tone], 1), (0, pw, 0, ph), mode="reflect") if (ph or pw) else torch.cat([x, tone], 1)
        res = self.tex(xp[:, :3], xp[:, 3:], g)[..., :H, :W]
        out = tone + res.float()
        return (out, tone) if return_tone else out


def full_box(B, device):
    return torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device).expand(B, 4)


# =============================================================================
# Loss
# =============================================================================
def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps * eps).mean()


def regional_log_mse(pred, target, region=64):
    e = (pred.clamp(0, 1) - target).pow(2).mean(1, keepdim=True)
    return torch.log(F.avg_pool2d(e, region) + 1e-5).mean()


# =============================================================================
# Evaluation (full frame, same metric definitions as outputs/msf_crmd/tone_curve)
# =============================================================================
def _psnr(a, b):
    return float(10 * np.log10(1.0 / max(((a - b) ** 2).mean(), 1e-12)))


def _tone_norm_psnr(out, ref, sub=2):
    o = out[::sub, ::sub].reshape(-1, 3)
    r = ref[::sub, ::sub].reshape(-1, 3)
    C, *_ = np.linalg.lstsq(np.c_[o, np.ones(len(o))], r, rcond=None)
    full = np.clip(np.c_[out.reshape(-1, 3), np.ones(out.shape[0] * out.shape[1])] @ C, 0, 1)
    return _psnr(full.reshape(out.shape), ref)


def _ssim_y(a, b):
    from skimage.metrics import structural_similarity
    w = np.array([0.299, 0.587, 0.114])
    return float(structural_similarity(a @ w, b @ w, data_range=1.0, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))


@torch.inference_mode()
def model_predict_fn(model, device, tta=False, return_tone=False):
    """Wrap M3Final as predict(x[1,3,H,W]) -> out (and tone) for evaluate_fullframe."""
    model.eval()

    def run(x):
        th = F.adaptive_avg_pool2d(x, THUMB_HW)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model(x, th, full_box(x.shape[0], x.device), return_tone=True)

    def predict(x):
        if not tta:
            return run(x) if return_tone else run(x)[0]
        outs, tones = [], []
        for fh in (False, True):
            for fv in (False, True):
                dims = [d for d, f in ((-1, fh), (-2, fv)) if f]
                xi = x.flip(dims) if dims else x
                o, t = run(xi)
                outs.append(o.flip(dims) if dims else o)
                tones.append(t.flip(dims) if dims else t)
        o, t = torch.stack(outs).mean(0), torch.stack(tones).mean(0)
        return (o, t) if return_tone else o

    return predict


@torch.inference_mode()
def evaluate_fullframe(predict, pairs, device, label="model", limit=0, with_tone=False, csv_path=None):
    """predict(x: [1,3,H,W] in [0,1] on device) -> output tensor (or (out, tone) if with_tone)."""
    rows = []
    for n, (name, c, t) in enumerate(pairs[:limit] if limit else pairs):
        x8, y8 = _load(c), _load(t)
        x = torch.from_numpy(x8).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        res = predict(x)
        out, tone = (res if with_tone else (res, None))
        o = out[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
        xi, yi = x8.astype(np.float64) / 255, y8.astype(np.float64) / 255
        r = dict(Image=name, Method=label, InputPSNR=_psnr(xi, yi), PSNR=_psnr(o, yi), SSIM_Y=_ssim_y(o, yi),
                 InputSSIM_Y=_ssim_y(xi, yi), ToneNormPSNR=_tone_norm_psnr(o, yi),
                 InputToneNormPSNR=_tone_norm_psnr(xi, yi))
        if tone is not None:
            tn = tone[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
            r["TonePSNR"] = _psnr(tn, yi)
        r["dPSNR"] = r["PSNR"] - r["InputPSNR"]
        rows.append(r)
    d = np.array([r["dPSNR"] for r in rows])
    summ = dict(Method=label, N=len(rows), PSNR=float(np.mean([r["PSNR"] for r in rows])), dPSNR=float(d.mean()),
                dPSNR_median=float(np.median(d)), Regress_lt_m0p1=float((d < -0.1).mean()),
                worst_dPSNR=float(d.min()),
                SSIM_Y=float(np.mean([r["SSIM_Y"] for r in rows])),
                dSSIM_Y=float(np.mean([r["SSIM_Y"] - r["InputSSIM_Y"] for r in rows])),
                dToneNormPSNR=float(np.mean([r["ToneNormPSNR"] - r["InputToneNormPSNR"] for r in rows])))
    if with_tone:
        summ["dPSNR_tone_only"] = float(np.mean([r["TonePSNR"] - r["InputPSNR"] for r in rows]))
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return summ, rows


# =============================================================================
# Training
# =============================================================================
class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                e.copy_(p)


def train(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    root = Path(cfg.data_root)
    tr, iv = split_train(root, cfg.inner_val, cfg.seed)
    (out / "inner_val_images.json").write_text(json.dumps([n for n, _, _ in iv]))
    model = M3Final(cfg.features, cfg.knots).to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * (
        0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.iters)))) + 1e-3)
    ema = EMA(model, cfg.ema)
    start, best, history = 0, -1e9, []
    if cfg.resume:
        st = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema.m.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, best, history = st["step"], st["best"], st["history"]
        print(f"resumed at step {start}, best inner-val dPSNR {best:.4f}", flush=True)

    def save(path, step):
        torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), step=step, best=best, history=history,
                        config=asdict(cfg)), path)

    # crop stream: a fresh, deterministic stream for the remaining steps (also after resume)
    ds = CropDataset(tr, cfg.crop, max(1, cfg.iters - start) * cfg.batch, cfg.seed + start)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, shuffle=False, num_workers=cfg.workers,
                                     pin_memory=device.type == "cuda", drop_last=True)
    it = iter(dl)
    model.train()
    t0, run_loss = time.time(), 0.0
    for step in range(start, cfg.iters):
        x, y, th, box = (v.to(device, non_blocking=True) for v in next(it))
        if not cfg.use_thumb:
            th = F.adaptive_avg_pool2d(x, THUMB_HW)
            box = full_box(x.shape[0], device)
        x, th = photometric_aug(x, th, cfg.photo_aug_p)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
            pred, tone = model(x, th, box, return_tone=True)
        pred, tone = pred.float(), tone.float()
        loss = charbonnier(pred, y) + cfg.w_tone * charbonnier(tone, y) + cfg.w_log * regional_log_mse(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        run_loss += loss.item()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}/{cfg.iters} loss {run_loss / 100:.5f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / 100:.3f}s/it", flush=True)
            run_loss, t0 = 0.0, time.time()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.iters:
            summ, _ = evaluate_fullframe(model_predict_fn(ema.m, device, return_tone=True), iv, device,
                                         "inner_val", limit=cfg.eval_limit, with_tone=True)
            summ["step"] = step + 1
            history.append(summ)
            print("INNER-VAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}),
                  flush=True)
            with open(out / "history.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(history[-1]))
                wr.writeheader()
                wr.writerows(history)
            if summ["dPSNR"] > best:
                best = summ["dPSNR"]
                torch.save(dict(ema=ema.m.state_dict(), step=step + 1, inner_val=summ, config=asdict(cfg)),
                           out / "best_ema.pt")
                print("  -> new best_ema.pt", flush=True)
            save(out / "last.pt", step + 1)
            model.train()
    return out


def final_eval(cfg: Config, ckpt: str | None = None):
    """One-shot evaluation of best_ema.pt on data/real_full/validation (61 full frames)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    st = torch.load(ckpt or out / "best_ema.pt", map_location="cpu", weights_only=False)
    model = M3Final(cfg.features, cfg.knots).to(device)
    model.load_state_dict(st["ema"])
    pairs = list_pairs(Path(cfg.data_root), "validation")
    summ, _ = evaluate_fullframe(model_predict_fn(model, device, tta=cfg.tta, return_tone=True), pairs, device,
                                 f"M3Final_step{st['step']}{'_tta' if cfg.tta else ''}", limit=cfg.eval_limit,
                                 with_tone=True, csv_path=out / "final_validation_metrics.csv")
    (out / "final_validation_summary.json").write_text(json.dumps(summ, indent=2))
    return summ
