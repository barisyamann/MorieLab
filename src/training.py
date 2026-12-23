"""CNN ve hibrit modelin eğitimi (Google Colab, NVIDIA A100).

    from src.training import Config, EXPERIMENTS, prepare_cache, train
    cfg = Config(data_root="<TIP2018 shard klasörü>", out_dir="runs/cnn_e1", **EXPERIMENTS["cnn_e1"])
    prepare_cache(cfg); train(cfg)

Kayıp:  Charbonnier(çıktı, hedef) + 0.25 * Charbonnier(tone(x), hedef) + 0.05 * bölgesel log-MSE
        (+ hibrit aşama 2'de 0.1 * Charbonnier(yüksek_bant(maske sonrası x), yüksek_bant(hedef)))
AdamW, 1000 adım ısınma + kosinüs öğrenme oranı, gradyan kırpma 1.0, ağırlıkların EMA'sı (0.999).
Her eval_every adımda EMA modeli doğrulamada ölçülür; en iyisi best_ema.pt olarak kaydedilir.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cnn.model import THUMB_HW, MoireCNN, full_box
from .data import TrainSet, build_splits, cache_shards
from .hybrid.model import HybridFourierCNN


@dataclass
class Config:
    data_root: str = "/content/drive/MyDrive/MoireLab/datasets/TIP2018/p256"
    local_cache: str = "/content/tip_p256"   # shard'lar buraya kopyalanır (hızlı rastgele erişim)
    out_dir: str = "/content/drive/MyDrive/MoireLab/runs/cnn_e1"
    seed: int = 2026
    val_mod: int = 50                 # doğrulama = crc32(hedef dHash) % val_mod == 0  (~%2)
    batch: int = 32
    iters: int = 60000                # kosinüs takvimi bu adım sayısına göre kurulur
    stop_at: int = 0                  # >0: bu adımda dur (hibrit aşama 1, 150k planının 20k'sında durdu)
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup: int = 1000
    ema: float = 0.999
    # model
    features: int = 48
    knots: int = 16
    tex_depth: int = 2                # 2: TextureNet (CNN E1), 3: TextureNetDeep (hibrit)
    fourier_front: bool = False       # True: hibrit model (öğrenilebilir Fourier filtresi önde)
    fourier_features: int = 16        # maskeyi üreten küçük CNN'in genişliği
    fourier_init_bias: float = -6.9   # maske = sigmoid(-çıkış); -6.9 -> başta ~0.999, -4 -> ~0.98
    fourier_lr_mult: float = 1.0      # Fourier filtresi için öğrenme oranı çarpanı (ağırlık çürümesi yok)
    w_fourier: float = 0.0            # maske sonrası görüntünün yüksek bandı için yardımcı kayıp ağırlığı
    init_from: str = ""               # sıcak başlangıç: önceki bir koşunun best_ema.pt dosyası
    # kayıp
    w_tone: float = 0.25
    w_log: float = 0.05
    log_region: int = 32
    photo_aug_p: float = 0.3          # girdiye pozlama / beyaz dengesi / gama oynaması olasılığı
    # değerlendirme ve sistem
    eval_every: int = 2000
    eval_n: int = 2000                # her ara değerlendirmede kullanılan doğrulama çifti
    workers: int = 8
    amp: bool = True                  # bfloat16 karışık hassasiyet (yalnız CUDA)
    resume: str = "auto"              # "auto" -> out_dir/last.pt varsa kaldığı yerden devam


# Raporlanan modeller (raporun 4. ve 5. bölümleri)
EXPERIMENTS = {
    # CNN (E1): 2,8M parametre, 60k adım; en iyi checkpoint 58k -> checkpoints/cnn_e1.pt
    "cnn_e1": dict(iters=60000, eval_every=2000),
    # Hibrit aşama 1 (raporda E2b): 150k adım planlandı, Colab oturumu 20k'da bitti
    "hybrid_stage1": dict(tex_depth=3, features=56, fourier_front=True, iters=150000, stop_at=20000,
                          eval_every=5000),
    # Hibrit aşama 2 (raporda E4, final): aşama 1'in ağırlıklarından 100k adım daha;
    # maske denetimli: yardımcı kayıp, 5 kat öğrenme oranı, doygun olmayan başlangıç
    "hybrid_e4": dict(tex_depth=3, features=56, fourier_front=True, iters=100000, eval_every=5000,
                      fourier_init_bias=-4.0, fourier_lr_mult=5.0, w_fourier=0.1),
}


def build_model(cfg):
    if cfg.fourier_front:
        return HybridFourierCNN(cfg.features, cfg.knots, cfg.tex_depth, cfg.fourier_features,
                                cfg.fourier_init_bias)
    return MoireCNN(cfg.features, cfg.knots, cfg.tex_depth)


def config_from_checkpoint(d: dict) -> Config:
    """Checkpoint'teki ayar sözlüğünden Config (eski deneylere ait bilinmeyen alanlar atlanır)."""
    known = set(Config.__dataclass_fields__)
    return Config(**{k: v for k, v in d.items() if k in known})


# ----------------------------------------------------------------------------- kayıplar
def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps * eps).mean()


def regional_log_mse(pred, target, region=32):
    """Bölge başına MSE'nin logaritması: görüntü başına PSNR ortalamasının türevlenebilir vekili."""
    e = (pred.clamp(0, 1) - target).pow(2).mean(1, keepdim=True)
    return torch.log(F.avg_pool2d(e, region) + 1e-5).mean()


def high_band(a, k=16):
    """Görüntü eksi k x k kutu bulanıklaştırılmış hâli: ~2k pikselden kısa periyotlar (moiré bandı)."""
    low = F.interpolate(F.avg_pool2d(a, k), size=a.shape[-2:], mode="bilinear", align_corners=False)
    return a - low


def photometric_aug(x, th, p):
    """Yalnız girdiye pozlama / beyaz dengesi / gama oynaması (kırpma ve küçük görüntüye aynı)."""
    B, dev = x.shape[0], x.device
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    ev = 2 ** ((torch.rand(B, 1, 1, 1, device=dev) * 0.8 - 0.4) * on)
    wb = 1 + (torch.rand(B, 3, 1, 1, device=dev) * 0.16 - 0.08) * on
    gm = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.3 - 0.15) * on
    f = lambda a: (a.clamp_min(1e-6) ** gm * ev * wb).clamp(0, 1)
    return f(x), f(th)


class EMA:
    """Ağırlıkların üstel hareketli ortalaması; değerlendirme ve teslim edilen model bu kopyadır."""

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


# ----------------------------------------------------------------------------- veri
def data_root(cfg):
    """Yerel kopya hazırsa onu, değilse doğrudan Drive'ı kullan."""
    loc = Path(cfg.local_cache)
    if (loc / "test" / "manifest.csv").exists() and (loc / "train").exists():
        return loc
    return Path(cfg.data_root)


def prepare_cache(cfg):
    root = Path(cfg.data_root)
    subs = ["test"] + [f"train/{p.name}" for p in sorted((root / "train").iterdir()) if p.is_dir()]
    need = sum(f.stat().st_size for s in subs for f in (root / s).iterdir())
    free = shutil.disk_usage(Path(cfg.local_cache).parent).free
    print(f"shard'lar {need / 1e9:.1f} GB, yerel boş alan {free / 1e9:.1f} GB", flush=True)
    if free > need + 10e9:
        cache_shards(root, Path(cfg.local_cache), subs)
    else:
        print("yerel disk yetersiz: shard'lar Drive'dan okunacak (daha yavaş)", flush=True)


# ----------------------------------------------------------------------------- eğitim
def train(cfg: Config):
    from .evaluation import evaluate, fourier_stats

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    root = data_root(cfg)
    tr, va, _, stats = build_splits(root, cfg.val_mod)
    print("SPLITS", json.dumps(stats), flush=True)
    if not tr or not va:
        raise RuntimeError("eğitim/doğrulama listesi boş: eğitim shard'ları eksik")
    (out / "splits.json").write_text(json.dumps({"stats": stats, "val": [v[2] for v in va]}))
    rng = np.random.default_rng(cfg.seed)
    va_eval = [va[i] for i in sorted(rng.choice(len(va), min(cfg.eval_n, len(va)), replace=False))]

    model = build_model(cfg).to(device)
    hybrid = isinstance(model, HybridFourierCNN)
    print("parametre:", sum(p.numel() for p in model.parameters()), flush=True)
    if hybrid and cfg.fourier_lr_mult != 1.0:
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
        print(f"{start}. adımdan devam, en iyi doğrulama ΔPSNR {best:.4f}", flush=True)
    elif cfg.init_from:
        st = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(st["ema"])
        if hybrid:   # maske yeniden eğitilebilir bir noktadan başlasın
            with torch.no_grad():
                model.fourier.frequency_cnn.output_conv.bias.fill_(cfg.fourier_init_bias)
        ema.m.load_state_dict(model.state_dict())
        print(f"sıcak başlangıç: {cfg.init_from} ({st.get('step')}. adım)", flush=True)
    end = min(cfg.iters, cfg.stop_at) if cfg.stop_at else cfg.iters
    if start >= end:
        print("eğitim zaten bitmiş", flush=True)
        return out

    def save(path, step):
        torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), step=step, best=best, history=history,
                        config=asdict(cfg)), str(path) + ".tmp")
        Path(str(path) + ".tmp").replace(path)

    ds = TrainSet(root, tr, max(1, cfg.iters - start) * cfg.batch, cfg.seed + start)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, shuffle=False, num_workers=cfg.workers,
                                     pin_memory=device.type == "cuda", drop_last=True,
                                     persistent_workers=cfg.workers > 0)
    it = iter(dl)
    model.train()
    t0, run_loss, run_aux, run_mask = time.time(), 0.0, 0.0, 0.0
    use_aux = cfg.w_fourier > 0 and hybrid
    for step in range(start, end):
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
        if (step + 1) % cfg.eval_every == 0 or step + 1 == end:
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
                print("  -> yeni best_ema.pt", flush=True)
            save(out / "last.pt", step + 1)
            model.train()
    return out
