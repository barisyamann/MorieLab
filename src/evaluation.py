"""Değerlendirme: üç yöntem de aynı metrik koduyla ölçülür.

  * PSNR: görüntü başına, 8 bitlik çıktı üzerinde (kaydedilmiş PNG ile aynı); ΔPSNR = çıktı - girdi
  * SSIM: scikit-image, renkli, data_range=1
  * Bant metriği: hata (çıktı - hedef) YCbCr'ye çevrilir ve spektrumu 0,02 devir/pikselde ikiye bölünür.
        alçak bant  (< 0,02, DC dahil): pozlama / beyaz dengesi / vinyet -> "ton"
        yüksek bant (>= 0,02):           moiré deseni, doku, hizalama    -> "moiré"
    Sonuç: her bantta giderilen hata enerjisinin yüzdesi.
  * Kenar metrikleri (parlaklık): GMSD, gradyan enerji oranı (GER), kenar F1.

    from src.evaluation import test_model, score_classical
    test_model("checkpoints/hybrid_e4.pt", "<TIP2018 shard klasörü>", "results/hybrid_e4")
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, convolve

from .data import EvalSet, ShardStore, test_items
from .hybrid.model import HybridFourierCNN

LOW_CUTOFF = 0.02                       # devir/piksel: ton | moiré sınırı
_YCC = np.array([[0.299, 0.587, 0.114],  # BT.601 RGB -> YCbCr (ofsetsiz)
                 [-0.168736, -0.331264, 0.5],
                 [0.5, -0.418688, -0.081312]])


# ----------------------------------------------------------------------------- tek görüntü
def psnr(a, b):
    """uint8 görüntüler -> dB."""
    mse = float((((a.astype(np.float64) - b.astype(np.float64)) / 255.0) ** 2).mean())
    return -10 * np.log10(max(mse, 1e-12))


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a.astype(np.float32) / 255, b.astype(np.float32) / 255,
                                       channel_axis=2, data_range=1.0))


@torch.inference_mode()
def predict(model, x, tta=False):
    """x: [B,3,H,W] in [0,1] -> çıktı. tta=True: 4 çevirmenin (yok, yatay, dikey, ikisi) ortalaması."""
    model.eval()
    use_bf16 = x.device.type == "cuda"

    def run(a):
        with torch.autocast(device_type=a.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            return model(a).float().clamp(0, 1)

    if not tta:
        return run(x)
    outs = []
    for dims in ([], [-1], [-2], [-1, -2]):
        o = run(x.flip(dims) if dims else x)
        outs.append(o.flip(dims) if dims else o)
    return torch.stack(outs).mean(0)


# ----------------------------------------------------------------------------- bant metriği
class BandMeter:
    """Hata enerjisini (giriş ve çıkış için) ton / moiré bantlarında, Y ve CbCr ayrı biriktirir."""

    def __init__(self, size=256, lo=LOW_CUTOFF, device="cpu"):
        f = torch.fft.fftfreq(size, device=device)
        self.low = (torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) < lo).float()
        self.M = torch.tensor(_YCC, dtype=torch.float32, device=device)
        self.lo = lo
        self.acc = {f"{t}_{b}_{c}": 0.0 for t in ("in", "out") for b in ("low", "high") for c in ("y", "c")}
        self.med_low, self.med_high = [], []

    def _split(self, err):
        P = torch.fft.fft2(torch.einsum("ij,bjhw->bihw", self.M, err)).abs() ** 2   # B,3,H,W
        return (P * self.low).sum((-2, -1)), (P * (1 - self.low)).sum((-2, -1))      # B,3 ve B,3

    def add(self, x, out, y):
        """x, out, y: [B,3,H,W] in [0,1] (out 8 bite yuvarlanmış)."""
        e = {}
        for tag, img in (("in", x), ("out", out)):
            pl, ph = self._split(img - y)
            e[tag] = (pl, ph)
            self.acc[f"{tag}_low_y"] += float(pl[:, 0].sum())
            self.acc[f"{tag}_high_y"] += float(ph[:, 0].sum())
            self.acc[f"{tag}_low_c"] += float(pl[:, 1:].sum())
            self.acc[f"{tag}_high_c"] += float(ph[:, 1:].sum())
        il, ih = e["in"][0].sum(1), e["in"][1].sum(1)
        ol, oh = e["out"][0].sum(1), e["out"][1].sum(1)
        self.med_low += (1 - ol / il.clamp_min(1e-12)).tolist()
        self.med_high += (1 - oh / ih.clamp_min(1e-12)).tolist()

    def summary(self):
        a = self.acc
        red = lambda i, o: round(100 * (1 - o / max(i, 1e-12)), 2)
        return {
            "n": len(self.med_low), "lo_cyc_per_px": self.lo,
            "share_of_input_error_low_pct": round(100 * (a["in_low_y"] + a["in_low_c"]) /
                                                  sum(v for k, v in a.items() if k.startswith("in_")), 2),
            "tone_reduction_pct": red(a["in_low_y"] + a["in_low_c"], a["out_low_y"] + a["out_low_c"]),
            "moire_reduction_pct": red(a["in_high_y"] + a["in_high_c"], a["out_high_y"] + a["out_high_c"]),
            "moire_reduction_luma_pct": red(a["in_high_y"], a["out_high_y"]),
            "moire_reduction_chroma_pct": red(a["in_high_c"], a["out_high_c"]),
            "tone_reduction_median_pct": round(100 * float(np.median(self.med_low)), 2),
            "moire_reduction_median_pct": round(100 * float(np.median(self.med_high)), 2),
        }


def summarize(rows):
    """Görüntü satırlarından özet: ortalama PSNR, ΔPSNR, kötüleşen görüntü oranı, temize yakın girdiler."""
    d = np.array([r["dpsnr"] for r in rows])
    pin = np.array([r["psnr_in"] for r in rows])
    hi = pin >= 25                     # neredeyse temiz girdiler: model bunları bozmamalı
    s = {"n": len(rows), "PSNR_in": float(pin.mean()),
         "PSNR": float(np.mean([r["psnr_out"] for r in rows])), "dPSNR": float(d.mean()),
         "dPSNR_median": float(np.median(d)), "regress_frac": float((d < -0.1).mean()),
         "worst": float(d.min()), "n_in25": int(hi.sum()),
         "dPSNR_in25": float(d[hi].mean()) if hi.any() else float("nan"),
         "regress_in25": float((d[hi] < -0.1).mean()) if hi.any() else float("nan")}
    if rows and rows[0].get("ssim_out") is not None:
        s["SSIM"] = float(np.mean([r["ssim_out"] for r in rows]))
    return s


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- CNN / hibrit
@torch.inference_mode()
def evaluate(model, root, items, device, batch=64, tta=False, with_ssim=False, band=None,
             csv_path=None, workers=4):
    """Modeli bir çift listesi üzerinde ölçer. band: BandMeter verilirse bant hatası da biriktirilir."""
    model.eval()
    dl = torch.utils.data.DataLoader(EvalSet(root, items), batch_size=batch, num_workers=workers)
    q = lambda a: (a * 255).round() / 255          # 8 bitlik çıktı
    rows = []
    for x, y, idx in dl:
        x, y = x.to(device), y.to(device)
        out = q(predict(model, x, tta))
        po = (-10 * torch.log10(((out - y) ** 2).mean((1, 2, 3)).clamp_min(1e-12))).cpu().numpy()
        pi = (-10 * torch.log10(((x - y) ** 2).mean((1, 2, 3)).clamp_min(1e-12))).cpu().numpy()
        so = [None] * len(po)
        if with_ssim:
            from skimage.metrics import structural_similarity
            oc, yc = out.permute(0, 2, 3, 1).cpu().numpy(), y.permute(0, 2, 3, 1).cpu().numpy()
            so = [float(structural_similarity(a, b, channel_axis=2, data_range=1.0)) for a, b in zip(oc, yc)]
        if band is not None:
            band.add(x, out, y)
        for k, i in enumerate(idx.tolist()):
            rows.append({"name": items[i][2], "psnr_in": float(pi[k]), "psnr_out": float(po[k]),
                         "dpsnr": float(po[k] - pi[k]), "ssim_out": so[k]})
    if csv_path:
        _write_csv(csv_path, rows)
    return summarize(rows)


@torch.inference_mode()
def fourier_stats(model, root, items, device, n=64):
    """Hibrit model: öğrenilen maskenin ortalaması, en küçük değeri ve kaldırdığı (DC dışı) enerji payı."""
    if not isinstance(model, HybridFourierCNN):
        return {}
    from .hybrid.custom_fft import fft2d
    model.eval()
    x = torch.stack([EvalSet(root, items)[i][0] for i in range(min(n, len(items)))]).to(device)
    predict(model, x)
    m = model.last_mask.float()
    re, im = fft2d(x.float(), norm="ortho")
    e = re ** 2 + im ** 2
    e[..., 0, 0] = 0
    removed = 1 - ((m ** 2) * e).sum() / e.sum()
    return {"mask_mean": float(m.mean()), "mask_min": float(m.amin((-2, -1)).mean()),
            "energy_removed": float(removed)}


def test_model(ckpt, root, out_dir, tta=True, workers=4, limit=0):
    """Resmî TIP2018 test seti (11.851 çift): PSNR/SSIM (düz ve TTA), bant metriği, hibritse
    Fourier ablasyonu (aynı model, filtre açık / devre dışı). Sonuçlar out_dir'e JSON/CSV olarak yazılır."""
    from .inference import load_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, step = load_model(ckpt, device)
    items = test_items(root)
    if limit:
        items = items[:limit]
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for t in ([False, True] if tta else [False]):
        band = BandMeter(device=device) if not t else None
        s = evaluate(model, root, items, device, tta=t, with_ssim=True, band=band, workers=workers,
                     csv_path=out / f"test_metrics{'_tta' if t else ''}.csv")
        s["step"] = step
        res["tta" if t else "plain"] = s
        print("TEST", "tta" if t else "plain", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in s.items()}), flush=True)
        if band is not None:
            b = band.summary()
            (out / "band_test.json").write_text(json.dumps(b, indent=2))
            print("BAND", json.dumps(b), flush=True)
    (out / "test_summary.json").write_text(json.dumps(res, indent=2))
    if isinstance(model, HybridFourierCNN):
        res["fourier_ablation"] = fourier_ablation(model, root, items, device, out, workers)
    return res


def fourier_ablation(model, root, items, device, out=None, workers=4):
    """Eğitilmiş hibrit modelde filtre açık / devre dışı: aradaki fark maskenin PSNR katkısıdır."""
    res = {}
    for bypass in (False, True):
        model.fourier_bypass = bypass
        res["bypass" if bypass else "with_filter"] = evaluate(model, root, items, device, workers=workers)
    model.fourier_bypass = False
    res.update(fourier_stats(model, root, items, device, n=256))
    res["filter_gain_dB"] = res["with_filter"]["dPSNR"] - res["bypass"]["dPSNR"]
    if out is not None:
        (Path(out) / "fourier_ablation_test.json").write_text(json.dumps(res, indent=2))
    print("FOURIER", json.dumps({"with_filter": round(res["with_filter"]["dPSNR"], 4),
                                 "bypass": round(res["bypass"]["dPSNR"], 4),
                                 "filter_gain_dB": round(res["filter_gain_dB"], 6),
                                 "mask_mean": round(res["mask_mean"], 4),
                                 "energy_removed": round(res["energy_removed"], 6)}), flush=True)
    return res


# ----------------------------------------------------------------------------- klasik (MATLAB çıktıları)
def export_test_pngs(root, png_dir):
    """Test girdilerini <ad>.png olarak yazar; MATLAB'daki run_msf_crmd_tip2018 bunları okur."""
    root, png_dir = Path(root), Path(png_dir)
    png_dir.mkdir(parents=True, exist_ok=True)
    store, n = ShardStore(root), 0
    for shard, row, name in test_items(root):
        p = png_dir / f"{name}.png"
        if not p.exists():
            Image.fromarray(np.asarray(store.get(shard, row)[0])).save(p)
            n += 1
    print(f"{n} PNG yazıldı: {png_dir}", flush=True)


def score_classical(root, results_root, mode, subset=None):
    """MATLAB çıktılarını (<results_root>/<mode>/<ad>.png) CNN'lerle aynı metriklerle puanlar.
    subset: yalnız bu klasördeki adlar puanlanır (raporda test setinin her 10. görüntüsü)."""
    root, res_root = Path(root), Path(results_root)
    store = ShardStore(root)
    only = {f[:-4] for f in os.listdir(subset)} if subset else None
    band, rows, missing = BandMeter(), [], 0
    for shard, row, name in test_items(root):
        if only is not None and name not in only:
            continue
        p = res_root / mode / f"{name}.png"
        if not p.exists():
            missing += 1
            continue
        s, t = (np.asarray(a) for a in store.get(shard, row))
        o = np.asarray(Image.open(p).convert("RGB"))
        rows.append({"name": name, "psnr_in": psnr(s, t), "psnr_out": psnr(o, t),
                     "dpsnr": psnr(o, t) - psnr(s, t), "ssim_out": ssim(o, t)})
        tt = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(2, 0, 1)[None]
        band.add(tt(s), tt(o), tt(t))
    if not rows:
        raise RuntimeError(f"çıktı bulunamadı: {res_root / mode}")
    summ = {"mode": mode, "missing": missing, **summarize(rows), "band": band.summary()}
    tag = f"_{Path(subset).name}" if subset else ""
    _write_csv(res_root / f"{mode}{tag}_metrics.csv", rows)
    (res_root / f"{mode}{tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print("CLASSICAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}))
    return summ


# ----------------------------------------------------------------------------- kenar metrikleri
PREWITT_X = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], np.float64) / 3
SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], np.float64)


def luma(a):
    a = a.astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def gmsd(out, ref, c=170.0):
    """GMSD (Xue vd. 2014): 0..255 görüntü, 2x ortalama ile küçültme, Prewitt gradyanı."""
    def prep(y):
        y = convolve(y, np.ones((2, 2)) / 4, mode="nearest")[::2, ::2]
        gx, gy = convolve(y, PREWITT_X, mode="nearest"), convolve(y, PREWITT_X.T, mode="nearest")
        return np.sqrt(gx ** 2 + gy ** 2)
    go, gr = prep(luma(out)), prep(luma(ref))
    return float(((2 * go * gr + c) / (go ** 2 + gr ** 2 + c)).std())


def edge_scores(out, ref):
    """GMSD (düşük iyi), GER = gradyan enerjisi oranı (1 ideal), kenar F1 (Sobel, en güçlü %10, 1 px tolerans)."""
    sob = lambda y: np.hypot(convolve(y, SOBEL_X, mode="nearest"), convolve(y, SOBEL_X.T, mode="nearest"))
    so, sr = sob(luma(out)), sob(luma(ref))
    ger = float((so ** 2).sum() / max((sr ** 2).sum(), 1e-12))
    thr = np.percentile(sr, 90)
    eo, er = so > thr, sr > thr
    k = np.ones((3, 3), bool)
    prec = (eo & binary_dilation(er, k)).sum() / max(eo.sum(), 1)
    rec = (er & binary_dilation(eo, k)).sum() / max(er.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"gmsd": gmsd(out, ref), "ger": ger, "abs_log2_ger": abs(float(np.log2(max(ger, 1e-6)))),
            "edge_f1": float(f1)}
