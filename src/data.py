"""TIP2018 verisi: shard okuma, eğitim/doğrulama/test ayrımı, PyTorch veri kümeleri, fotoğraf ön işleme.

Shard'lar scripts/prepare_tip2018.py ile üretilir (ESDNet protokolü: merkez 2/3 kırpma, 256x256):
    <kök>/train/bNN/shard_*_{src,tgt}.npy   uint8 [N,264,264,3] + manifest.csv
    <kök>/test/shard_*_{src,tgt}.npy        uint8 [N,256,256,3] + manifest.csv

Ayrım (build_splits):
    * kalite kontrol işareti olan çiftler eğitim/doğrulamadan çıkarılır (test resmî protokol gereği tamdır)
    * hedef görüntüsünün dHash'i testte de geçen eğitim çiftleri çıkarılır (sızıntı koruması)
    * doğrulama = eğitimin ~%2'si, hedef dHash grubuna göre seçilir (kopyalar aynı tarafta kalır)
Model seçimi doğrulamada, test bir kez ve tam olarak raporlanır.
"""
from __future__ import annotations

import csv
import os
import shutil
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SIZE = 256


def read_manifest(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def build_splits(root: Path, val_mod: int = 50):
    """-> train, val, test listeleri; her öğe (shard yolu, satır, görüntü adı)."""
    root = Path(root)
    test_rows = read_manifest(root / "test" / "manifest.csv")
    test_hash = {r["tgt_dhash"] for r in test_rows}
    test_names = {r["name"] for r in test_rows}
    train, val = [], []
    stats = {"train_total": 0, "dropped_flag": 0, "dropped_leak": 0}
    for b in sorted(p for p in (root / "train").iterdir() if p.is_dir()):
        for r in read_manifest(b / "manifest.csv"):
            stats["train_total"] += 1
            if r["flags"]:
                stats["dropped_flag"] += 1
                continue
            if r["tgt_dhash"] in test_hash or r["name"] in test_names:
                stats["dropped_leak"] += 1
                continue
            item = (f"train/{b.name}/shard_{int(r['shard']):05d}", int(r["row"]), r["name"])
            (val if zlib.crc32(r["tgt_dhash"].encode()) % val_mod == 0 else train).append(item)
    test = [(f"test/shard_{int(r['shard']):05d}", int(r["row"]), r["name"]) for r in test_rows]
    stats.update(train=len(train), val=len(val), test=len(test),
                 test_flagged=sum(bool(r["flags"]) for r in test_rows))
    return train, val, test, stats


def test_items(root: Path):
    """Yalnızca test listesi (eğitim shard'ları olmadan da çalışır)."""
    rows = read_manifest(Path(root) / "test" / "manifest.csv")
    return [(f"test/shard_{int(r['shard']):05d}", int(r["row"]), r["name"]) for r in rows]


class ShardStore:
    """Shard dosyalarını süreç başına bir kez bellek eşlemeli (mmap) açar."""

    def __init__(self, root):
        self.root, self.mm = Path(root), {}

    def get(self, shard, row):
        if shard not in self.mm:
            self.mm[shard] = (np.load(self.root / f"{shard}_src.npy", mmap_mode="r"),
                              np.load(self.root / f"{shard}_tgt.npy", mmap_mode="r"))
        s, t = self.mm[shard]
        return s[row], t[row]


def to_tensor(a):
    """uint8 HxWx3 -> float [3,H,W] in [0,1]."""
    return torch.from_numpy(np.array(a, dtype=np.uint8)).permute(2, 0, 1).float().div(255)


def to_uint8(t):
    """float [3,H,W] (ya da [1,3,H,W]) -> uint8 HxWx3."""
    if t.dim() == 4:
        t = t[0]
    return (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


class TrainSet(torch.utils.data.Dataset):
    """Rastgele 256x256 kırpma + yatay/dikey çevirme. Örnekler (tohum, indis) ile belirlenir:
    eğitim kesilip devam ettirildiğinde aynı sırayla sürer."""

    def __init__(self, root, items, length, seed):
        self.store, self.items, self.length, self.seed = ShardStore(root), items, length, seed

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
        return to_tensor(s), to_tensor(t)


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, root, items):
        self.store, self.items = ShardStore(root), items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        shard, row, _ = self.items[i]
        s, t = self.store.get(shard, row)
        o = (s.shape[0] - SIZE) // 2   # eğitim shard'ları 264 piksel: merkez kırpma ~ test protokolü
        return to_tensor(s[o:o + SIZE, o:o + SIZE]), to_tensor(t[o:o + SIZE, o:o + SIZE]), i


def cache_shards(src_root: Path, dst_root: Path, subdirs):
    """Shard klasörlerini yerel diske kopyalar (Colab'da Drive'dan okumak yavaş)."""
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
    print(f"cache: {n / 1e9:.1f} GB kopyalandı, {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- tek görüntü
def protocol_256(path):
    """Herhangi bir ekran fotoğrafı -> TIP2018 protokolü: merkez 2/3 kırpma, bilinear 256x256."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    im = im.crop((w // 6, h // 6, w * 5 // 6, h * 5 // 6)).resize((SIZE, SIZE), Image.BILINEAR)
    return np.array(im)


class Sample:
    """Pakete eklenen 24 TIP2018 test çifti (data/tip2018_sample)."""

    def __init__(self, root):
        self.root = Path(root)
        rows = read_manifest(self.root / "test" / "manifest.csv")
        self.rows = {r["name"]: r for r in rows}
        self.names = sorted(self.rows, key=lambda n: float(self.rows[n]["psnr_in"]))  # zordan kolaya
        self.store = ShardStore(self.root / "test")

    def pair(self, name):
        """-> (moiré girdi, temiz referans), ikisi de uint8 256x256x3."""
        r = self.rows[name]
        s, t = self.store.get(f"shard_{int(r['shard']):05d}", int(r["row"]))
        return np.array(s), np.array(t)

    def classical(self, name, mode="full_dc"):
        """MATLAB'ın bu örnek için önceden hesapladığı MSF_CRMD çıktısı (yoksa None)."""
        p = self.root / "classical" / mode / f"{name}.png"
        return np.array(Image.open(p).convert("RGB")) if p.exists() else None
