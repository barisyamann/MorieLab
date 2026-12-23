"""Eğitim döngüsü ve canlı demo arayüzü uçtan uca çalışıyor mu?

Eğitim testi sahte, çok küçük bir veri setiyle (prepare_tip2018.py'nin yazdığı biçimde shard'lar)
birkaç adım çalışır: CNN, kaldığı yerden devam, hibrit + yardımcı kayıp + sıcak başlangıç, test ölçümü.
"""
import csv
import json

import numpy as np
import pytest
import torch

from src.training import Config, train

FIELDS = ["split", "name", "shard", "row", "psnr_in", "tgt_dhash", "flags"]


def _write_split(folder, n, size, rng, split):
    folder.mkdir(parents=True)
    tgt = rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8)
    noise = rng.integers(-20, 21, tgt.shape)
    src = np.clip(tgt.astype(int) + noise, 0, 255).astype(np.uint8)
    np.save(folder / "shard_00000_src.npy", src)
    np.save(folder / "shard_00000_tgt.npy", tgt)
    with open(folder / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i in range(n):
            w.writerow({"split": split, "name": f"{split}_{i:03d}", "shard": 0, "row": i, "psnr_in": 25.0,
                        "tgt_dhash": f"{split}{i:015x}", "flags": ""})


@pytest.fixture(scope="module")
def fake_tip(tmp_path_factory):
    root = tmp_path_factory.mktemp("tip")
    rng = np.random.default_rng(0)
    _write_split(root / "train" / "b00", 120, 264, rng, "train")
    _write_split(root / "test", 4, 256, rng, "test")
    return root


def _cfg(root, out, **kw):
    base = dict(data_root=str(root), local_cache=str(root / "yok"), out_dir=str(out), batch=2, iters=4,
                eval_every=2, eval_n=2, warmup=1, workers=0, features=8, amp=False)
    base.update(kw)
    return Config(**base)


def test_training_cnn_resume_and_hybrid_warm_start(fake_tip, tmp_path):
    torch.set_num_threads(2)
    # CNN: 2 adım, sonra kaldığı yerden 4'e
    out = train(_cfg(fake_tip, tmp_path / "cnn", stop_at=2))
    assert json.loads((out / "config.json").read_text())["stop_at"] == 2
    assert torch.load(out / "last.pt", weights_only=False)["step"] == 2
    train(_cfg(fake_tip, tmp_path / "cnn"))
    st = torch.load(out / "last.pt", weights_only=False)
    assert st["step"] == 4 and len(st["history"]) == 2 and (out / "best_ema.pt").exists()

    # hibrit aşama 1, sonra aşama 2 (sıcak başlangıç + denetimli maske)
    kw = dict(tex_depth=3, fourier_front=True)
    s1 = train(_cfg(fake_tip, tmp_path / "h1", **kw))
    s2 = train(_cfg(fake_tip, tmp_path / "h2", init_from=str(s1 / "best_ema.pt"), fourier_init_bias=-4.0,
                    fourier_lr_mult=5.0, w_fourier=0.1, **kw))
    hist = list(csv.DictReader(open(s2 / "history.csv")))
    assert {"mask_mean", "mask_min", "energy_removed"} <= set(hist[-1])

    from src.evaluation import test_model
    res = test_model(s2 / "best_ema.pt", fake_tip, tmp_path / "test", workers=0)
    assert res["plain"]["n"] == 4 and "SSIM" in res["tta"]
    assert (tmp_path / "test" / "band_test.json").exists()
    assert "filter_gain_dB" in res["fourier_ablation"]


def test_app_backend_runs_on_a_sample():
    import app
    if not (app.SAMPLE / "test" / "manifest.csv").exists():
        pytest.skip("örnek veri yok")
    b = app.Backend(random_weights=True)
    info = b.info()
    assert len(info["samples"]) == 24 and {m["hybrid"] for m in info["models"]} >= {True, False}
    name = info["samples"][0]["name"]
    out = b.run({"sample": name, "classical": ["full_dc"], "models": ["test_random_cnn", "test_random_hybrid"]})
    titles = [c["title"] for c in out["cards"]]
    assert titles[0].startswith("Giriş") and titles[-1].startswith("Referans")
    assert all(c["img"].startswith("data:image/png;base64,") for c in out["cards"])
    assert out["cards"][1]["psnr"] > out["cards"][0]["psnr"]      # klasik Full DC bu örneği iyileştirir
    hybrid = next(s for s in out["stages"] if s["hybrid"])
    assert len(hybrid["panels"]) == 5                               # spektrum, maske, maske sonrası, ton, çıktı
