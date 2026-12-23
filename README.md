# MoireLab

**Özel Geliştirilmiş Fourier Dönüşümü Algoritmaları ve Öğrenilebilir Frekans Alanı Filtreleri Kullanılarak Adaptif Moiré Bozulması Giderme**

CENG471 Görüntü İşlemeye Giriş, bireysel dönem projesi.

## Projenin amacı

Bir ekranın fotoğrafı çekildiğinde, ekranın piksel ızgarası ile kameranın sensör ızgarası arasındaki girişimden renkli dalgalı desenler (moiré) oluşur. Projede bu bozulma üç yöntemle temizleniyor ve yöntemler aynı test seti (TIP2018, 11.851 görüntü) ve aynı metrik koduyla karşılaştırılıyor. Üç yöntem de kendi yazdığımız Fourier dönüşümünü kullanıyor.

## Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Üç yöntemi aynı görüntüde denemek için:

```bash
python main.py
```

Bu komut pakette bulunan bir TIP2018 test görüntüsünde klasik yöntemi, CNN'i ve hibrit modeli çalıştırır. Ekrana bir PSNR/SSIM tablosu yazar ve karşılaştırma görselini `outputs/` klasörüne kaydeder. Görselin ikinci satırında hibrit modelin aşamaları görünür: spektrum, öğrenilen maske, ton düzeltmesi ve çıktı. CPU yeterlidir.

```bash
python main.py --list                      # pakette bulunan 24 örnek
python main.py --sample image_test_part003_00003122
python main.py --image ekran_fotografim.jpg
python main.py --tta                       # CNN/hibrit 4 çevirmenle (raporlanan ayar, sunumdaki demo skorları)
python main.py --all --tta                 # 24 örneğin hepsinde ortalama tablo
python main.py --method hybrid             # yalnız bir yöntem: classical | cnn | hybrid
```

Canlı demo arayüzü ve testler:

```bash
python app.py        # tarayıcıda http://127.0.0.1:7860 (macOS'ta Demo_Baslat.command'a çift tıklamak da olur)
pytest               # Python testleri
```

Klasik yöntem MATLAB'dadır. Proje kökünde:

```matlab
main('demo')         % kendi FFT'miz ve MSF_CRMD adım adım: spektrumlar, iki mod, PSNR/SSIM
main('tests')        % DFT / FFT / 2-B FFT ve MSF_CRMD testleri
```

MATLAB R2023b veya üstü yeterli; ek araç kutusu gerekmez. Geliştirme R2026b ile yapıldı. MATLAB yoksa Python tarafı yine çalışır: örneklerin klasik sonuçları pakette hazırdır.

## Dosya düzeni

```text
MoireLab_Teslim/
├── main.py          # Terminal demosu: üç yöntem aynı görüntüde
├── app.py           # Canlı demo arayüzü (tarayıcıda)
├── main.m, setup.m  # MATLAB giriş noktası (klasik yöntem)
├── src/
│   ├── classical/   # Yöntem 1 (MATLAB): fourier/ kendi DFT ve FFT'miz, msf_crmd/, metrics/
│   ├── cnn/         # Yöntem 2: model.py (ToneHead + TextureNet)
│   ├── hybrid/      # Yöntem 3: custom_fft.py, learnable_fourier.py, model.py
│   ├── data.py      # TIP2018 verisi
│   ├── training.py  # Eğitim (ayarlar, kayıplar, eğitim döngüsü)
│   ├── evaluation.py# Metrikler (PSNR, SSIM, bant metriği, kenar metrikleri)
│   └── inference.py # Model yükleme ve tek görüntüde çalıştırma
├── scripts/         # Veri hazırlama, eğitim ve değerlendirme
├── checkpoints/     # Eğitilmiş modeller
├── data/            # Örnek veriler
├── results/         # Raporlanan deney sonuçları
├── tests/           # Otomatik testler (Python ve MATLAB)
└── submission/      # Rapor ve sunum (TR/EN; PDF, Word, PowerPoint)
```

Kodu `main.py`'den takip etmeye başlayabilirsin. Üç yöntem de buradan çağrılır: klasik yöntem `src/inference.py: run_classical`, CNN `src/cnn/model.py: MoireCNN`, hibrit `src/hybrid/model.py: HybridFourierCNN`.

## Algoritmalar

| # | Yöntem | Kaynak kod |
|---|---|---|
| 1 | **Klasik Fourier yöntemi (MSF_CRMD)**: YCbCr uzayında, örtüşen 512×512 Hann pencerelerinde kendi FFT'mizle Wiener türü spektral moiré bastırma (ağırlıklı olarak renk kanallarında), ardından isteğe bağlı global parlaklık ve vinyet düzeltmesi. Katsayılar FHDMi'de belirlendi | [msf_crmd_restore.m](src/classical/msf_crmd/msf_crmd_restore.m), [custom_fft2.m](src/classical/fourier/custom_fft2.m) |
| 2 | **CNN (M3)**: küçültülmüş görüntüden genel ton düzeltmesi (renk matrisi, ton eğrisi, vinyet ızgarası) ve moiré ile dokuyu düzelten U-Net | [model.py](src/cnn/model.py) |
| 3 | **Hibrit Fourier-CNN**: CNN'in önünde, görüntüye özel frekans maskesi üreten öğrenilebilir Fourier filtresi; türevlenebilir kendi FFT'mizle | [model.py](src/hybrid/model.py), [learnable_fourier.py](src/hybrid/learnable_fourier.py), [custom_fft.py](src/hybrid/custom_fft.py) |

Kendi Fourier dönüşümlerimiz:
- **MATLAB:** DFT/IDFT (matris çarpımı) ve radix-2 FFT/IFFT. FFT'nin özyinelemeli, iteratif, vektörize ve önbellekli dört sürümü var; 2-B FFT bunlardan ayrılabilir 1-B dönüşümlerle kuruluyor.
- **PyTorch:** gerçel ve sanal kısımları ayrı tensörlerde tutan türevlenebilir radix-2 FFT. `torch.fft` kullanılmıyor. Testler sonuçların `torch.fft` ve MATLAB `fft2` ile aynı olduğunu doğruluyor.

## Temel sonuçlar

Resmî TIP2018 test seti, 11.851 görüntü (256×256, ESDNet protokolü). Bütün sayılar [results/summary.json](results/summary.json) dosyasında.

| Yöntem | Parametre | PSNR (dB) | Kazanç | SSIM |
|---|---:|---:|---:|---:|
| Giriş (işlem yok) | – | 19,65 | – | – |
| Klasik MSF_CRMD, Fourier + renk* | – | 20,94 | +1,29 | 0,749 |
| CNN M3 (E1) | 2,79M | 27,70 | +8,05 | 0,867 |
| **Hibrit Fourier-CNN (E4, final)** | 7,62M | **29,47** | **+9,82** | **0,883** |
| ESDNet (literatür, yayınlanmış ağırlıklar) | 5,93M | 29,81 | +10,16 | 0,881 |

\*Klasik yöntem test setinin her 10. görüntüsünde (1.186 görüntü) ölçüldü. Derin modellerde 4 çevirmenin ortalaması (TTA) kullanıldı.

- Final hibrit model ESDNet'in 0,34 dB gerisinde kalıyor; SSIM'i ESDNet'ten biraz yüksek.
- Ablasyon, hibritin CNN'e göre kazancının öğrenilebilir Fourier maskesinden değil daha büyük ağdan ve daha uzun eğitimden geldiğini gösteriyor. Aynı modelde filtre devre dışı bırakılınca PSNR yalnızca 0,00001 dB değişiyor. Nedeni şu: gerçek ekran fotoğraflarında moiré frekanslarında fazla enerji yok, girdi her frekansta temiz görüntüden daha az enerji taşıyor. (0, 1) aralığındaki bir maske ise yalnızca enerji kaldırabilir (raporun 6.10. bölümü).
- Klasik yöntem hatanın küçük bir kısmını düzeltebiliyor. Hatanın çoğu görüntü başına ton farkı, gerisi geniş bantlı moiré ve bunlar sabit bir frekans filtresinin çözebileceği türden değil.

## Eğitim ve deney komutları

Eğitim Google Colab'da, NVIDIA A100 üzerinde yapıldı. Hazırlanmış TIP2018 verisi yaklaşık 53 GB.

```bash
python scripts/prepare_tip2018.py ...       # ham TIP2018 -> 256x256 shard'lar + kalite kontrol (ayrıntı dosyanın başında)
python scripts/train.py --exp cnn_e1        --data <veri> --out runs/cnn_e1
python scripts/train.py --exp hybrid_stage1 --data <veri> --out runs/hybrid_stage1
python scripts/train.py --exp hybrid_e4     --data <veri> --out runs/hybrid_e4 --init runs/hybrid_stage1/best_ema.pt
python scripts/evaluate.py model --ckpt checkpoints/hybrid_e4.pt --data <veri> --out results/hybrid_e4
```

- **Aşamalar:** Hibrit model iki aşamada eğitildi. Aşama 1'e raporda E2b deniyor: 150 bin adım planlanmıştı, Colab oturumu 20 bininci adımda bitti. Aşama 2 (E4) bu ağırlıklardan 100 bin adım daha sürdü.
- **Ayarlar:** Bütün ayarlar `src/training.py: EXPERIMENTS` içinde.
- **Kesilirse:** Bağlantı koparsa aynı komut kaldığı yerden devam eder.
- **Klasik yöntem:** `scripts/evaluate.py`'nin başında yazan üç adımla ölçülür: girdileri PNG'ye çevir, MATLAB'da `main('tip2018', ...)`, puanla.

`checkpoints/` içindeki dosyalar:
- `cnn_e1.pt` (58.000. adım) ve `hybrid_e4.pt` (100.000. adım): raporlanan modellerin ağırlıkları.
- `classical/`: klasik yöntemin FHDMi'de belirlenmiş parametreleri.

## Veriler

- **`data/tip2018_sample/`**: TIP2018 test setinden 24 çift. İçinde eğitimdeki shard biçimi (`test/`), aynı çiftlerin PNG'leri (`png/`) ve klasik yöntemin MATLAB çıktıları (`classical/`) var.
- **`data/fhdmi_sample/`**: iki FHDMi karesi; yalnızca MSF_CRMD testleri için.

Tam veri setleri pakete konmadı. TIP2018 (Sun ve diğ., 2018) `zxbsmk/TIP-2018` adresinden indirilir.

## Pakette olmayanlar

Bu paket yalnızca raporlanan üç yöntemi içerir. Geliştirme deposunda kalanlar:
- sentetik veri aşamasının kodu (V1–V6 filtreleri, sentetik moiré üreteci);
- ara deneyler (E2a, E3);
- ESDNet referans ölçümü, en kötü örnek analizi, görsel paneller ve verimlilik ölçümü.

Bunların sonuçları raporda ve `results/summary.json` içinde.

## Doğrulama (bu paket üzerinde, 23.12.2026)

| Kontrol | Sonuç |
|---|---|
| `pytest` | 43 / 43 geçti. Kapsamı: kendi FFT'miz = `torch.fft`, öğrenilebilir filtre (Hermit simetrisi, DC koruma, gradyan), parametre sayıları raporla aynı, eğitilmiş modeller örneklerde moiré gideriyor ve hibrit > CNN, sahte mini veriyle eğitim / devam / sıcak başlangıç / test ölçümü, arayüz |
| `main('tests')` (MATLAB) | 42 FFT testi + 9 MSF_CRMD testi geçti |
| Modeller | Sadeleştirilmiş kod iki checkpoint'i yüklüyor; çıktılar geliştirme deposundaki kodla piksel piksel aynı (fark 0) |
| Metrik kodu | 24 örnekte PSNR, SSIM, TTA, bant metriği ve klasik puanlama geliştirme deposundaki kodla aynı sonucu veriyor |
| Klasik yöntem | `main('demo')` çıktısı, pakette hazır duran MATLAB sonucuyla piksel piksel aynı |
| `python main.py --all --tta` (24 örnek) | giriş 19,73 → klasik 20,86 → CNN 27,98 → hibrit 29,85 dB |
