# Synthetic V3 bağımsız test değerlendirmesi

240 görüntü çifti, 10 bağımsız kaynak ve kaynak başına 24 bozulma. Çalıştırma cihazı `mps`. Bozuk giriş, dondurulmuş M2 ve seed 2026 M3 V2 aynı görüntülerde değerlendirildi. Checkpoint hash'leri ve mimari ayarlar dondurulmuş profillerle eşleşti. Model seçimi validation aşamasında tamamlanmıştı.

| Model | Ortalama PSNR (dB) | SSIM | MAE | MSE |
|---|---:|---:|---:|---:|
| Identity | 27.9527 | 0.79706 | 0.044802 | 0.0041462 |
| M2 Final | 34.2633 | 0.92978 | 0.021032 | 0.0012261 |
| M3 V2 Frozen | 34.4748 | 0.93258 | 0.020802 | 0.0011987 |

Hibritin M2'ye göre ortalama PSNR farkı **+0.2116 dB**. Kaynakları blok olarak yeniden örnekleyen 10.000 tekrarlı bootstrap %95 aralığı **[+0.1109, +0.3151] dB**. 9/10 kaynakta ortalama fark pozitif. Aynı görüntüde M2'nin 0,1 dB'den fazla gerisinde kalan örnek sayısı **6/240**.

[Model özeti](model_summary.csv) · [Görüntü bazında veriler](per_image_metrics.csv) · [Moiré türleri](moire_type_summary.csv) · [Şiddet grupları](severity_summary.csv) · [Kaynak farkları](paired_source_comparison.csv) · [Güven aralıkları](bootstrap_confidence_intervals.csv) · [Dondurulmuş profil kaydı](frozen_profiles.json).

Bu ölçüm sentetik bozulmalar içindir. Gerçek kamera ve ekran çekimlerindeki performans ayrı veriyle ölçülmelidir.
