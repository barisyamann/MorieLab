# V6 deney sonuçları

## Veri ve deney protokolü

Dataset V3, BSDS500’in özgün ayrımlarından seçilen 50 kaynak içerir. Her kaynaktan sekiz Moiré modeli ve üç şiddette 24 örnek üretildi. Geliştirme bölümünde 30 kaynak ve 720 çift, doğrulamada 10 kaynak ve 240 çift, final testte 10 kaynak ve 240 çift var. Kaynak bazlı ayrım, benzerlik kontrolü, dosya ve metadata doğrulaması tamamlandı. Önceden incelenmiş V2 test kaynakları bu test bölümüne alınmadı. [BSDS500 kaynak sayfası](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)

Önceki V2 sonuçları arşivde saklanıyor. V3 benchmark yöntemleri aynı görüntüler üzerinde karşılaştırıyor. Noktasal frekans eşlemesi single, multi, color ve off-bin modellerinde iki FFT bini toleransla yapılıyor. Validation alt kümesindeki seçimden sonra MATLAB ve JSON yapılandırma kayıtları donduruldu.

## Sınırlı validation seçimi

İki kaynaktan 48 çiftte, aynı Butterworth notch maskesi ile Fast V1 ortalama +2,583 dB, saf istatistiksel tespit +1,034 dB ve w = 0,75, alpha = 5 olan MAD + istatistiksel birleşim +4,919 dB verdi. Seçilen birleşimin precision değeri %100 ve recall değeri %49,52 idi. Aynı tepelerde tam komşuluk medyanı düzeltmesi +5,074 dB, %80 ağırlıklı yumuşak düzeltme +3,445 dB verdi.

64 piksellik kontrollü yerel koşuda spatial örneğin oracle-sabit maskesi +5,96 dB, oracle-adaptif maskesi +14,20 dB, kör-sabit maskesi +1,06 dB ve kör-adaptif maskesi −0,19 dB verdi. Localized örnekte iki kör sonuç da negatifti. Ölçülen minimum örtüşme paydası pozitiftir. Oracle koşulları frekans bilgilerinin etkisini ölçer.

24 çiftlik yerel karşılaştırmada V4 −3,526 dB ve %70,83 bozulma oranı verdi. 128 piksellik güven ve komşu kontrollü aday +0,026 dB, %0 bozulma ve 1,00 temiz SSIM verdi. Bu küçük katkı V6’da ayrı bir seçenek olarak değerlendirildi.

## Gerçek görüntü benchmark’ı

**BLOCKED.** UHDM’nin kamuya açık test paylaşımı çok parçalı sıkıştırılmış arşivlerden oluşuyor. Tek tek 20–30 hizalı çifte erişen bir yayın yolu bulunamadı. RDNet’in kamuya açık GitHub RGB test klasörleri yer tutucu metin dosyaları içeriyor. Depo, görüntülerin harici veri servislerinden alınmasını istiyor. Bu koşuda hizalaması denetlenmiş gerçek çift elde edilemedi. Sentetik V3 kayıtları gerçek kamera ölçümü olarak kullanılmadı. [UHDM kaynak sayfası](https://xinyu-andy.github.io/uhdm-page/) · [RDNet veri koşulları](https://github.com/tju-chengyijia/RDNet#dataset)

## Tam validation ve bağımsız test

MATLAB R2026b’de **153 test geçti**, başarısız ve tamamlanmamış test sayısı sıfır. Tam validation koşusunda 240 × 10, bağımsız testte 240 × 9 olmak üzere **4.560 yöntem-örnek değerlendirmesi** kaydedildi.

| Yöntem | Validation ΔPSNR | Test ΔPSNR | Testte bozulan | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fast V1 | +4,268 dB | +4,632 dB | %0,42 | %96,30 | %44,07 | %60,47 |
| V2 | +3,621 dB | +4,134 dB | %0 | %100,00 | %41,62 | %58,78 |
| V3 | +3,624 dB | +4,134 dB | %0 | %100,00 | %41,62 | %58,78 |
| V4 | -3,951 dB | -4,795 dB | %73,33 | — | — | — |
| V5 | -2,550 dB | -3,058 dB | %62,92 | — | — | — |
| V6 istatistiksel tespit | +5,465 dB | +5,500 dB | %0,42 | %93,15 | %56,31 | %70,19 |
| V6 istatistiksel + spektral | +5,596 dB | +5,563 dB | %0,42 | %93,15 | %56,31 | %70,19 |
| V6 istatistiksel + spektral + yerel | +5,609 dB | +5,559 dB | %2,50 | %93,15 | %56,31 | %70,19 |

Fast V1 ve global V6’nın temiz test SSIM ortalamaları sırasıyla 0,99999711 ve 0,99999714 oldu. İkisi de on temiz kaynaktan birinde frekans adayları üretti. V6, Fast V1’e göre testte **+0,93 dB** daha yüksek ortalama iyileşme ve **+9,72 yüzde puan** F1 artışı sağladı. Precision **3,15 yüzde puan** geriledi. Global V6’nın test medyan toplam süresi **183,48 ms**, Fast V1’in **93,61 ms** idi. Paralel MATLAB işçilerinin duvar saati ölçümleri aynı koşunun sistem yükünü içeriyor.

Yerel kol spatial modelinde test ortalamasını **+0,036 dB** düzeyine taşıdı. Bütün testte ortalama iyileşme +5,559 dB ve bozulma oranı %2,50 oldu. Yerel kol on temiz test kaynağının tamamında blok tepe adayları üretti ve medyan çalışma süresi **932,45 ms** oldu. Fast V1 kullanıcı varsayılanıdır. V6’nın olağan yapılandırmasında yerel kol kapalıdır.

Tam validation ablation tablosunda yalnız spektral düzeltme **+5,914 dB** ile en yüksek ortalamayı verdi. Bu konfigürasyon doğrulama ablation tablosunda yer alır. Final test yöntem listesi önceden sabitlendi. Bağımsız ATBF uyarlaması, aynı 48 çiftlik literatür alt deneyinde **+0,590 dB** ve **%6,25 bozulma** verdi.

- [Tam koşu raporu](../../outputs/classical_v6/final_v6_Jrt3tR/final_classical_report.md)
- [Test özeti](../../outputs/classical_v6/final_v6_Jrt3tR/algorithm_summary.csv) · [Ablation](../../outputs/classical_v6/final_v6_Jrt3tR/ablation_summary.csv) · [ATBF karşılaştırması](../../outputs/classical_v6/final_v6_Jrt3tR/literature_reference_comparison.csv)
- [Metrik grafikleri](../../outputs/classical_v6/final_v6_Jrt3tR/figures/algorithm_comparison.png) · [Başarısız örnek galerisi](../../outputs/classical_v6/final_v6_Jrt3tR/restored/lowest_001147.png)

En düşük V6 sonucu, localized ve mild etiketli 001147 çiftinde **-0,005 dB** oldu. Bu örnek ve medyan ile en yüksek iyileşme örnekleri aynı galeri ölçütleriyle dışa aktarıldı.
