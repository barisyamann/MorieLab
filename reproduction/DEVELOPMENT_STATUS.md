# MoireLab geliştirme durumu

## Güncel durum · 16 Aralık 2026

Gerçek FHDMi için 61 tam kare üzerinde doğrulanan MSF_CRMD Full **+2,339 dB**, Real Calibrated **+2,148 dB** ortalama PSNR kazanımı sağladı. MSF’nin AC hatası daha düşük, eşli PSNR farkının güven aralığı sıfırı içeriyor. MATLAB kullanım fonksiyonunda `moire-only` ve `full` modları açık seçimle kullanılabiliyor. Sentetik M2 ve M3 V2 ağırlıklarının aynı gerçek 244 patch üzerindeki yeni kontrolü sırasıyla **−0,228** ve **−0,233 dB** verdi. Sıradaki ana adım farklı ekran/kamera çiftleriyle dış doğrulama ve gerçek veride eğitilmiş B3 ağırlığının ortak benchmark’a eklenmesi. [Güncel rapor ve ölçümler](outputs/project_review/project_status.md)

## Klasik hattın kapanışı · 16 Aralık 2026

Klasik geliştirme bu adımla kapatıldı. FHDMi'de hata bütçesi: ham 17,78 dB. Referansla uydurulan ton eğrisi ve vinyet tek başına +7,9 dB, kusursuz kroma moiré silme ise yalnız ~+0,4 dB getirir. Hedefin büyük kısmı kör ton tahminidir. MSF_CRMD'ye seçilebilir ton eğrisi aşaması eklendi (`photometric_model='tone'`, kullanımda `'full-tone'`). Validation'da +2,288 dB ile mevcut Full'a (+2,339 dB) eşdeğer. Eşli fark −0,05 dB, aralık [−0,30, +0,30]. Gerileme %14,8'den %11,5'e indi, temiz kontrol 22,9'dan 24,8 dB'ye çıktı, en kötü kare daha kötü. Varsayılan değişmedi. Kroma güdümlü luma notch train'de ton-normalize PSNR'yi düşürdü ve eklenmedi. MSF testleri 9/9. [Kapanış raporu](outputs/msf_crmd/tone_curve/report.md)

## Tarihsel geliştirme kaydı

MATLAB R2026b Update 1, Apple Silicon. Veri seti ve tarihsel sonuçlar çalışma dizinlerinde korunmuştur. Koşu dizinlerinin ayrıntıları güncel teslimatı doğrular.

| Görev | Öncelik | Durum | Kod, test ve sonuç |
|---|---|---|---|
| Başlangıç doğrulaması ve arşiv | P0 | COMPLETED | 120/120 başlangıç testi, güncel pakette 141/141 test geçti. Tam başlangıç kodu ve benchmark kopyası archive/baseline_l88cvl84 altında. Daha eski V1 arşivi archive/adaptive_v1 altında. |
| Çıktı çakışmaları ve PSNR toleransı | P0 | COMPLETED | Benzersiz koşu dizinleri kullanılıyor. Adaptif benchmark iyileşmesi ΔPSNR > 0.001 dB. Eş sonsuz PSNR değerlerinde fark sıfırdır. |
| Coarse ve fine alpha kayıtları | P0 | BENCHMARKED | 48 validation çiftinde iki run yapılandırması ve örnek kimlikleri doğrulandı. Kayıtlar birleşik taramada kullanıldı. 110 benzersiz adayın 99 tanesi üç eşiği birlikte karşıladı. Mevcut en yüksek fine ortalama ΔPSNR alpha 4.75 için 4.782 dB, F1 ise alpha 5.25 için 0.6569. |
| Pencere, tepe, notch optimizasyonu | P0 | BENCHMARKED | Coordinate search, kısıtlar ve Pareto seçimi. Full koşu 110 benzersiz adayla tamamlandı. Aday tabloları, yapılandırmalar ve grafikler kaydedildi. |
| Fourier ve spektrum filtresi | P0 | BENCHMARKED | Vektörize radix-2, sınırlı önbellek, tek ileri FFT, kimlik erken çıkışı. Tam Fourier benchmark’ı ve piksel eşdeğerliği doğrulandı. |
| Periyodik median | P0 | BENCHMARKED | Tam medyanı koruyan MATLAB dilimleme ve isteğe bağlı yerel histogram. Pencere boyutuna göre hız ve tahmini bellek ölçümü ayrıdır. |
| Gelişmiş tespit ve yönlü maske | P0/P1 | BENCHMARKED | Radyal/çok ölçekli arka plan, Hann, kesirli tepe, toroidal bölgeler ve eliptik maskeler. Kontrollü kesirli frekans ve yönelim deneyleri kaydedildi. 48 validation görüntüsünde ablation ölçümü kaydedildi. |
| Yerel FFT ve örtüşen sentez | P0 | BENCHMARKED | Kimlik ve kontrollü restorasyon testleri geçti. 48 validation görüntüsünde 10 blok ve örtüşme konfigürasyonu ölçüldü. Spatial modelinde pozitif ortalama ΔPSNR hedefi karşılanmadı. |
| Renk ve global/yerel füzyon | P0/P1 | BENCHMARKED | Renk turu ve karışım testleri geçti. Renk ve füzyon seçenekleri validation ve test üzerinde karşılaştırıldı. V5 temiz koruma ve bozulma hedeflerini karşılamadı. |
| Pipeline, ablation ve final | P0 | COMPLETED | Sabit 22 yöntem için 48 validation ve 72 test örneği işlendi. 19 ablation yöntemi ve 10 yerel konfigürasyon ayrı çalıştırıldı. CSV, MAT, grafikler ve restore örnekleri final koşusunda. |
| Dataset V3, gerçek veri, GUI | P1/P2 | TODO | Dataset V2 bir pilot çalışmadır. Yeni bağımsız kaynak koleksiyonu ve eşlenmiş gerçek çekim bu çalıştırmada mevcut değildi. |

## Doğrulanmış sayısal sonuçlar

- Dengeli V1 adayı Butterworth, alpha 6.25, arka plan 11, derece 3 ile validation üzerinde +4.024 dB, %92.86 precision ve %0.00 bozulan örnek oranı verdi.
- Tam validation ablation çalışmasında güven ağırlıklı çok ölçekli V3 seçeneği +3.457 dB, %96.15 precision, %0 bozulan örnek ve 1.0 temiz SSIM verdi. Varsayılan V3 +1.816 dB ile örneklerin %22.92’sini bozdu.
- Son tek iş parçacıklı koşuda vektörize FFT, 256×256 için iteratif uygulanıştan 5.83× ve 1024×1024 için 1.61× hızlı ölçüldü. Skaler önbellekli 2B yol bu iki boyutta daha yavaştı.
- Sekiz validation örneğinde sıcak tekrarlı V1 restorasyon sürelerinin medyanı 1673.55 ms’den 318.06 ms’ye indi. Son koşuda tek MATLAB iş parçacığı, yerel median yolu ve eşzamanlı deney yükü vardı. V1 ile optimize edilmiş çıktı arasındaki en büyük piksel farkı 7.8×10⁻¹⁶.
- 256×256 spektrumda 15×15 periyodik medyan için tahmini çalışma belleği tarihsel 112.5 MiB yerine histogram yolunda 2.27 MiB. Ayrı sıcak ölçümde medyan süre 129.30 ms’den 31.50 ms’ye indi. 3×3 pencerede tarihsel yol daha hızlı ölçüldü.
- Kontrollü 0.25 bin kaymalı örnekte Hann ve subpixel birlikteyken hata 0.3536 binden 0.0214 bine indi. Dikdörtgen pencerede aynı örnekte yedi yanlış çift ölçüldü.
- Yönelim kontrolündeki beş eliptik bölgede en yüksek mutlak yönelim hatası 0.193° idi.

## Sınırlamalar ve hata kayıtları

- Sandbox içindeki ilk MATLAB başlatması NEON hatasıyla kapandı. Aynı kurulum no-JVM batch çalıştırmasıyla doğrulandı.
- İlk yeni test koşusunda kesirli tepe için sentetik parabolün merkez örneği yanlış kuruldu. Bu girdi düzeltildi ve regresyon yeniden çalıştırıldı.
- İlk Fourier benchmark ve hızlı profil koşularında MATLAB struct atama ve CSV tür çıkarımı hataları kaydedildi. Optimizasyonun ilk grafik dışa aktarımında farklı koordinat geçişlerindeki tekrar eden x değerleri MATLAB bar işlevini durdurdu. Hesaplanan adaylar checkpoint’ten korundu ve grafik dışa aktarımı düzeltildi.
- Sekiz örneklik erken pilotta V1 +4.68 dB iken V2 −1.64 dB, V3 −2.35 dB ve V4 −12.54 dB ölçüldü. Bu V4 profili blok başına çok ölçekli arka plan kullanıyordu. Varsayılan restorasyon girişi V1 FFT’ye ayarlandı. Daha sıkı maskeler sekiz konfigürasyonluk tam validation taramasında ölçüldü.
- Tarihsel Gaussian coarse ve fine süreleri yeni FFT veya median koşularının süreleriyle doğrudan karşılaştırılamaz.
- Validation iki bağımsız kaynak, test üç bağımsız kaynak içerir. Dengeli V1 FFT testte +3.678 dB ve %16.67 bozulma ile validation koruma eşiğini genelleştiremedi. Kontrollü örnekler gerçek kamera Moiré doğrulamasının yerini tutmaz.

## Nihai çıktı dizinleri

- [Tam klasik rapor](outputs/final/full_20261204_icW0w6/final_classical_report.md) ve [performans değerlendirmesi](docs/report/classical_assessment.md).
- [Optimizasyon raporu](outputs/optimization/full_20261204_222719_tpc1302335_5a5d_4b32_9168_74ba8871075f/optimization_report.md).
- [Son unit test özeti](outputs/results/unit_tests_20261204_231401_tp08947a22_001c_4c1c_b259_26554abc7359/unit_test_summary.txt).
- [FFT karşılaştırması](outputs/results/fourier_20261204_225012_tp43df14f6_1317_4147_bc75_d6d88e58f11d/fft2_optimization_benchmark.csv).

## Klasik V6 geliştirmesi

- **Dataset V3 — COMPLETED.** Özgün BSDS500 ayrımları içinden 30 geliştirme, 10 validation ve 10 final test kaynağı kullanıldı. 1.200 çift üretildi ve dosya, içerik ve kaynak metadata kontrolleri geçti.
- **İstatistiksel tespit ve spektral düzeltme — BENCHMARKED.** Validator ve kör pipeline tamamlandı. Kısıtlı validation seçiminde w = 0,75, alpha = 5 ve tam medyan katsayı düzeltmesi donduruldu.
- **Yerel FFT — BENCHMARKED.** Üç modelde iki blok boyutu ve dört oracle/kör koşulu ölçüldü. İki sınırlı aday turundan 128 piksellik güven kontrollü kol, küçük validation alt kümesinde +0,026 dB verdi ve V6’da seçilebilir bir karşılaştırma kolu oldu.
- **Gerçek görüntü benchmark’ı — BLOCKED.** UHDM test dosyaları çok parçalı arşivlerde dağıtılıyor. RDNet’in doğrudan erişilen test klasörlerinde eşlenmiş görüntüler bulunamadı.
- **Testler.** Başlangıçta 141 test geçti. V6 ve bağımsız ATBF uyarlaması eklendiğinde 153 test geçti.
- **Tam V6 benchmark ve ablation — COMPLETED.** 240 validation ve 240 bağımsız test çifti işlendi. Global V6 testte +5,563 dB, %93,15 precision, %56,31 recall, %70,19 F1 ve %0,42 bozulma verdi. Fast V1 +4,632 dB ve %60,47 F1 verdi. Tam testte yerel kol spatial için +0,036 dB sağladı. Genel bozulma %2,50 olduğu için bu kol varsayılan V6 yapılandırmasında kapalıdır.
- [Tam V6 raporu](outputs/classical_v6/final_v6_Jrt3tR/final_classical_report.md) · [Deney değerlendirmesi](docs/classical_v6/experimental_results.md) · [Test raporu](outputs/classical_v6/final_v6_Jrt3tR/unit_test_report.csv).

## Derin öğrenme hattı: TIP2018 · 18–19 Aralık 2026

- **Veri — COMPLETED.** TIP2018, ESDNet protokolüyle hazırlandı ([tip2018_prepare.py](python/data_prep/tip2018_prepare.py)): orta 2/3 kırpma, 256 piksele yeniden boyutlandırma, kalite kontrol, dHash sızıntı koruması. 115.928 eğitim, 2.331 doğrulama, 11.851 test çifti. Shard'lar Drive'da `MyDrive/MoireLab/datasets/TIP2018/p256`.
- **E1 — COMPLETED.** M3 (2,8M parametre), 60k adım ([m3_tip.py](python/m3_tip.py)). Test TTA: 27,70 dB, +8,05 dB, SSIM 0,867, %1,26 gerileme.
- **Referans — COMPLETED.** Yayınlanmış ESDNet ağırlıkları aynı protokolde: ESDNet 29,81 dB (+10,16), ESDNet-L 30,11 dB (+10,46). Makale değerleri raporda kullanılmadan önce doğrulanmalı.
- **Band metriği** ([tip_analysis.py](python/tip_analysis.py)). Girdi hatasının %79'u ton (düşük frekans). E1 ton hatasının %92,6'sını, moiré hatasının %57,9'unu gideriyor; ESDNet %97,4 / %67,1. ESDNet ile farkın yaklaşık 2/3'ü tondan geliyor.
- **E2a — COMPLETED, hipotez reddedildi.** Ton kapısı ve %10 özdeş çift. Test TTA: 27,60 dB, +7,96 dB (E1 +8,05), SSIM 0,866. Görüntü bazında E2a yalnızca %44,4 görüntüde E1'den iyi. Temiz girdilerde (PSNR ≥ 25, n=741) E1 +3,34 dB / %10,5 gerileme, E2a +3,24 dB / %10,0. Band: ton %92,3, moiré %57,5 (E1 %92,6 / %57,9). En çok kaybedilen görüntülerde global kapı tonu yanlışlıkla kısıyor.
- **E2b — READY, başlatılmadı.** `tex_depth=3` (32×32'ye inen derin TextureNet), features 56 (7,6M parametre), 150k adım. Ayar `tone_gate=False, identity_p=0.0`: E1'den yalnızca mimari, boyut ve eğitim süresiyle ayrılır.
- **Klasik yöntem TIP2018'de — COMPLETED (alt küme).** FHDMi'de uydurulmuş MSF_CRMD, testin her 10 görüntüsünden 1'inde (1.186 görüntü) ölçüldü ([tip_classical.py](python/tip_classical.py), [run_msf_crmd_tip2018.m](matlab/classical/msf_crmd/run_msf_crmd_tip2018.m)):
  - MoireOnly −0,02 dB.
  - **Full DC +1,29 dB (20,94 dB)**, %20 gerileme.
  - Full Tone +0,99 dB.
  - Moiré bandı hatası azalmıyor; kazanç tondan geliyor (%37).
  - Test verisi yerelde `data/tip2018_p256`, çıktılar `outputs/tip2018_classical`.
- **E3 (hibrit) — COMPLETED.** Öğrenilebilir Fourier filtresi (Custom FFT) + M3. Test TTA 27,67 dB, +8,02 dB (E1 +8,05); görüntülerin %48,2'sinde E1'den iyi; band metriği aynı. Gerçek veride nötr sonuç.
- **Rapor taslağı:** [docs/report/tip2018_report.md](docs/report/tip2018_report.md). Literatür değerleri ESDNet makalesi Tablo 2'den doğrulandı.
- **E2b (final hibrit) — RUNNING.** `tex_depth=3`, f = 56, `fourier_front=True`, 150k adım, `runs/TIP_E2b`, 0,245 s/adım. VAL: 15k +6,78, 20k +7,39 (E1 26k'da +7,15). Oturum 20k'dan sonra koptu, 21 Aralık'ta kaldığı yerden devam ettirildi.
- **Görsel paneller:** [python/tip_panels.py](python/tip_panels.py) yerelde CPU'da çalışır (girdi / klasik / M3 koşuları / hedef + yakınlaştırma + spektrum). Gerekenler: `best_ema.pt` (E1, E2b) ve E2b `test_metrics_tta.csv`.
- **E2b — STOPPED at 20k.** Colab oturumu 20k adımda bitti; ağırlıkları E4'ün başlangıcı oldu.
- **E4 (final hibrit) — COMPLETED · 22 Aralık 2026.** E2b mimarisi (7,6M); E2b'nin 20k `best_ema.pt` ağırlıklarından sıcak başlangıç + 100k adım (A100, 0,251 s/adım, PyTorch 2.14.1+cu130). Fourier maskesi için: başlangıç biası −4, 5× öğrenme oranı, yüksek frekans bandında yardımcı kayıp (`w_fourier=0.1`). `m3_tip` VERSION 2026-12-22b.
  - Test TTA: **29,47 dB, +9,82 dB, SSIM 0,883**, %0,33 gerileme; temiz girdiler +5,09 dB / %2,7 (ESDNet +5,31 / %2,6). TTA'sız 29,25 / +9,60.
  - Band: ton %96,46, moiré %65,91 (ESDNet %97,4 / %67,1).
  - **Fourier ablasyonu:** aynı checkpoint, filtre açık/devre dışı: +0,00001 dB. Yardımcı kayıp eğitim boyunca 0,0345'te sabit kaldı. Maske 0,25 devir/pikselin altında 1 (enerjinin %99'u), enerjinin %0,008'ini kaldırıyor. Girdi her frekansta hedeften daha az enerji içeriyor; çarpımsal (0,1) maske yardımcı olamıyor. Kazanç kapasite + eğitim süresinden.
  - Dosyalar: `outputs/tip2018_runs/TIP_E4` (+ `TIP_E1/best_ema.pt`), `checkpoints/e1_best_ema.pt`, `checkpoints/e4_best_ema.pt`; paneller `outputs/tip2018_panels`.
- **Teslim:** rapor/slaytlar `docs/report/final` (E4 ile güncellendi), teslim paketi `../MoireLab_teslim` (+ zip).
