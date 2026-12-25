# MSF_CRMD klasik hattın kapanışı · ton eğrisi aşaması, luma notch denemesi ve hata bütçesi

16 Aralık 2026. Bu çalışma klasik hattın son adımıdır. Mevcut MSF_CRMD kodu, katsayıları ve sonuçları değiştirilmedi. Yeni aşama `msf_crmd_restore` içinde açıkça seçilen bir seçenek olarak eklendi. Bütün seçimler yalnızca `data/real_full/train` (249 kare) üzerinde yapıldı. Validation (61 kare, 54 sahne) en sonda bir kez ölçüldü.

## 1. Neden bu adım: FHDMi'de hata nereden geliyor

Temiz referansı kullanan oracle ayrıştırması (61 validation karesi, [betikler](diagnostics/)):

| Referansla uydurulan düzeltme, moiré'ye dokunmadan | ΔPSNR |
|---|---:|
| Ham girdi | 17,78 dB |
| Kanal başına ofset | +3,5 dB |
| 3×3 renk matrisi + ofset | +5,0 dB |
| Kübik ton eğrisi | +6,0 dB |
| Ton eğrisi + yumuşak vinyet | +7,9 dB |
| Aynı ton modeli, train'de sabit uydurulup validation'a uygulanınca | +0,8 – +1,0 dB |

- Global renk düzeltmesinden sonra kalan hata enerjisinin yaklaşık %88'i luma, %12'si kromadır. Bütün kroma moiré'sini kusursuz silmek PSNR'ye yalnız ~+0,4 dB ekler. MoireOnly'nin +0,04 dB'si bu tavanın içindedir.
- Ton, beyaz dengesi ve pozlama farkı çekimden çekime değişir. Bu yüzden +5–6 dB hedefinin büyük kısmı FHDMi'de kör ton tahmini problemidir, desen filtresi problemi değildir.

## 2. Ton eğrisi aşaması (`photometric_model = 'tone'`)

Her kanal için `out_c = Σ_k hat_k(x_c)·θ_ck + Σ_{c'≠c} β·x_c' + Σ_j s_j(u,v)·(a_j + g_j·x_c) + d0 + d1·x_c + d2·x_c²` kullanılır. Model şu parçalardan oluşur:

- 13 düğümlü parçalı doğrusal eğri,
- kanallar arası terim,
- 5 tabanlı toplamsal ve çarpımsal vinyet alanı.

Bütün katsayılar, girdinin 8×8 blok ortalamalarından çıkarılan 45 global özelliğin (yüzdelikler, ortalama/std, kroma, karanlık/parlak oranları, 3×3 bölgesel luma) doğrusal ve karesel fonksiyonudur. Model ağırlıklarına göre doğrusal olduğundan piksel MSE'si ridge ile kapalı formda çözülür. Referans görüntü ve FFT kullanılmaz.

Seçim, train üzerinde 5 katlı CV ile yapıldı (seed 20261216). Skor: ortalama ΔPSNR − 2 × gerileme oranı (< −0,1 dB). Seçilen model: `full`, karesel özellikler, λ = 3. Aynı özellik ve CV ile kontrol varyantları:

| Görüntüye göre değişen kısım | CV ΔPSNR | CV gerileme |
|---|---:|---:|
| Yalnız DC (v2 DC dalının mantığı) | +1,77 dB | %18 |
| DC + vinyet | +1,78 dB | %19 |
| Yapılandırılmış eğri | +1,86 dB | %19 |
| **Tam eğri + vinyet (seçilen)** | **+1,94 dB** | **%17** |

Eğri biçimi DC'ye göre yalnız ~+0,17 dB ekledi. Asıl sınır, pozlamanın girdiden kör tahmin edilebilirliğidir. [CV tablosu](cv_selection.csv)

## 3. Validation sonucu (tek ölçüm)

| Yöntem | PSNR | ΔPSNR | Gerileme | ΔSSIM-Y | Ton-normalize ΔPSNR | Kroma hata bandı azalması |
|---|---:|---:|---:|---:|---:|---:|
| MSF MoireOnly (mevcut) | 17,82 | +0,041 | %1,6 | +0,0078 | +0,122 | %38,2 |
| Yalnız ton aşaması | 20,01 | +2,231 | %11,5 | +0,0221 | +0,416 | −%6,6 |
| **MSF + ton (Full_Tone)** | **20,07** | **+2,288** | **%11,5** | **+0,0291** | **+0,524** | **%28,8** |
| MSF Full (mevcut, DC) | 20,12 | +2,339 | %14,8 | +0,0257* | – | – |

\*Mevcut Full'un SSIM'i MATLAB `ssim` ile ölçüldü. Diğer satırlar `skimage` Gauss SSIM ile ölçüldü, birebir karşılaştırılamaz. MoireOnly satırının PSNR'si arşivdeki MATLAB sonucuyla en çok 4×10⁻⁷ dB farkla eşleşti. Ton-normalize PSNR yalnız tanı amaçlıdır: çıktıdan referansa en iyi 3×3 renk dönüşümü oracle ile uydurulur.

- **Eşli karşılaştırma (Full_Tone − Full):** −0,051 dB, sahne bootstrap %95 aralığı **[−0,297, +0,303]**. 31/61 karede yeni aşama daha iyi. Fark istatistiksel olarak ayırt edilemiyor.
- **Gerileme oranı:** %14,8'den %11,5'e indi.
- **Temiz girdi kontrolü:** ortalama 22,94 dB'den 24,82 dB'ye çıktı.
- **En kötü kare:** −1,85 dB'den −4,82 dB'ye kötüleşti. Daha esnek eğri, kör tahmin yanıldığında daha sert hata yapıyor.

**Karar:** Varsayılan Full davranışı (`'dc'`) değiştirilmedi. `'tone'`, gerileme oranı ve temiz kontrol önemli olduğunda açıkça seçilebilen bir seçenek olarak eklendi. Validation'a bakılarak hiçbir ayar değiştirilmedi.

## 4. Kroma güdümlü luma notch: olumsuz sonuç, eklenmedi

Her 512×512 Hann karosunda kroma spektrum tepeleri bulundu. Luma spektrumu yalnız bu bin'lerde ve luma'da da fazla enerji olduğunda, yerel arka plan seviyesine indirildi. 14 train karesinde (Aşama 1 çıktısı üzerinde) 3 ayarın hepsinde ton-normalize PSNR geriledi: −0,12 ile −0,16 dB, tek karede −0,77 dB'ye kadar. Bu sırada luma bant gücü %9–16 azaldı, dokunulan bin oranı yalnız %0,17–0,98 idi. Temiz girdilerde en düşük PSNR 27,4 dB. Sonuç: FHDMi'de kroma tepeleriyle çakışan luma enerjisinin büyük kısmı referansta da var, yani gerçek içerik (metin, arayüz deseni, doku). Yöntem eklenmedi. [Kayıt](../luma_notch/train_dev_results.log) · [Prototip](../../../python/classical/luma_notch.py)

## 5. Klasik hattın kapanış durumu

- **Kör klasik tavan:** FHDMi tam karede kör klasik zincir ~+2,3 dB'de doyuyor. DC, eğri ve vinyet varyantlarının hepsi CV'de +1,8–1,9 dB, validation'da +2,2–2,3 dB verdi. Tek kare bilgisinden çekime özgü pozlamayı daha iyi tahmin etmeden bu sınır aşılamaz.
- **Saf moiré bastırma:** Gözle görülen kroma moiré'si %38 azalıyor (MoireOnly). PSNR'ye katkısı yapısal olarak küçük.
- **Derin modelden beklenen:** Kalan fark, sahne içeriğini anlayan bir ton tahmini ve luma moiré ile içeriğin ayrılması. Bu M3 hibrit tasarımında ton dalı olarak ele alınmalı.

## Tekrar üretim

```bash
.venv/bin/python -m python.classical.fit_tone_curve            # train CV + dondurulmuş model
# Aşama 1 çıktıları: MATLAB msf_crmd_restore (MoireOnly), 16-bit TIFF olarak
.venv/bin/python -m python.classical.eval_tone_validation --stage1 <tiff_dizini>
```

```matlab
setup; addpath('outputs/classical_final')
[J, d] = restore_classical_release('ekran.png', 'full-tone');   % yeni seçenek
[J, d] = restore_classical_release('ekran.png', 'full');        % değişmedi
test_msf_crmd                                                    % 9/9
```

Dosyalar:
- [model](tone_curve_model.json)
- [MATLAB uygulaması](../../../matlab/classical/msf_crmd/msf_crmd_tone_curve.m)
- [parite fixture'ı](parity_fixture.mat) (MATLAB/Python farkı 7,8×10⁻¹⁶)
- [test kaydı](matlab_tests.log)
- [görüntü bazında metrikler](validation_metrics.csv)
- `train_normal_equations.pkl`: CV'yi yeniden koşmak için train önbelleği
