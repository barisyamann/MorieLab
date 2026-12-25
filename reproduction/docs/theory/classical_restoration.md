# Klasik restorasyonun matematiksel modeli

## 1. Problem tanımı

Örnekleme ızgaralarının etkileşimi görüntüye periyodik enerji ekleyebilir. Moiré bileşeni, global durağan tepelerden görüntü içinde değişen bölgesel frekanslara kadar uzanır.

## 2. Matematiksel model

Eklemeli model G = I + n. Global yaklaşım, gözlenen G görüntüsünün merkezli spektrumuna gerçel, eşlenik simetrik bir maske uygular. Çarpımsal ve kırpılmış örneklerde model, gözlenen kalıntı düzeyinde kullanılır.

## 3. Kullanılan denklemler

| Bileşen | Model |
|---|---|
| Fourier motoru | Radix-2 kelebekleri E + W·O ve E − W·O. W = exp(−2πik/b). |
| Radyal arka plan | Merkezden uzaklık tam sayıya yuvarlanır. Halka içinde medyan, MAD, 1.4826·MAD ve ortalama hesaplanır. |
| Çok ölçekli artık | Her ölçekte R = log(1 + abs(F)) − medyan(F komşuluğu log genliği). Z = (R − median(R)) / max(1.4826·MAD(R), 0.05). |
| Hann | w[n] = 0.5 − 0.5·cos(2πn/(N−1)). İki eksende dış çarpım uygulanır. |
| Kesirli tepe | δ = (L₋₁ − L₊₁) / (2·(L₋₁ − 2L₀ + L₊₁)). Eğrilik negatif olmalı ve abs(δ) ≤ 0.5 olmalıdır. |
| Bölge eksenleri | c = Σwᵢxᵢ / Σwᵢ. Σ = Σwᵢ(xᵢ−c)(xᵢ−c)ᵀ / Σwᵢ. Özvektör yönü, özdeğerlerin karekökleri genişliği verir. |
| Eliptik notch | d² = (x′/σₓ)² + (y′/σᵧ)². Gaussian maskesi H = 1 − s·exp(−d²/2). Butterworth H = 1 − s/(1+d²ᵖ). |
| Örtüşen sentez | R(x) = Σ(wᵦ(x)·filteredBlockᵦ(x))/Σ(wᵦ(x)²). |
| Full-range BT.601 | Y = 0.299R + 0.587G + 0.114B, Cb = 0.5 + (B−Y)/1.772, Cr = 0.5 + (R−Y)/1.402. |
| Paralel füzyon | R = W·R_local + (1−W)·R_global, W = C_local / max(C_local + C_global, eps). |

## 4. Algoritma adımları

Spektral log genliği hesapla. Yerel ve radyal arka plan tahminini normalize et. Periyodik maksimumları ve eşleniklerini eşleştir. Yakın adayları bastır. Kesirli konum ve gerektiğinde bölge geometrisi hesapla. Maskeyi orijinal spektruma uygula. Yerel yöntemde blok tabanı çıkarılır, sentez penceresi öncesi geri eklenir ve Hann kareleriyle normalize edilir.

## 5. Pseudocode

~~~text
F = centered(customFFT(image))
A = robust_residual(F, config)
pairs = pair_and_suppress(A)
mask = symmetric_notches(pairs, region_geometry(A))
restored = customIFFT(unshift(F .* mask))
~~~

## 6. Girdi ve çıktı

Global giriş bir görüntü ve konfigürasyondur. Yerel giriş ek olarak blok boyutu ve örtüşme oranı alır. Çıktı restorasyon ve yöntem bazlı spektrum, maske, güven, tepe, bölge ve zaman ölçümleridir.

## 7. Hesaplama karmaşıklığı

P = M·N için FFT O(P(log M + log N)). w genişlikli medyan pencerenin sıralama üst sınırı O(P·w²·log(w²)). K tepe için maskeler O(KP). Yerel maliyet blok sayısıyla çarpılır.

## 8. Bellek karmaşıklığı

FFT O(P) uzamsal tampon kullanır. Plan önbelleği en fazla altı uzunluk ve 8192 noktalık planları tutar. Medyan arabelleği yaklaşık 2¹⁸ komşuluk örneğine dilimlenir. Yerel işlem bir blok ve tam boyutlu birikim tamponları kullanır.

## 9. Avantajlar

Eşlenik simetri gerçel sentezi, DC koruması ortalama spektral bileşeni ve periyodik uzaklık Nyquist çevresini korur. Çok ölçek ve lokal analiz farklı spektral geometrilere uyum sağlar. Ortak RGB skoru aday önerir ve her kanal kendi artık desteğine göre baskılanır.

## 10. Sınırlamalar

Periyodik doğal dokular benzer spektral özellikler taşıyabilir. Küçük bloklar daha yüksek uzamsal ve daha düşük frekans çözünürlüğü verir. Küçük bölgeler dairesel genişliğe döner. Güven skorları sezgisel ve normalize edilmiştir, olasılık olarak kalibre edilmemiştir.

## 11. Kontrollü sayısal örnek

~~~matlab
setup
[x,y] = meshgrid(0:63);
G = 0.5+0.2*cos(2*pi*(8*x+6*y)/64);
[R,d] = restore_moire_image(G,restoration_default_config('v3'));
disp(custom_mse(0.5*ones(64),R))
disp(d.DetectedPeaks{1})
~~~

Beklenen eşlenik frekanslar (8/64, 6/64) ve (−8/64, −6/64) noktalarıdır.

## 12. MATLAB implementasyonu ile ilişkisi

| Konu | İşlev |
|---|---|
| Özel FFT | custom_fft_plan, custom_fft_vectorized, custom_fft2 |
| Radyal ve çok ölçekli arka plan | estimate_radial_background, estimate_multiscale_background |
| Tepe ve güven | detect_moire_peaks_v2, refine_peak_subpixel, compute_peak_confidence |
| Yönlü/bölgesel maske | detect_spectral_regions, create_elliptical_notch_mask |
| Yerel FFT ve örtüşen sentez | pad_image_for_blocks, local_adaptive_moire_filter, reconstruct_overlap_add |
| Renk | custom_rgb2ycbcr, custom_ycbcr2rgb, fuse_channel_residuals |
| Global/yerel | fuse_global_local_results, hybrid_classical_moire_filter |

## 13. Unit test ve benchmark sonuçları

Kesirli tepe, Hann yayılımı, yönelim, FFT nümerik uyum, RGB ters dönüşümü ve WOLA sonuçları test_classical_extensions.m içinde sınanır. Kontrollü spektral ölçümler ayrı koşu dizinindedir. Ölçülen sonuçlar [geliştirme durumunda](../../DEVELOPMENT_STATUS.md) kayıtlıdır.

### İşlev bazında kullanım örnekleri

~~~matlab
% Dikdörtgen ve karmaşık görüntü için referans hata
X = reshape(sin(1:256) + 1i*cos(1:256),32,8);
F = custom_fft2(X,'vectorized');
max(abs(F-fft2(X)),[],'all')

% Radyal ve çok ölçekli artık
[L, params] = deal(log1p(abs(custom_fftshift2(custom_image_fft(G,'vectorized')))), ...
    advanced_moire_params());
valid = true(size(L));
[radial, rings] = estimate_radial_background(L);
[B, residual, score] = estimate_multiscale_background(L,valid,[3 7 15],'maximum');

% Nokta, bölge ve yönlü restorasyon için aynı giriş
c = restoration_default_config('v3');
c.parameters.useHannWindow = true;
c.parameters.maskType = 'directional';
[Rdir, directional] = restore_moire_image(G,c);
c.parameters.maskType = 'region';
[Rregion, region] = restore_moire_image(G,c);

% Alan bazlı restorasyon
c = restoration_default_config('v4');
c.blockSize = [32 64 128];
c.overlap = 0.5;
[Rlocal, local] = restore_moire_image(G,c);

% Tersinir renk dönüşümü ve ortak RGB desteği
rgb = repmat(G,1,1,3);
roundTrip = custom_ycbcr2rgb(custom_rgb2ycbcr(rgb));
c = restoration_default_config('v5');
c.parameters.channelFusion = 'confidence';
c.fusionMode = 'parallel';
[Rhybrid, hybrid] = restore_moire_image(rgb,c);
~~~

Yönlü yöntem, ana ekseni bölge kovaryansından alır. Bölgesel yumuşak maske normalize artık ağırlıklarına spektral düzlemde periyodik [1 2 1]/4 yumuşatma uygular. Maskelerin maksimum baskılama kuralı, kesişen eşlenik loblarda ikinci bir çarpanı önler. Yerel varsayılan, pencere başına tek 7×7 spektral arka plan kullanır. Global V5 kolu çok ölçekli arka planı kullanmaya devam eder. config.localOverrides kullanılarak yerel kolun spektral ölçekleri değiştirilebilir.
