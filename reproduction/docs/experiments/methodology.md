# Deney protokolü

## Alpha kayıtları

İki arşiv koşusu aynı Gaussian V1 yapılandırması ve 48 validation çifti kullanır. Coarse koşuda 7 alpha × 48 çift ve 14 temiz kaynak değerlendirmesi vardır. Fine koşuda 9 alpha × 48 çift ve 18 temiz kaynak değerlendirmesi vardır. Alpha 5 ve 6 iki koşuda ortaktır. Birleşik tarama bu konfigürasyonları tekrar hesaplamaz. Tarihsel çalışma süreleri kendi koşularına aittir.

## Parametre seçimi

İlk koordinatlar alpha ve yerel arka plan penceresidir. Tepe ve notch koordinatları tek tek değiştirilir. Full profilde ikinci geçiş yapılır. Gaussian ve Butterworth ayrı dallardır. Dengeli aday için precision ≥ 0.90, temiz ortalama SSIM ≥ 0.99 ve bozulan çift oranı ≤ %5 gerekir. Uygun adaylar PSNR, F1 ve süre sırasıyla değerlendirilir. Pareto tablosu bütün adayları ölçülen hedefler üzerinden karşılaştırır.

## Ölçümler

- Frekans doğruluğu kapsamı single, multi, color ve off-bin modelleridir. Bu kapsam, önceki üç modelli tespit benchmark’ından farklıdır.
- Nokta frekansı etiketi bulunan örneklerde oracle kullanan üç klasik notch ayrı raporlanır. Aynı örnek alt kümesi üzerindeki kör sonuçlar point_model_comparison.csv dosyasındadır.
- SSIM ve PSNR bilinen temiz çiftlerle hesaplanır. Fourier süre benchmark’ında sıcak çalıştırmadan sonra medyan ve dağılım alınır.
- MoireProjectionRemaining rekonstrüksiyon kalıntısının gözlenen sentetik kalıntı doğrultusundaki katsayısıdır. Kenar ve krominans hata metrikleri doğal yapı kaybını takip eder.
- Dataset V2'nin validation ve test split’lerinde sırasıyla iki ve üç bağımsız kaynak bulunur. Sonuçlar pilot niteliktedir.

## Çalışma belleği ve süre

Dilimli MATLAB median yolu tam komşuluk dizisinin tüm görüntüde eşzamanlı ayrılmasını engeller. İsteğe bağlı Apple Silicon MEX bileşeni sıralı spektral örneklerden bir sıra indeksi çıkarır ve periyodik komşuluğun sıra histogramını pencere kaydıkça günceller. Medyan, histogramdaki orta sıra istatistiğidir. Bileşen, aynı spektrum ve pencere boyutu için MATLAB ve referans hesapla bit düzeyinde eşleşecek şekilde test edildi. Platforma uygun MEX bulunmuyorsa sınırlı arabellekli MATLAB yolu kullanılır. Kendi MATLAB kurulumuna göre derlemek için build_spectral_median_mex çağrısı kullanılabilir.

Fourier ters dönüşüm toleransı, FFT doğruluğu, medyan eşdeğerliği ve restorasyon süresi ayrı ölçümlerdir. Sonuç tablolarındaki RAM değerleri geçici diziler için tahmindir. MATLAB sürecinin toplam resident bellek tüketimi ölçülmemiştir.

## Paralel yürütme

prepare_classical_experiment, yöntemler ve veri imzasını bir MAT dosyasına yazar. run_classical_experiment_worker yalnızca atanan görüntü kimliklerini işleyip atomik checkpoint yazar. Tüm işçiler döndükten sonra run_classical_pipeline saklanan ölçümleri birleştirir. Aynı görüntü kimliğini eşzamanlı çalıştıran işçileri aynı koşu dizinine yönlendirmeyin.
