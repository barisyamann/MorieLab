# Klasik sistem mimarisi

restore_moire_image(I,config) normalize görüntüyü alır ve [R,details] üretir. Yapılandırma restoration_default_config(algorithm) ile oluşturulur. MATLAB arayüzü görüntü dosyası da kabul eder. Uygulanamayan ortak ayrıntı alanları boş veya NaN döner.

| Yöntem | Normal çağrı | İşlem |
|---|---|---|
| V1 | adaptive_moire_filter | Tarihsel dairesel notch |
| V1 FFT | adaptive_moire_filter_optimized | V1 tespiti, vektörize dönüşüm |
| V2/V3 | advanced_moire_filter | Global tespit, seçilebilir maske |
| V4 | multiscale_local_filter | Hann analizi, örtüşen sentez |
| V5 | hybrid_classical_moire_filter | Global, yerel, iki sıralı, paralel veya otomatik |

Yerel yöntemde blok tepe bilgileri, yönelimleri ve birikim ağırlıkları saklanır. Global ve paralel sonuçlarda global spektrum erişilebilirdir. Sıralı füzyon iki kez baskılama yapabildiği için ayrı bir deney koşuludur. Paralel füzyon iki adayı kaynak görüntüden hesaplar ve aynı piksel ağırlığını bütün renk kanallarına uygular.

## Fourier yolu

1. Görüntünün alt ve sağını ikinin kuvvetine sıfırla doldur.
2. Uzamsal eksenlerde önbellekli radix-2 kelebekleri kullan.
3. DC bileşeni merkezde olacak şekilde spektrumu kaydır.
4. Tespiti orijinal veya Hann pencereli spektrumdan yap.
5. Gerçel ve eşlenik simetrik maskeyi orijinal spektruma uygula.
6. Eşlenik FFT özdeşliğiyle IFFT al, padding kesitini çıkar ve sonuç aralığını sınırla.

clear_fourier_cache FFT planlarını, frekans ızgaralarını ve aktif validation önbelleğini sıfırlar. MATLAB FFT fonksiyonları referans benchmark ve doğrulama kodlarında kullanılır. Yeni algoritmalar toolbox tespit, filtre ve renk dönüşümleri kullanmaz.

## Veri ve deneyler

Dataset V2, 14 farklı kaynağı train 9, validation 2 ve test 3 olacak şekilde böler. Sekiz model ve üç seviye 336 görüntü çifti üretir. Bir kaynak yalnızca tek split’te bulunur. Sentetik parametreler değerlendirme ve oracle benchmark işlevlerindedir. Pipeline görüntü ve sabit yapılandırma alır. Validation seçiminin ardından yöntem konfigürasyonları ölçümlerden önce MAT dosyasında saklanır.

run_adaptive_optimization aday parametrelerini JSON anahtarına dönüştürür, her adayı atomik MAT checkpoint ile kaydeder ve tekrarları eler. Başarı oranı eşiği ±0.001 dB'dir. İki PSNR değeri sonsuzsa değişim sıfırdır. Frekans eşleştirmesi iki bin toleranslı ve kanal bazındadır. Spatial, curved ve localized sonuçları ΔPSNR, ΔSSIM ve kalıntı projeksiyonu üzerinden incelenir.
