# V6 matematiksel yöntemleri

## Radyal istatistiksel tespit

Merkezlenmiş özel FFT spektrumu F için güç P = |F|² ve normalize frekans yarıçapı r = √(fx² + fy²) alınır. DC dışındaki örnekler yaklaşık birer FFT bini genişlikli halkalara ayrılır. Her halkada güç ve yarıçap medyanı kullanılır. log(P + ε) değerleri log(r + δ) üzerinde sağlam doğrusal regresyonla uydurulur. Başlangıç eğimi halka çiftlerinin medyan eğimidir. Huber ağırlıklı yeniden uydurma, uç halkaların etkisini sınırlar. Doğal güç modeli C/(r + δ)^β biçimindedir. Kullanılan yarıçap ofseti δ en küçük uzamsal boyutun tersidir.

R_stat, ölçülen log güçten modelin log gücü çıkarılarak bulunur. Radyal ve yerel medyan artıkları ayrı ayrı medyan ve MAD ile normalize edilir. Son skor w·Z_local + (1−w)·Z_stat biçimindedir. Örneğin Z_local = 8, Z_stat = 4 ve w = 0,5 için skor 6’dır. Minimum frekans, yerel maksimum, eşlenik eşleme ve tepe aralığı denetimleri mevcut tepe seçicisinde uygulanır. Yeterli halka bulunmadığında yerel skor kullanılır. Uydurma yaklaşık bir doğal görüntü modelidir. Güçlü ve düzenli doğal dokular da aykırı görünebilir.

MATLAB uygulaması fit_natural_spectrum ve detect_statistical_moire_peaks fonksiyonlarındadır. P spektral piksel, K kullanılabilir halka sayısı, B medyan pencere genişliği olsun. Radyal ağırlıklar O(K²) başlangıç eğimi ve sabit sayıda O(K) doğrusal uydurma gerektirir. Yerel medyanın taşınabilir yolu O(P·B²) komşuluk değeri işler. Fourier tabanlı çalışma dizileri O(P) bellek kullanır. MATLAB dilimli median yolu ve varsa yerel median çekirdeği mevcut uygulamadan gelir.

## Spektral katsayı düzeltmesi

Bir frekans bölgesinin komşu katsayılarının genliği periyodik koordinatlarla toplanır. Şüpheli maskenin tamamı, eşleniği ve DC örneği komşu tahmininden çıkarılır. En az üç güvenilir örnekle B medyanı hesaplanır. Yetersiz komşulukta katsayı korunur. A gözlenen genlik ve W birim aralıktaki maske ağırlığı olmak üzere yeni genlik A′ = (1−W)A + W·min(A,B).

Örneğin A = 10, B = 3 ve W = 0,5 için yeni genlik 6,5 olur. Uygulama F’yi A′/A oranıyla çarpar. Böylece gözlenen faz korunur ve hiçbir katsayının genliği artmaz. Eşlenik kazançlar eşitlenir, Nyquist öz-eşlenik katsayıları gerçek tutulur ve DC korunur. Özel IFFT sonrasında sanal kalıntı denetlenir. Gözlenen fazın korunması temiz görüntünün gerçek fazının bulunduğu anlamına gelmez.

estimate_clean_spectral_magnitude ve apply_spectral_reconstruction bu adımları uygular. S şüpheli bin ve r pencere yarıçapı için median hesabı S adet en çok (2r+1)² örnekli küçük komşuluk kullanır. Spektrum ve maske O(P) bellek tutar.

## Güven kontrollü yerel FFT

Mevcut blok çıkarma, Hann pencereleme ve ağırlıklı örtüşme-toplama kullanılır. Yerel frekans çevrim/piksel olarak saklanır. 0,125 çevrim/piksel ve 64 piksel için merkez uzaklığı 8 bindir. Yakın dört blok arasındaki uygunluk eşlenik işareti ve Nyquist sarımını hesaba katar. Bir bloğun güveni, yerel tepe skoru ve tahmini çıkarılan spektral enerjiyle sınırlanır. Yakın blok uygunluğu ek ağırlık sağlar. Güvenilir global tepeler yerel aramada küçük bir skor artışı sağlayabilir. Yerel skorun kendi başına yeterli olması gerekir.

Hann ağırlıklarının kareleriyle birleştirilen blok güveni W, R = G − W·(G − R_local) formülüne girer. G = 0,8, R_local = 0,4 ve W = 0,25 için R = 0,7 olur. W = 0 olduğunda giriş aynen korunur. Yerel blok ara çıktıları kırpılmadan birleştirilir. conservative_local_filter, compute_neighbor_frequency_confidence ve mevcut yerel FFT uygulaması bu kolu oluşturur. B×B boyutunda K blok için K adet FFT ve kısa komşuluk denetimi gerekir. Sentez dizileri görüntü büyüklüğüyle ölçeklenir. Blok FFT’nin frekans çözünürlüğü ve doğal dokulardaki tutarlı tepeler bu yaklaşımı sınırlar.
