# Literatür incelemesi

## Sur ve Grédiac (2015)

Çalışma, doğal görüntülerin beklenen güç spektrumunu kullanarak periyodik ve yarı periyodik gürültüyü frekans alanında saptıyor. Yazarlar görüntüyü pencereli ve örtüşen yamalara bölüyor, ortalama güç spektrumunu hesaplıyor, radyal güç yasasına uyduruyor ve beklenen spektruma göre istatistiksel aykırı katsayıları maskeliyor. Çalışma ayrıca tahmin edilen gürültünün geri çıkarılması için kaynak ayrımı yaklaşımını inceliyor. [Yazarın tam metni](https://members.loria.fr/FSur/articles/sur15automated.pdf#page=2) · [ARPENOS yazılım sayfası](https://members.loria.fr/FSur/software/)

MoireLab, tek merkezlenmiş spektrumun halka medyanlarına sağlam regresyon uyguluyor. Radyal artık, mevcut yerel medyan artığıyla birleştirilebiliyor. MoireLab varyantının tahmincisi, artık birleştirme, yerel tepe seçimi ve maske geometrisi ARPENOS uygulamasından bağımsızdır.

## Varghese (2016)

Çalışma, periyodik gürültü tepelerini görüntünün frekans alanında adaptif bir eşik fonksiyonuyla işaretliyor. İşaretli katsayıları düzeltmeyi ve ters dönüşümle görüntüyü yeniden elde etmeyi inceliyor. Yayıncı özeti, yazarın dağıtım sayfası ve açık metindeki 3–15 numaralı denklemler incelendi. MATLAB Central arşiv isteği 404 döndü. Bağımsız ATBF uyarlaması bu denklemlerden yazıldı ve literatür alt deneyinde ayrı etiketlendi. [Yayıncı özeti](https://www.sciencedirect.com/science/article/pii/S1434841116309414) · [Yazarın MATLAB dağıtımı](https://www.mathworks.com/matlabcentral/fileexchange/74412-adaptive-threshold-based-frequency-domain-filter)

Bağımsız ATBF varyantı 5×5 Laplasyen, merkezden dışa halkasal eşikleme ve 3×3 önceki komşu minimumunu uygular. Özel FFT, çok kanallı uygulama ve Hermit simetrisi için genlik çarpanları kullanır.

V6 varyantı, eşlenik şüpheli bölgelerin dışından periyodik komşuluk medyanı çıkarıp genliği bu değere doğru azaltıyor. Karmaşık katsayının gözlenen fazını koruyor. Gaussian ve Butterworth karşılaştırmalarında aynı blind detector kullanılıyor.

Bu iki çalışma genel periyodik ve yarı periyodik gürültü üzerine kuruludur. MoireLab’in sentetik ve gerçek ekran çekimi ölçümleri bu nedenle ayrı değerlendirilir.
