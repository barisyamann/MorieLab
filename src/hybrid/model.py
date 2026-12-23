"""Yöntem 3: Hibrit Fourier-CNN (final model, E4).

CNN'in (src/cnn/model.py, derin doku ağıyla) önüne görüntüye özel, öğrenilebilir bir frekans maskesi
konur:

    x --kendi FFT'miz--> X --FrequencyCNN(log|X|)--> maske m in (0,1) --> X*m --IFFT--> x'
    çıktı = tone(x') + TextureNet(x', tone(x'), g)

Maske Hermit simetrik yapılır (çıktı gerçel kalır) ve DC katsayısı korunur (ortalama parlaklık
değişmez). Bütün dönüşümler src/hybrid/custom_fft.py içindeki türevlenebilir radix-2 FFT ile yapılır
(torch.fft kullanılmaz), bu yüzden kayıp maskeyi üreten ağa kadar geri yayılır.
"""
from __future__ import annotations

from ..cnn.model import MoireCNN
from .learnable_fourier import LearnableFourierFilter


class HybridFourierCNN(MoireCNN):
    def __init__(self, features=56, knots=16, tex_depth=3, fourier_features=16, fourier_init_bias=-4.0):
        super().__init__(features, knots, tex_depth)
        self.fourier = LearnableFourierFilter(3, fourier_features, initial_bias=fourier_init_bias)
        self.fourier_bypass = False   # True -> filtre atlanır (ablasyon: maske ne kadar katkı veriyor?)
        self.last_filtered = None     # son ileri geçişte filtrelenmiş görüntü (yardımcı kayıp için)
        self.last_mask = None         # son ileri geçişte öğrenilen maske [B,3,H,W], FFT sırasında

    def prefilter(self, x):
        if self.fourier_bypass:
            return x
        H, W = x.shape[-2:]
        if (H & (H - 1)) or (W & (W - 1)):
            raise ValueError(f"radix-2 FFT için kenarlar 2'nin kuvveti olmalı, verilen: {H}x{W}")
        x, det = self.fourier(x.float(), return_details=True)
        self.last_filtered, self.last_mask = x, det["mask"]
        return x
