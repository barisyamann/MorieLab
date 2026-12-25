# Limitations and future work

The radial power law is an approximate summary of the natural-image spectrum. Fabric, architectural textures and regular lines of text can also produce spectral peaks. Recurrence in neighbouring blocks does not by itself separate natural periodic texture. This is why local confidence and the removed-energy range are used together.

The neighbouring-coefficient median approximates the true magnitude of the clean image. Because the corrupted phase of the coefficient is used, phase errors and broadband degradations can remain. As blocks get smaller, the local frequency resolution drops. Even when the correct cycles/pixel value of a global peak is known, separating it from nearby natural frequencies in a small block can become harder.

Dataset V3 contains 50 distinct natural sources and is split by source. Synthetic degradations are limited in how well they represent the optical, sensor and alignment effects of real screen-camera pairs. The scope of the real-data results is given separately in the experiment report.

A possible future work is to compare learnable Fourier filters with the classical magnitude correction using the same source split and preservation metrics.
