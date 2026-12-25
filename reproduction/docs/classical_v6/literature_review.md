# Literature review

## Sur and Grédiac (2015)

The work detects periodic and quasi-periodic noise in the frequency domain using the expected power spectrum of natural images. The authors split the image into windowed, overlapping patches, compute the mean power spectrum, fit it to a radial power law and mask coefficients that are statistical outliers relative to the expected spectrum. The work also studies a source-separation approach for subtracting the estimated noise. [Author's full text](https://members.loria.fr/FSur/articles/sur15automated.pdf#page=2) · [ARPENOS software page](https://members.loria.fr/FSur/software/)

MoireLab applies robust regression to the ring medians of a single centred spectrum. The radial residual can be combined with the existing local median residual. The estimator, residual combination, local peak selection and mask geometry of the MoireLab variant are independent of the ARPENOS implementation.

## Varghese (2016)

The work marks periodic noise peaks in the frequency domain of the image with an adaptive threshold function. It studies correcting the marked coefficients and recovering the image with the inverse transform. The publisher abstract, the author's distribution page and equations 3–15 of the open text were reviewed. The MATLAB Central archive request returned 404. The independent ATBF adaptation was written from these equations and labelled separately in the literature sub-experiment. [Publisher abstract](https://www.sciencedirect.com/science/article/pii/S1434841116309414) · [Author's MATLAB distribution](https://www.mathworks.com/matlabcentral/fileexchange/74412-adaptive-threshold-based-frequency-domain-filter)

The independent ATBF variant applies a 5×5 Laplacian, ring-wise thresholding from the centre outwards and a 3×3 previous-neighbour minimum. It uses the custom FFT, a multi-channel implementation and magnitude multipliers for Hermitian symmetry.

The V6 variant takes a periodic neighbourhood median from outside the conjugate suspect regions and reduces the magnitude towards this value. It keeps the observed phase of the complex coefficient. The same blind detector is used in the Gaussian and Butterworth comparisons.

These two works are built on general periodic and quasi-periodic noise. For this reason, MoireLab's synthetic and real screen-capture measurements are evaluated separately.
