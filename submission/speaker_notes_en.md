# MoireLab — English Speaker Notes (B1–B2 Level, with Pronunciations)

**Target pace:** ~10 minutes for Slides 1–16 (~35 seconds per slide) + Slide 17 for Q&A.  
**Note:** Parentheses `( ... )` show how to say numbers, units, and formulas out loud.

---

## Slide 1 — Cover: MoireLab
Hello everyone, I am Barış Yaman. Today I will present my CENG471 *(C-E-N-G four seventy-one)* project, **MoireLab**. The project is about removing moiré *(mwa-ray)* patterns from screen photos.  
In this project, I wrote my own 2-D *(two-D)* Fourier transforms from scratch. Then I compared three methods using the same metrics: classical frequency filtering, a CNN baseline, and a hybrid model with a learnable frequency filter.  
On the right, you can see a real TIP2018 *(T-I-P twenty-eighteen)* example. Our final hybrid model increases PSNR *(P-S-N-R)* from 15.95 dB *(fifteen point nine five decibels)* to 33.33 dB *(thirty-three point three three decibels)* and removes the coloured stripes.

---

## Slide 2 — 01 / The Image Processing Problem: What Are We Trying to Remove?
First, why do we see moiré *(mwa-ray)* patterns when we take a photo of a screen?  
A screen has a regular grid of subpixels, and a camera has a regular Bayer *(bay-er)* colour filter grid. When these two grids overlap during sampling, 2-D *(two-D)* aliasing *(ay-lee-uh-sing)* happens. The difference between their frequencies, $|f_1 - f_2|$ *(the absolute value of f one minus f two)*, creates wide, colourful stripes in the photo.  
This is hard to fix because we have two goals at the same time: we want to remove the stripes and fix the colours, **without** making the real image details blurry.

---

## Slide 3 — 02 / Benchmark Datasets: Ground Truth
To train and test all methods fairly, I used three datasets.  
Our main dataset is **TIP2018** *(T-I-P twenty-eighteen)*. We trained CNN E1 *(E-one)* and Hybrid E4 *(E-four)* from scratch on **115,928** *(one hundred fifteen thousand, nine hundred twenty-eight)* clean training pairs. We used **2,331** *(two thousand, three hundred thirty-one)* pairs for validation, and tested on all **11,851** *(eleven thousand, eight hundred fifty-one)* official test images at 256×256 *(two fifty-six by two fifty-six)* size.  
We also used a synthetic BSDS500 *(B-S-D-S five hundred)* dataset (720 / 240 / 240 *(seven twenty, two forty, two forty)*) to develop Classical V6 *(V-six)*, and a small FHDMi *(F-H-D-M-i)* subset (249 train / 61 validation *(two forty-nine train, sixty-one validation)*) to tune our real-photo classical filter.  
Every method uses the exact same metric code. Classical MSF_CRMD *(M-S-F C-R-M-D)* and all edge metrics are tested on the same **1,186** *(one thousand, one hundred eighty-six)* images — every tenth image of the test set.

---

## Slide 4 — 03 / Custom Fourier Transform (M0)
Since this is an image processing course, I did not use built-in `fft2` *(F-F-T two)* or `torch.fft` *(torch dot F-F-T)* inside my restoration methods.  
Instead, I wrote a separable 2-D *(two-D)* radix-2 *(radix-two)* FFT from scratch in both MATLAB and PyTorch.  
It works in two steps: first we run a 1-D *(one-D)* FFT on every row using bit-reversal and butterfly steps with $W_N^k$ *(W sub N to the k)*, and then we run it on every column. This lowers the cost from $O(N^3)$ *(big-O of N cubed)* to $O(N^2 \log N)$ *(big-O of N squared log N)*.  
I checked our PyTorch FFT against `torch.fft2`: the maximum error is only $1.5 \times 10^{-5}$ *(one point five times ten to the minus five)*, and the roundtrip error is $4.8 \times 10^{-7}$ *(four point eight times ten to the minus seven)*. Also, because images are real, any frequency filter must keep Hermitian *(her-mee-shun)* symmetry, $F(-u,-v) = \overline{F(u,v)}$ *(F of minus u, minus v equals the conjugate of F of u, v)*, so the output stays real.

---

## Slide 5 — 04 / Frequency-Domain Filters
Before we look at the classical methods, let's check one important rule about frequency filters.  
If we use an ideal filter with a sharp cutoff, it creates ringing lines around sharp edges in the image.  
As you can see in Figure 3.1 *(three point one)*, smooth filters like Gaussian and Butterworth *(butter-worth)* avoid this ringing problem. To remove specific moiré peaks, we use a symmetric Gaussian notch pair, $H_{\text{notch}} = [1 - H_{\text{lp}}(D_+)][1 - H_{\text{lp}}(D_-)]$ *(H notch equals one minus H low-pass of D plus, times one minus H low-pass of D minus)*, placed at $(\pm u_0, \pm v_0)$ *(plus or minus u zero, plus or minus v zero)*.

---

## Slide 6 — 05 / Classical Method · Synthetic V6 (M1)
Our first method, Classical V6 *(V-six)*, removes narrow synthetic moiré automatically using our custom FFT.  
It has three steps. First, it fits a $1/f^\beta$ *(one over f to the beta)* curve, $P(r) \approx C / (r + \delta)^\beta$ *(P of r is about C over r plus delta to the beta)*, to model how normal image frequencies drop.  
Second, it compares each frequency point to its local median $B$. Real edges spread across lines in the spectrum, while synthetic moiré creates sharp, isolated peaks.  
Third, instead of setting peaks to zero — which causes ringing — it softly lowers the extra magnitude $A$ toward $B$ using $A' = (1 - W)A + W \min(A, B)$ *(A prime equals one minus W times A, plus W times the minimum of A and B)*. The phase is never changed, so edges stay in the right place.  
On 240 *(two hundred forty)* synthetic images, V6 adds +5.56 dB *(plus five point five six decibels)* PSNR. On clean images, it gives 0.999997 *(zero point nine nine nine nine nine seven)* SSIM, so it does not hurt clean photos.

---

## Slide 7 — 06 / Classical Method · Real Photos (M2 · MSF_CRMD)
Real screen photos are much harder because the stripes are wider, colourful, and change across the image. For real photos, I built MSF_CRMD *(M-S-F C-R-M-D)* in MATLAB using our custom FFT.  
First, we convert RGB *(R-G-B)* to YCbCr *(Y-C-b-C-r)*. Looking at the four images at the top, colour moiré is very strong in the Cb *(C-b)* and Cr *(C-r)* colour channels, while luminance Y keeps the clear edges.  
We split the image into 512×512 *(five twelve by five twelve)* tiles with a 2-D Hann *(hahn)* window and 50% *(fifty percent)* overlap to prevent edge artifacts.  
In each frequency ring, we apply a 3×3 *(three by three)* Wiener *(vee-ner)* filter trained on FHDMi, without touching the DC *(D-C)* brightness value.  
After the inverse FFT, a guided filter uses Y to sharpen the Cb and Cr colour edges, and an edge guard protects clean Y edges. Optional Stage 2, Full DC, adds global colour and vignette *(vin-yet)* correction.

---

## Slide 8 — 07 / Frequency-Band Diagnostic
When we tested MSF_CRMD on real TIP2018 photos, pure frequency filtering (MoiréOnly) changed PSNR by −0.02 dB *(minus zero point zero two decibels)*, and Full DC gave +1.29 dB *(plus one point two nine decibels)*.  
To find out why, I split the error energy on all 11,851 *(eleven thousand, eight hundred fifty-one)* TIP2018 test images at 0.02 *(zero point zero two)* cycles per pixel.  
We found that **79.4%** *(seventy-nine point four percent)* of the error is in the low-frequency band — which is brightness, white balance, colour shift, and vignetting. Only **20.6%** *(twenty point six percent)* is in the high band, where moiré mixes with real texture.  
Even an oracle tone fix can reach +7.66 dB *(plus seven point six six decibels)*, while simple classical regression only gets +1.29 to +3.66 dB *(plus one point two nine to plus three point six six decibels)*. This explains why we need a CNN next.

---

## Slide 9 — 08 / How We Used CNN (MoireCNN · E1)
So why did we use a CNN, and how did we build it?  
Instead of using a standard black-box CNN, I designed **MoireCNN** around the two problems we just found.  
First, a small 144×256 *(one forty-four by two fifty-six)* copy of the image gives a global lighting vector $g$. **ToneHead** uses $g$ to apply three clear image-processing steps: a 3×3 *(three by three)* colour matrix, a 16-point *(sixteen-point)* smooth tone curve for each channel, and a vignetting grid.  
Second, **TextureNet** looks at both the input $x$ and the tone-fixed image $T(x)$ *(T of x)*, and predicts **only** the remaining detail fix $r_\theta$ *(r theta)*. So the final output is $\hat{x} = T(x) + r_\theta$ *(x hat equals T of x plus r theta)*.  
You can see this at the bottom: ToneHead fixes the yellow colour and brightness first, and then TextureNet removes the stripes. Trained on TIP2018 with 4-flip TTA *(four-flip T-T-A)*, this 2.8M-parameter *(two point eight million)* model improves PSNR by +8.05 dB *(plus eight point zero five decibels)* to 27.70 dB *(twenty-seven point seven zero decibels)*.

---

## Slide 10 — 09 / Alternative CNN Models
You might ask: couldn't we just use other published CNN models?  
Yes — there are strong published models on TIP2018, like DMCNN *(D-M-C-N-N)* at 26.77 dB *(twenty-six point seven seven decibels)*, MBCNN *(M-B-C-N-N)* at 30.03 dB *(thirty point zero three decibels)*, and ESDNet *(E-S-D-Net)*, which got 29.81 dB *(twenty-nine point eight one decibels)* with 5.9M *(five point nine million)* parameters in our test.  
We built our own MoireCNN for two reasons: it clearly separates colour/tone correction from moiré removal, and it lets us plug in our custom differentiable 2-D FFT filter right in front of the CNN to test its effect. Even so, our final hybrid model reaches 29.47 dB *(twenty-nine point four seven decibels)* — only 0.34 dB *(zero point three four decibels)* behind ESDNet, and slightly higher in SSIM: 0.883 *(zero point eight eight three)* versus 0.881 *(zero point eight eight one)*.

---

## Slide 11 — 10 / Core Contribution: What We Added to the CNN (Hybrid E4)
So what did I add to the CNN to make our final **Hybrid E4** *(E-four)* model?  
We did this in three steps. Starting from E1 *(E-one)*, in E3 *(E-three)* I added our custom differentiable 2-D FFT and a tiny 5.5k-parameter *(five point five thousand)* `FrequencyCNN` before the CNN. It reads the log spectrum $\log|X|$ *(log magnitude of X)* and predicts a mask $m(u,v) \in (0,1]$ *(m of u, v between zero and one)* for each image. We compute $x_f = \text{IFFT}(m \odot \text{FFT}(x))$ *(x sub f equals inverse F-F-T of m times F-F-T of x)*. We keep Hermitian symmetry, $m(-u,-v) = m(u,v)$ *(m of minus u, minus v equals m of u, v)*, so the output is real, and we fix $m(0,0) = 1$ *(m of zero, zero equals one)* so brightness does not change.  
Then, for Hybrid E4, I made `TextureNet` deeper — from 2 scales to 3 scales (7.6M *(seven point six million)* parameters) so it can see the whole image. I also warm-started from our E2b *(E-two-b)* weights and added a high-frequency loss for the mask.  
At the bottom, you can see each step: the FFT spectrum, the learned mask, the image after inverse FFT, and the final clean output.

---

## Slide 12 — 11 / Main Benchmark · TIP2018
Here are the main PSNR results on all 11,851 *(eleven thousand, eight hundred fifty-one)* TIP2018 test images with 4-flip TTA.  
The raw input is 19.65 dB *(nineteen point six five decibels)*. Classical MSF_CRMD reaches 20.94 dB *(twenty point nine four decibels)*. CNN E1 reaches 27.70 dB *(twenty-seven point seven zero decibels)*, and our final **Hybrid E4** reaches **29.47 dB** *(twenty-nine point four seven decibels)*. That is a +9.82 dB *(plus nine point eight two decibels)* gain over the input, and +1.77 dB *(plus one point seven seven decibels)* over CNN E1.  
It is only 0.34 dB *(zero point three four decibels)* behind ESDNet (29.81 dB *(twenty-nine point eight one)*), and its SSIM is slightly better: 0.883 *(zero point eight eight three)* versus 0.881 *(zero point eight eight one)*.

---

## Slide 13 — 12 / Edge Preservation & Mask Ablation
PSNR alone does not show if edges stayed sharp. So on the shared 1,186 *(one thousand, one hundred eighty-six)* images, we also tested Prewitt *(prew-it)* GMSD *(G-M-S-D)*, Sobel *(so-bel)* GER, and Sobel Edge F1 *(F-one)*.  
On the left, Hybrid E4 gets the best score in every column: lowest GMSD at 0.0419 *(zero point zero four one nine)*, GER at 0.887 *(zero point eight eight seven)*, and highest Edge F1 at 0.950 *(zero point nine five zero)*.  
On the right, I want to share an honest test result. When we turn off the Fourier mask in E4 without TTA, PSNR changes by only 0.000013 dB *(zero point zero zero zero zero one three decibels)*. Why? Because in TIP2018 photos, the input often has less high-frequency energy than the clean target — and a mask between 0 and 1 can only reduce energy, not boost it. Also, same-size Hybrid E3 gets 27.67 dB *(twenty-seven point six seven)*, almost the same as E1 (27.70 dB *(twenty-seven point seven zero)*). So E4's +1.77 dB *(plus one point seven seven decibels)* jump comes from the deeper network and longer training together.

---

## Slide 14 — 13 / Visual Comparison
Let's look at a real TIP2018 example, image 00005041 *(five zero four one)*, with zoomed crops below.  
The input at 15.95 dB *(fifteen point nine five decibels)* has strong coloured stripes and a colour tint. Classical Full DC improves it slightly to 16.55 dB *(sixteen point five five decibels)*, but the stripes are still there.  
CNN E1 jumps to 29.74 dB *(twenty-nine point seven four decibels)* and cleans most of the stripes. **Hybrid E4** reaches **33.33 dB** *(thirty-three point three three decibels)* — the stripes are gone, and the small details around the eye stay very sharp.

---

## Slide 15 — 14 / Live Demonstration
I also made a local web demo (`app.py` / `Start_Demo.command`) that runs directly on CPU without a GPU.  
Here on bird sample 00006367 *(six three six seven)* with 4-flip TTA, PSNR goes from 15.56 dB *(fifteen point five six)* at the input, to 17.98 dB *(seventeen point nine eight)* classical, 29.40 dB *(twenty-nine point four zero)* CNN E1, and 30.67 dB *(thirty point six seven decibels)* for Hybrid E4 — keeping both the bird and the grass clean.  
*(If there is time, open `http://127.0.0.1:7860`, pick sample `00006367`, click Run, and show the spectrum, learned mask, ToneHead output, and PSNR table.)*

---

## Slide 16 — 15 / Conclusion: Key Findings & Next Steps
To wrap up our main points:  
We built and verified our own radix-2 FFT in MATLAB and PyTorch (max error $1.5 \times 10^{-5}$ *(one point five times ten to the minus five)*).  
Classical V6 works very well on synthetic peaks (+5.56 dB *(plus five point five six decibels)*), while real TIP2018 photos have 79.4% *(seventy-nine point four percent)* low-frequency colour and brightness error.  
Splitting our CNN into `ToneHead` and `TextureNet` adds +8.05 dB *(plus eight point zero five decibels)* on real photos, and Hybrid E4 reaches 29.47 dB *(twenty-nine point four seven decibels)*, 0.883 *(zero point eight eight three)* SSIM, and 0.950 *(zero point nine five zero)* Edge F1. We also showed honestly that a global attenuation-only mask adds only about 0.000013 dB *(zero point zero zero zero zero one three decibels)* by itself.  
For future work, we want to run an equal-budget test to separate network depth from the Fourier filter, try local windowed frequency masks, and allow mask values above 1 *(one)* to recover lost detail.  
Thank you for listening. Do you have any questions?

---

## Slide 17 — Appendix / Q&A Backup (Only If Asked About Speed or FFT Accuracy)
If you want to know about speed: on an Apple Silicon CPU with 4 threads, our custom 2-D FFT takes 21.8 ms *(twenty-one point eight milliseconds)* for a 256×256 *(two fifty-six by two fifty-six)* image, with a roundtrip error of $4.77 \times 10^{-7}$ *(four point seven seven times ten to the minus seven)*.  
The learnable Fourier filter adds only 5,523 *(five thousand, five hundred twenty-three)* parameters and 51.8 ms *(fifty-one point eight milliseconds)* on CPU compared to CNN E1 (558.9 ms *(five fifty-eight point nine milliseconds)*). Hybrid E4 takes 822.9 ms *(eight twenty-two point nine milliseconds — under one second)* for a single pass on CPU, so we do not need a GPU for the demo.

---

## Quick Q&A Cheat-Sheet (Simple B1–B2 Answers)

1. **Q: Why didn't you just use `torch.fft.fft2`?**  
   *A:* Because this is an Image Processing course, I wanted to code the radix-2 FFT myself. Keeping the real and imaginary parts separate lets PyTorch compute gradients directly through our butterfly steps. I only used `torch.fft2` to check our accuracy (max error $1.5 \times 10^{-5}$ *(one point five times ten to the minus five)*).

2. **Q: Why did turning off the Fourier mask only change PSNR by 0.000013 dB *(zero point zero zero zero zero one three decibels)*?**  
   *A:* For two reasons. First, our mask is between 0 and 1, so it can only reduce frequencies, not boost lost high frequencies. Second, the deeper 3-scale `TextureNetDeep` is strong enough to fix the remaining moiré on its own. That is why local masks and gain above 1 are our next step.

3. **Q: Why do we need Hermitian *(her-mee-shun)* symmetry and $m(0,0) = 1$ *(m of zero, zero equals one)*?**  
   *A:* A real image always has a conjugate-symmetric FFT. Keeping $m(-u,-v) = m(u,v)$ *(m of minus u, minus v equals m of u, v)* makes sure the inverse FFT stays completely real. Fixing $m(0,0) = 1$ keeps the average brightness unchanged, so `ToneHead` handles all brightness and colour fixes cleanly.

4. **Q: Why did classical MSF_CRMD only get +1.29 dB *(plus one point two nine decibels)* on TIP2018 when V6 got +5.56 dB *(plus five point five six decibels)* on synthetic data?**  
   *A:* Synthetic moiré has clean, narrow peaks and no colour or lighting shift. Real TIP2018 photos have 79.4% *(seventy-nine point four percent)* of their error in brightness, white balance, and vignetting, and the moiré overlaps with real textures.
