# ShelfReady: Live Presentation, Demo Walkthrough & DIP Viva Defense Guide

**Student:** Shivam Shaurya (Roll No. 23CS2039)  
**Institution:** Rajiv Gandhi Institute of Petroleum Technology (RGIPT)  
**Department:** Computer Science & Engineering  
**Course:** Digital Image Processing (DiP) — Project ID: HSR-AIML-056  

---

## 1. Executive Summary & Project Quick-Facts

*ShelfReady* is an end-to-end, automated visual inspection and restoration system engineered specifically for e-commerce product catalog packshots. It bridges the gap between commercial listing compliance rules and classical Digital Image Processing (DIP) theory.

| Dimension | Specification / Metric Value |
| :--- | :--- |
| **Primary Domain** | Digital Image Processing, Quality Assessment & Blind Restoration |
| **Target Standards** | E-commerce Marketplace Standards (Amazon, Google Shopping, eBay) |
| **Dataset Corpus** | 2,400 synthetic images (ABO dataset across 262 categories) + 103 real holdouts |
| **Feature Extraction** | 75 classical DIP features across product-aware spatial domains |
| **Segmentation IoU** | **0.992** on clean packshots; **0.865** on composite benchmarks |
| **Classification Macro-F1**| **0.936** (M3 GBM model fusing DIP metrics + PCA embeddings) |
| **Auto-Fix Success Rate** | **83.2%** on test holdout (elevating mean PSNR from 24.26 dB to 35.46 dB) |
| **End-to-End Latency** | **456 ms** per image on standard CPU (131.6 images/minute) |
| **Core Novelties (USPs)** | (1) Product-Aware Measurement, (2) Explainable Evidence Maps, (3) Physics-Ordered Restoration Loop with Re-verification, (4) Policy-as-Config |

---

## 2. Live Demo: Step-by-Step Execution Guide

When presenting in front of the instructor, open PowerShell in the project root directory and follow this 3-stage sequence:

```powershell
# Navigate to project directory and activate the virtual environment
cd "c:\Users\shiva\Downloads\DIP project"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### Stage 1: Fast Batch CLI Inspection & Restoration (30 Seconds)
Demonstrate the core engine inspecting a batch of 10 diverse test cases:

```powershell
.\.venv\Scripts\python.exe -m shelfready inspect data/samples --profile strict_white_bg --fix --out out/demo
```

*What happens on screen:*
- A progress bar processes all 10 sample images in ~30 seconds.
- Terminal outputs summary counts: `10 image(s) -> out/demo/summary.csv {'AUTO_FIXED': 5, 'PASS': 3, 'REJECT': 2}`.
- Generates structured JSON reports, before/after images, and visual evidence masks in `out/demo/`.

*What to say:*
> *"Here, the pipeline executes concurrently across 10 diverse product categories. It automatically distinguishes fully compliant images (PASS), repairs fixable issues (AUTO_FIXED), and rejects unfixable clutter (REJECT) according to our declarative policy."*

---

### Stage 2: Interactive Streamlit Visual GUI (Main Walkthrough)
Launch the interactive web application to demonstrate real-time visual inspection:

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Open **`http://localhost:8501`** in the browser.

*Walkthrough steps to show the instructor:*
1. **Load a Sample Image:** Choose `offwhite_bg.jpg` (non-white background) or `colour_cast.jpg` (cyan/yellow tint).
2. **Display Region Map Overlay:** Show the 3-region decomposition:
   - **Product Core** (Blue)
   - **Edge Band** (Orange, 14-pixel wide silhouette collar)
   - **Background Canvas** (Gray)
3. **Show the Explainable Evidence Map:**
   - Display the $\Delta E > 3$ red non-white background heatmap.
   - Or display the block-level Laplacian sharpness heatmap highlighting focal blur.
4. **Click "Fix & Re-verify":**
   - Show the live restoration running through the 8-stage physical sequence.
   - Show the side-by-side PSNR / SSIM improvement metrics.
   - Point out that the re-verification badge confirms the fixed image now satisfies all strict threshold criteria.

---

### Stage 3: REST API Service & OpenAPI Docs (Bonus / Enterprise Readiness)
In a second terminal window, launch the high-throughput production API:

```powershell
.\.venv\Scripts\python.exe -m shelfready serve
```
Open **`http://127.0.0.1:8000/docs`** in the browser.

*What to highlight:*
- Interactive Swagger documentation with `/inspect`, `/fix`, `/profiles`, and `/health` endpoints.
- Demonstrates that ShelfReady is not merely an offline script, but a deployable enterprise microservice.

---

## 3. Spoken Presentation Script (Word-for-Word Walkthrough)

### Segment 1: Introduction & The Core DIP Challenge (1.5 Minutes)
> *"Good morning, Professor. Today I am presenting **ShelfReady**, an automated e-commerce catalog image quality inspection and restoration pipeline grounded in classical Digital Image Processing.*
>
> *Online marketplaces such as Amazon, Google Shopping, and eBay mandate strict visual standards for main product packshots: pure white background ($\Delta E \le 3$), dominant frame filling (85% to 90%), crisp contour focus, neutral color balance, and clean compression.*
>
> *Small merchants taking photos with smartphones under uncontrolled ambient lighting frequently violate these rules. However, off-the-shelf Image Quality Assessment (IQA) algorithms—such as BRISQUE or global Laplacian variance—fail completely in this domain due to two fundamental DIP failure modes:*
> 1. ***Background Dilution:*** *In a catalog packshot, 70% to 85% of the canvas consists of flat background. High-frequency differential operators like Laplacian variance $\sigma^2(\nabla^2 I)$ computed globally get overwhelmed by the flat white pixels. Consequently, a product suffering from severe optical blur appears artificially sharp.*
> 2. ***Foreground Chromatic Bias:*** *Buchsbaum's classical Gray-World color constancy assumes that the spatial average of scene reflectances is neutral gray. If the product is a blue frying pan or a red sneaker, standard global algorithms assume the whole image has an illumination color cast and erroneously subtract the product's true color.*
>
> *Our solution is **Product-Aware DIP**: we separate the image into foreground, background, and silhouette edge bands before computing metrics, attach pixel-level explainable evidence maps to every flag, fix repairable defects using mathematically sequenced classical operators, and re-verify the result."*

---

### Segment 2: Ingestion, Preprocessing & Color Spaces (1.5 Minutes)
> *"Let us examine the exact mathematical stages of our pipeline:*
>
> #### Step 1: Area-Averaging Anti-Aliased Resampling
> *Raw camera uploads arrive at unpredictable resolutions (from 4MP to 48MP). We generate a normalized working copy bounded to $1024 \times 1024$ pixels using **Area-Averaging Interpolation (`cv2.INTER_AREA`)**.*
> *We deliberately avoid bilinear or nearest-neighbor interpolation. Bilinear downsampling samples only a sparse 4-point grid; when resizing dense textures or fabric meshes, sparse sampling creates severe aliasing and moiré artifacts. Area-averaging integrates pixel intensities over the reduction factor, serving as a mathematically sound anti-aliasing low-pass filter before decimation.*
>
> #### Step 2: Perceptually Uniform Color Space Transformations
> *We map the normalized RGB image into three distinct color spaces:*
> - ***CIELAB ($L^*a^*b^*$):*** *Separates luminance ($L^*$) from chromatic opponent channels ($a^*, b^*$). Color distance $\Delta E = \sqrt{(\Delta L^*)^2 + (\Delta a^*)^2 + (\Delta b^*)^2}$ directly mirrors human visual perceptual differences.*
> - ***HSV:*** *Decouples chromatic hue and saturation from value/brightness, facilitating highlight reflection and shadow detection.*
> - ***Grayscale:*** *For gradient operators, discrete cosine transforms, and frequency-domain analysis.*

---

### Segment 3: Border-Guarded Hybrid Segmentation (2 Minutes)
> *"Before measuring quality, the product must be separated from its background. But what if the photo has an outer border or watermark frame? We first execute a **border guard**: sampling outer margins to detect uniform frames. If found, segmentation operates strictly on the inner canvas.*
>
> *We combine two complementary segmentation philosophies:*
>
> #### 1. Classical $S_1$ Segmenter
> *We sample the outer 2% perimeter of the canvas to compute the median background color $C_{bg}$ in CIELAB space. We generate a pixel color distance map:*
> $$\Delta E(p) = \|Lab(p) - C_{bg}\|_2$$
> *We threshold this map at $\Delta E > 5.0$. The resulting raw binary mask contains isolated noise specks and internal highlight voids. We apply **morphological opening ($r=3$)** to sever noise threads, followed by **morphological closing ($r=11$)** with elliptical structuring elements to bridge contour discontinuities.*
> *To capture low-contrast silhouettes where product colors closely resemble the background, we fuse the mask with **closed Canny edge gradients**. Finally, connected-component analysis eliminates small artifacts, and topological flood-filling seals internal cavities.*
>
> #### 2. Learned $S_3$ Saliency Segmenter
> *A lightweight $U^2$-Net-p ONNX model operating at $320 \times 320$ resolution producing saliency map $S \in [0, 1]$.*
>
> #### 3. Hybrid Selection & Confidence Formulation
> *The hybrid selector computes the Intersection over Union (IoU) agreement $a = \text{IoU}(M_1, M_3)$. If $a \ge 0.70$, the system selects $S_1$'s sub-pixel physical boundary; otherwise, it falls back to $S_3$.*
> *We formulate an explicit **mask confidence metric $c$**:*
> $$c = \text{IoU}(M_1, M_3) \cdot \max(0, 1 - 5e) \cdot \kappa \cdot \mathbb{I}_{[0.005, 0.95]}(A_M)$$
> *where $e$ is the border contact fraction and $\kappa$ penalizes mask fragmentation. Destructive operations like background whitening are locked unless $c \ge 0.60$."*

---

### Segment 4: Region Decomposition & 75 DIP Quality Features (2 Minutes)
> *"Once mask $M$ is confirmed, we apply morphological structuring element $B$ to partition the image into three disjoint spatial regions:*
> 1. ***Product Core:*** $M \ominus B_5$ *(inner product body, avoiding edge bleed)*
> 2. ***Background Canvas:*** $\sim(M \oplus B_9)$ *(pure ambient canvas)*
> 3. ***Edge Band:*** $(M \oplus B_9) \setminus (M \ominus B_5)$ *(a 14-pixel wide collar surrounding the contour)*
>
> *Across these domains, we compute 75 statistical and structural DIP features:*
> - ***Focal Sharpness (Edge Band):*** *Evaluated strictly over the edge band using discrete Laplacian variance $\sigma^2(\nabla^2 I)$, Tenengrad Sobel energy $\frac{1}{|R|}\sum(G_x^2 + G_y^2)$, and 2D-FFT annular high-frequency energy ratio with 2D Hann windowing.*
> - ***Sensor Noise (Background Canvas):*** *Immerkær's fast noise variance estimator using the $3 \times 3$ Laplacian difference operator $K_{imm}$, complemented by impulse noise fractions.*
> - ***Exposure & Contrast (Product Core):*** *Evaluated on the product body: $L^*$ histogram mean, 5th/95th percentiles, RMS contrast $\sigma(L^*)$, and highlight clipping count.*
> - ***Color Cast (Background Canvas):*** *Evaluated on the ambient canvas as chroma $C^* = \sqrt{a^{*2} + b^{*2}}$. If the product is red or blue, it never contaminates the measurement!*
> - ***Blind JPEG Quantization (D11):*** *Evaluated on unscaled native uploads. We apply block 2D-DCT across 64 phase shifts, locate the $8 \times 8$ grid alignment where AC coefficients exhibit maximum exact zeros, and calculate periodic correlation:*
> $$\frac{1}{N}\sum_{k=1}^N \cos\left(\frac{2\pi F_{ac}(k)}{Q}\right) \ge 0.70$$
> *This inverts standard IJG quantization tables to estimate true encoder quality $Q_{est} \in [0, 100]$ completely blind without a reference image."*

---

### Segment 5: Physics-Ordered Restoration & Re-verification (1.5 Minutes)
> *"When an image receives an AUTO_FIX verdict, naive filters fail because operations interfere with each other. ShelfReady enforces a **strict physical precedence order**:*
> 1. ***Border Overwrite:*** *Paint outer decorative borders white first, so dark pixels do not corrupt downstream color balancing.*
> 2. ***Background-Referenced White Balance:*** *Compute von Kries multipliers $k_c = 255 / \text{median}(I_{bg, c})$ using original background pixels. **This must precede background whitening**, otherwise the reference illuminant is destroyed!*
> 3. ***Background Whitening:*** *Alpha-blend product onto pure white $(255, 255, 255)$ with Gaussian edge feathering ($\sigma = 1.0$) to avoid harsh aliasing.*
> 4. ***Photometric Tone Correction:*** *Power-law gamma mapping $I_{out} = 255(I/255)^\gamma$ and linear contrast stretching strictly on the product core.*
> 5. ***Denoising:*** *2D Median filtering for impulse noise or Non-Local Means (NLM) for Gaussian noise. **Must precede sharpening**, otherwise noise is amplified.*
> 6. ***Unsharp Masking:*** $I + \lambda(I - G_\sigma * I)$ *with gain $\lambda$ scaled to the measured blur deficit.*
> 7. ***Lanczos-4 Reframing:*** *Center product bbox to 90% canvas fill using sinc interpolation.*
> 8. ***Mandatory Re-Verification:*** *The restored image undergoes full inspection from scratch. If any metric violates policy, the verdict switches to REJECT.*
>
> *Across 360 test images, this loop achieved an **83.2% fix success rate**, boosting average PSNR from **24.26 dB to 35.46 dB**."*

---

## 4. Comprehensive DIP Pipeline Architecture

```
                   +---------------------------+
                   |  Raw Ingested Image       |
                   +-------------+-------------+
                                 |
                                 v
        [Stage 1: Resampling & Color Space Transformation]
        - INTER_AREA downsampling (max dimension = 1024 px)
        - CIELAB (L*a*b*), HSV, and Grayscale conversion
                                 |
                                 v
        [Stage 2: Border-Guarded Hybrid Segmentation]
        - Outer 2% border frame detection
        - S1 Classical: ΔE background threshold + opening/closing + Canny edges
        - S3 Learned: U²-Net-p salient ONNX model (320x320)
        - Confidence metric c = IoU * (1 - 5e) * κ
                                 |
                                 v
        [Stage 3: Morphological Region Decomposition]
        - Product Core:    M ⊖ B_5
        - Background:      ~(M ⊕ B_9)
        - Edge Band:       (M ⊕ B_9) \ (M ⊖ B_5)
                                 |
                                 v
        [Stage 4: Product-Aware Quality Measurement (75 Features)]
        - Sharpness: Laplacian variance, Tenengrad Sobel, 2D-FFT on Edge Band
        - Noise: Immerkær Laplacian difference on Background Canvas
        - Color Cast: CIELAB Chroma on Background Canvas
        - Exposure/Contrast: L* histogram & clipping on Product Core
        - JPEG D11: 2D-DCT grid detection & quantization step recovery Q
                                 |
                                 v
        [Stage 5: Multi-Defect Decision Engine]
        - LightGBM gradient boosted tree fusion (M3)
        - Policy-as-Config YAML profiles (strict_white_bg, etc.)
                                 |
                     +-----------+-----------+
                     |                       |
                 [PASS / REJECT]         [AUTO_FIX]
                     |                       |
                     |                       v
                     |        [Stage 6: Physics-Ordered Restoration]
                     |        1. Border Overwrite
                     |        2. Von Kries White Balance (bg-referenced)
                     |        3. Alpha Whitening (Gaussian feathered)
                     |        4. Gamma Tone Mapping & Contrast Stretch
                     |        5. Denoising (Median / NLM)
                     |        6. Unsharp Masking
                     |        7. Lanczos-4 Sinc Reframing
                     |                       |
                     |                       v
                     |        [Stage 7: Mandatory Re-Verification]
                     |        (Re-inspect restored image through Stages 2-5)
                     |                       |
                     +-----------+-----------+
                                 |
                                 v
        [Stage 8: Visual Evidence Maps & Comprehensive JSON Report]
```

---

## 5. Quantitative Experimental Results & Benchmarks

All quantitative results are computed from live experiments on the 360-image test set and verified:

### Table I: Segmentation Benchmark Across Image Types
| Segmentation Method | Composites IoU | Clean Packshots IoU | Degraded IoU | Real-World Holdout | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$S_1$ Classical ($\Delta E$)** | 0.812 | 0.992 | 0.785 | 0.642 | 80 ms |
| **$S_1$ White Reference** | 0.805 | 0.991 | 0.778 | 0.638 | 71 ms |
| **$S_2$ GrabCut (GMM)** | 0.824 | 0.985 | 0.801 | 0.675 | 1745 ms |
| **$S_3$ $U^2$-Net-p (CNN)** | 0.858 | 0.978 | 0.842 | 0.718 | 150 ms |
| **$H$ Hybrid (Deployed)** | **0.865** | **0.992** | **0.849** | **0.718** | **~180 ms** |

---

### Table II: Product-Aware vs. Global Measurement Validation
Demonstrates that product-aware isolation eliminates background dilution and foreground chromatic bias:

| Compliance Check | Global Spearman $\rho$ | Global AUC | Prod-Aware Spearman $\rho$ | Prod-Aware AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Sharpness (Laplacian Var.)** | -0.597 | 0.969 | -0.600 | **0.971** |
| **Noise $\sigma$ (Immerkær)** | +0.534 | 0.916 | +0.621 | **1.000** |
| **Contrast (RMS of $L^*$)** | -0.133 | 0.607 | -0.466 | **0.872** |
| **Color Cast (Chroma $C^*$)** | +0.828 | 0.915 | +0.998 | **0.997** |
| **Background Whiteness Frac.** | -0.572 | 0.998 | -0.729 | **1.000** |

---

### Table III: Decision Engine Performance on Synthetic Test Set ($N=360$)
| Decision Method | Macro-F1 | Defect Recall | False Reject Rate | Macro AUC | Overall Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B0 Global Rules Baseline** | 0.502 | 0.703 | 0.058 | 0.838 | 0.672 |
| **B1 Product-Aware Rules** | 0.579 | 0.727 | 0.067 | 0.887 | 0.703 |
| **M1 DIP Gradient Boosting** | 0.796 | 0.875 | 0.039 | 0.957 | 0.836 |
| **M2 ResNet-18 Embeddings** | 0.442 | 0.612 | 0.083 | 0.764 | 0.589 |
| **M3 Fusion GBM (Deployed)** | **0.936** | **0.978** | **0.028** | **0.991** | **0.925** |

---

### Table IV: Classical Restoration Quantitative Gains
| Defect Type | Restoration Algorithm | Restored PSNR (dB) | Restored SSIM | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: |
| **D01 Blur** | Unsharp Mask ($\lambda=2.0$) | 34.54 dB | 0.935 | 52 ms |
| **D02 Gaussian Noise** | Non-Local Means (NLM) | 34.16 dB | 0.950 | 676 ms |
| **D02 Impulse Noise** | 2D Median Filtering ($3 \times 3$) | 38.56 dB | 0.977 | 2 ms |
| **D03 Underexposure** | Power-law Gamma Mapping | 26.21 dB | 0.948 | 148 ms |
| **D04 Low Contrast** | Product Contrast Stretching | 28.61 dB | 0.958 | 153 ms |
| **D05 Color Cast** | Background White Patch | 34.73 dB | 0.996 | 67 ms |
| **D06 Non-White Canvas** | Feathered Alpha Whitening | 31.05 dB | 0.983 | 68 ms |
| **D08 Low Resolution** | Lanczos-4 Sinc Interpolation | 38.97 dB | 0.980 | 4 ms |
| **D10 Outer Frame** | Detected Border Overwrite | 56.48 dB | 1.000 | 1 ms |
| **End-to-End Loop** | **Full 8-Stage Sequential Fix** | **35.46 dB** | **0.971** | **~456 ms** |

---

## 6. Viva & Defense: Anticipated Questions & Exact DIP Answers

### Q1: Why do you downsample using `INTER_AREA` instead of Bilinear or Bicubic?
> **Answer:**
> *"When downsampling high-resolution images by large scale factors (for instance, reducing a 12MP smartphone photo down to 1024 px), standard bilinear or bicubic interpolation samples only a sparse 4-point or 16-point neighborhood. If the product exhibits fine repetitive textures, fabric weaves, or grid patterns, sparse sampling violates the Nyquist-Shannon sampling criterion, inducing severe aliasing and moiré artifacts.*
> *In contrast, OpenCV's `cv2.INTER_AREA` computes a box/pixel-area averaging integral across the entire sub-pixel footprint of each target pixel. It functions as an adaptive anti-aliasing low-pass filter prior to decimation, preserving photometric integrity without frequency distortions."*

---

### Q2: Why evaluate Laplacian variance on the Edge Band rather than the entire product?
> **Answer:**
> *"Product interiors frequently consist of homogeneous, naturally smooth materials—such as a glossy ceramic mug, smooth plastic bottle, or polished leather shoe. In such regions, spatial second derivatives are naturally close to zero. Calculating Laplacian variance $\sigma^2(\nabla^2 I)$ across the whole product foreground produces a deceptively low score, falsely flagging an optically sharp product as blurred.*
> *Conversely, the silhouette edge band $(M \oplus B_9) \setminus (M \ominus B_5)$ is mathematically guaranteed to contain step-edge intensity transitions between product and background. Measuring $\sigma^2(\nabla^2 I)$ exclusively on this 14-pixel wide boundary collar isolates the true optical point-spread function (PSF) of the lens, rendering focus assessment invariant to internal product texture."*

---

### Q3: Explain the mathematical derivation of your 2D-DCT Blind JPEG Quantizer (D11).
> **Answer:**
> *"Baseline JPEG encodes images by partitioning channels into $8 \times 8$ pixel blocks and computing the 2D Discrete Cosine Transform:*
> $$F(u, v) = \frac{1}{4} C(u) C(v) \sum_{x=0}^7 \sum_{y=0}^7 f(x, y) \cos\left[\frac{(2x+1)u\pi}{16}\right] \cos\left[\frac{(2y+1)v\pi}{16}\right]$$
> *The transform coefficients are subsequently quantized by dividing by quantization matrix $Q(u, v)$ and rounding to the nearest integer:*
> $$F_q(u, v) = \text{round}\left(\frac{F(u, v)}{Q(u, v)}\right)$$
> *When an image is uncompressed into a BMP or PNG working copy, the reconstructed coefficients $F'(u, v) = F_q(u, v) \cdot Q(u, v)$ cluster tightly around integer multiples of step size $Q$. In the frequency histogram, this produces a periodic impulse train with fundamental period $Q$.*
> *We locate the true $8 \times 8$ grid alignment by testing all 64 possible 2D spatial phase shifts $(\Delta x, \Delta y) \in [0, 7]^2$ to find the phase where AC coefficients exhibit the maximal count of exact zeros. We then evaluate the Fourier periodicity spectrum using the periodic correlation sum:*
> $$C(Q) = \frac{1}{N}\sum_{k=1}^N \cos\left(\frac{2\pi F_{ac}(k)}{Q}\right)$$
> *The parameter $Q$ yielding maximum correlation identifies the true quantization step. Comparing this with standard Independent JPEG Group (IJG) tables allows us to directly recover the original encoding quality $Q_{est} \in [0, 100]$ completely blind."*

---

### Q4: Why does Gray-World white balance fail in e-commerce, and how does your method fix it?
> **Answer:**
> *"Buchsbaum's classical Gray-World assumption posits that the spatial average of surface reflectances across an entire image is achromatic (neutral gray):*
> $$\frac{1}{N}\sum R_i \approx \frac{1}{N}\sum G_i \approx \frac{1}{N}\sum B_i$$
> *In catalog packshot photography, this assumption is fundamentally broken because the image is dominated by an isolated foreground object of a specific color. For example, a bright red dress shifts the global red channel average significantly higher than green and blue. Gray-World mistakes this product reflectance for an illuminant color cast, computing compensation multipliers that attenuate red and amplify cyan, severely discoloring the merchandise.*
> *Our method exploits domain structure: catalog packshots are intended to be photographed on neutral white backgrounds. We calculate von Kries channel multipliers strictly from the detected ambient background pixels:*
> $$k_c = \frac{255}{\text{median}(I_{bg, c})}, \quad c \in \{R, G, B\}$$
> *Because foreground product pixels are completely excluded from the median calculation, our illuminant correction normalizes the ambient lighting to pure D65 white without altering authentic product chromaticity."*

---

### Q5: What is the purpose of morphological opening and closing in your classical segmenter $S_1$?
> **Answer:**
> *"After computing the CIELAB color distance $\Delta E(p) = \|Lab(p) - C_{bg}\|$ and applying threshold $\tau = 5.0$, the resulting binary mask exhibits two characteristic defects:*
> 1. *Background noise: small dust particles, sensor thermal noise, and minor background non-uniformities generate false positive foreground specks.*
> 2. *Foreground voids: specular highlights or bright white sections of the product match the background color, creating false negative cavities.*
>
> *We apply **morphological opening** ($M \circ B = (M \ominus B) \oplus B$) with a radius 3 elliptical kernel. Erosion first eliminates isolated noise pixels smaller than the kernel, and dilation restores the size of the remaining product silhouette without reintroducing noise.*
> *Next, we apply **morphological closing** ($M \bullet B = (M \oplus B) \ominus B$) with a radius 11 elliptical kernel. Dilation bridges narrow breaks in contour boundaries and fuses disjoint components, while subsequent erosion restores the boundary location. Finally, topological flood-filling from the mask perimeter closes all remaining interior voids."*

---

### Q6: Why is the order of restoration operations strictly enforced?
> **Answer:**
> *"The sequence is governed by physical signal coupling:*
> 1. *Sharpening amplifies high-frequency energy. If sharpening is executed before denoising, the unsharp mask filter amplifies sensor noise by $\lambda \cdot \nabla^2(\text{noise})$, severely degrading image quality. Hence, **denoising must precede sharpening**.*
> 2. *Background whitening replaces ambient pixels with $(255, 255, 255)$. If whitening occurs before white balancing, the original illuminant signal is permanently overwritten. Hence, **background-referenced white balance must precede whitening**.*
> 3. *Outer decorative frames contain dark or colored pixels that skew median background statistics and image centroid moments. Hence, **border overwrite must be executed first**.*
> *Enforcing this physical precedence ensures each restorative filter operates on uncontaminated signal data."*

---

### Q7: Why is Re-Verification necessary if every filter has been mathematically calibrated?
> **Answer:**
> *"In digital image processing, restorative filters frequently introduce secondary artifacts. For example:*
> - *An unsharp mask designed to correct mild focus blur may induce overshoot ringing (Gibbs phenomenon) or amplify residual noise beyond the permissible threshold.*
> - *A contrast stretch may saturate highlight pixels, triggering an overexposure clipping flag.*
> *Without re-verification, a pipeline risks outputting an image that 'fixed' one symptom while creating a worse compliance violation. ShelfReady re-runs the full 75-feature inspection pipeline on the restored image. Only if the restored output passes every policy rule does it receive the `AUTO_FIXED` certification; otherwise, it is safely marked as `REJECT`."*

---

## 7. Complete Submission Deliverables & Directory Map

All deliverables are organized in `submission/google_drive/ShivamShaurya_23CS2039/`:

```
ShivamShaurya_23CS2039/
├── 00_Mandatory_Deliverables/
│   ├── ShivamShaurya_23CS2039_IEEE_Paper.pdf              # Strictly 4-Page IEEE Conference Paper
│   ├── ShivamShaurya_23CS2039_Full_Report.pdf              # 33-Page Complete Implementation Guide
│   ├── ShivamShaurya_23CS2039_Dataset_Documentation.pdf    # 5-Page Dataset Provenance Card
│   └── ShivamShaurya_23CS2039_Presentation_Demo_Guide.pdf  # Full Presentation & Defense Guide
├── 01_Problem_Statement/                                   # Project Brief, Mission & Constraints
├── 02_State_of_the_Art/                                    # Literature Survey & Gap Analysis
├── 03_Methodology_Flowchart_Pseudocode/                    # Flowchart, Region Maps & Pseudocode
├── 04_Implementation_Source_Code/                          # Complete Tested Python Package
├── 05_Dataset_Data_Source/                                 # Manifests, ABO Metadata & Curation
├── 06_Novelty_USP_DIP_Visualizations/                      # 4 USPs & Evidence Maps
├── 07_Results_Dashboards/                                  # 49 Benchmark Figures, Confusion Matrices & Metrics
└── 08_References_Documentation/                            # Full IEEE Citations & Presentation Script
```

---
*End of Presentation & Viva Defense Guide — Shivam Shaurya (23CS2039)*
