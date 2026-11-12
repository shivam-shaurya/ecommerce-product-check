# ShelfReady — Implementation Guide

> This guide is rewritten after every change. It is written so you can understand, explain and defend each part of the project in your viva. Numbers appear only in **Results snapshot**, and that section is generated from `results/` by a script.

---

## 1. ShelfReady in 5 lines
1. **What:** ShelfReady checks product photos before they go live on an online marketplace.
2. **How:** it first separates the product from the background, then measures quality *on the product* and *on the background* separately.
3. **Verdict:** each image gets PASS, AUTO-FIX or REJECT, based on a marketplace "profile" written in a YAML file.
4. **Evidence:** every flag comes with the measured value, the threshold it broke, and a picture that shows *where* the problem is.
5. **Why it matters:** sellers (especially small ones using phones) often upload non-compliant photos, and manual review is slow and inconsistent. ShelfReady fixes what it can with classic image processing and re-checks the fixed image to prove the fix worked.

**The four selling points (USP):** (1) product-aware measurement, (2) evidence for every verdict, (3) inspect → fix → re-verify, (4) policy-as-config.

## 2. How to run
Setup (once, ~5–10 min, mostly downloading torch):
```powershell
uv venv --python 3.12 .venv          # or: python -m venv .venv  (Python 3.10-3.12)
.venv\Scripts\activate
pip install -r requirements-torch-cpu.txt   # step 1: CPU-only torch from the PyTorch index
pip install -r requirements.txt             # step 2: everything else from PyPI + this package (editable)
```
Everyday commands (approximate times on the development laptop; measured per-stage times are in the Results snapshot, `results/runtime.json`):
| Command | What you should see | Time |
|---|---|---|
| `pytest -q` | all tests pass (end-to-end and API-inspection tests skip until models exist) | ~1 min |
| `python -m shelfready inspect data/samples --fix --out out/demo` | one folder per image (`report.json`, `panel.png`, `evidence/`, `fixed.png`) + `out/demo/summary.csv` | ~1–2 s per image |
| `streamlit run app/streamlit_app.py` | the demo in your browser: Inspect · Compare profiles · Batch · Label real holdout | first image ~5 s (models load), then ~1–2 s |
| `python -m shelfready serve` | HTTP API on http://127.0.0.1:8000 (interactive docs at `/docs`); `POST /inspect` with an image file returns the report card | first request ~5 s (models load), then ~1–2 s |
| `python scripts/eval_jpeg.py --workers 6` | D11 JPEG evaluation → `results/jpeg_check.json`, `reports/figures/jpeg_*.png` (`--figures-only` redraws the figures) | ~10 min |
| `python scripts/label_holdout.py` | terminal labelling of the real holdout (the Streamlit page does the same) | ~30–45 min for 103 images |
| `python scripts/run_all.py --quick` | every step on a 30-source subset → `results/quick/` | ~15–25 min (first time includes ~0.45 GB download) |
| `python scripts/run_all.py` | the full pipeline → `results/`, `reports/figures/`, guide + README snapshot | ~1.5–2 h (first time includes ~1.3 GB download) |

**After labelling the real holdout**, run `python scripts/extract_features.py --workers 6`, then `python scripts/eval_decision.py`, then `python scripts/make_figures.py`, then `python scripts/update_results_snapshot.py`. That fills in the real-holdout rows and the synthetic-vs-real gap.

## 3. Pipeline at a glance
Diagram: `docs/figures/pipeline.png` (drawn by `scripts/draw_pipeline.py`; text version in `docs/figures/pipeline.mmd`).
- **Preprocess:** make a working copy at a fixed size and convert to Lab (colour), HSV (saturation) and grayscale (sharpness, noise, text).
- **Segment:** find which pixels are the product (thresholding + morphology, GrabCut, or a learned model) and give the mask a confidence score.
- **Measure:** compute sharpness, noise, exposure, contrast, colour cast, background whiteness, framing, resolution, text and borders, both globally (baseline) and on the product/background regions (improved).
- **Decide:** compare the measurements with the marketplace profile (rules or a trained model) → PASS / AUTO-FIX / REJECT.
- **Fix + re-verify:** repair fixable defects with classic DIP, then run the whole inspection again on the fixed image.
- **Report card:** a JSON file and a one-page picture with all the evidence.

## 4. Module guide
### 4.1 Configuration — `src/shelfready/config.py`
- *What it does:* loads `configs/default.yaml` (paths, seed, sizes, split ratios), `configs/defects.yaml` (the synthetic defect recipe) and one marketplace profile from `configs/profiles/`, and merges them into one dictionary.
- *DIP concept:* none. This is the "policy-as-config" idea: the rules live in data files, not in code, so changing marketplace only means changing the profile.
- *Why this choice:* YAML is human-readable and easy to compare between versions. `deep_merge` lets tests or CLI flags override single values.
- *Where in code:* `load_config()`, `load_profile()`, `deep_merge()`, `set_seed()`.
- *Input → output:* YAML files → one Python dict.
- *Teach-back (30 s):* "All the thresholds and settings are in YAML. A profile says what one marketplace requires, for example a pure white background and the product filling 85% of the frame. One seed in the config fixes Python, NumPy and PyTorch randomness, so every run gives the same numbers."

### 4.2 Image I/O and preprocessing — `src/shelfready/io.py`
- *What it does:* reads and writes images as RGB, and makes a **working copy** whose longest side is at most 1024 px while remembering the scale factor. The original is kept for the resolution check.
- *DIP concepts:*
  - **Colour spaces.** RGB mixes brightness and colour. **Lab** separates lightness (L*) from colour (a* = green↔red, b* = blue↔yellow), and distances in Lab roughly match how different two colours *look*. Pure white is L*=100, a*=0, b*=0. **HSV** gives saturation directly. **Grayscale** is enough for sharpness and noise.
  - **Interpolation when shrinking.** `INTER_AREA` averages the source pixels that fall into each new pixel. This avoids aliasing (jagged or moiré patterns).
- *Why this choice:* a fixed working size makes measurements comparable between images and keeps the CPU time predictable.
- *Where in code:* `read_image()`, `write_image()`, `make_working_copy()`, `WorkingImage.lab/.hsv/.gray`.
- *Input → output:* image file → `WorkingImage` (original, working RGB, scale).
- *Teach-back (30 s):* "I keep the original only to check resolution. Everything else runs on a copy shrunk to 1024 px with area interpolation, so all images are measured on the same scale. I convert to Lab because the distance from white in Lab matches what a human sees."

### 4.3 Command line — `src/shelfready/cli.py`
- *What it does:* `python -m shelfready` with the commands `inspect` (Phase 6), `profiles` and `show-config`.
- *Where in code:* `build_parser()`, `main()`.

### 4.4 Downloading the data — `src/shelfready/data/fetch_abo.py`, `fetch_finegrain.py`
- *What it does:* picks a seeded, category-balanced sample of 900 ABO product photos (at most 12 per product type) and downloads them one by one (cached). It also downloads the finegrain parquet and unpacks its 103 photos and 120 masks.
- *DIP concept:* none. This is about data provenance: every image keeps its URL, licence and access date.
- *Why this choice:* ABO is CC BY 4.0 and has full-resolution catalogue photos on white backgrounds. Fetching single files avoids its 110 GB archive. finegrain adds *real* photos with *human-made* masks, which synthetic data cannot provide.
- *Where in code:* `sample_candidates()`, `fetch_abo()`, `fetch_finegrain()`.
- *Teach-back (30 s):* "I sample ABO evenly across product types so phone cases don't dominate, and I download only the images I need. finegrain gives me real photos with hand-drawn masks. I use them to test on real data, never to train."

### 4.5 Curation and ground-truth masks — `src/shelfready/data/curate.py`, `gt_masks.py`
- *What it does:* decides which downloaded photos are good clean references. For each kept photo it builds a ground-truth (GT) product mask and a normalised clean reference.
- *DIP concepts:*
  - **ΔE (Delta E) from white:** the distance in Lab space between a pixel and pure white. Below about 2–3 a human can't see the difference. A pixel counts as "product" if its ΔE is above 5.
  - **Thresholding:** turning a grey-level map into a yes/no (binary) map with a cut-off value.
  - **Morphological opening** (erode, then dilate): removes tiny isolated specks such as JPEG noise. **Closing** (dilate, then erode): bridges small gaps in the product outline. The structuring element is an ellipse, so corners are not squared off.
  - **Connected components:** groups touching foreground pixels into blobs, so we can keep the big ones (the product) and drop small leftovers.
  - **Hole filling:** white regions completely surrounded by product (for example a white label on a black bottle) are part of the product.
  - **Alpha compositing with feathering:** out = α·product + (1−α)·white, where α is the mask with a slightly blurred (Gaussian) edge. This avoids a jagged cut-out line.
- *Why this choice:* on a white background this classical pipeline is accurate and fully explainable. A clean image must pass all checks: white border, resolution of at least 1000 px, and one dominant product that is not cut at the edge. Each clean reference is re-centred on a 1024×1024 white canvas, with the product filling 90%, so every "clean" image really is compliant.
- *Where in code:* `check_candidate()`, `curate()`, `compute_gt_mask()`, `make_clean_reference()`, `contact_sheet()`.
- *Input → output:* raw ABO photo → `data/clean/src_*.png` + `data/masks/src_*.png`. Figures: `reports/figures/curation_kept.png`, `curation_rejected.png`, `gt_mask_spotcheck.png`.
- *Teach-back (30 s):* "I measure how far each pixel is from white in Lab. Anything clearly not white is product. Opening removes specks, closing joins gaps, and I keep the big connected blobs and fill holes. If the mask looks unreliable (too small, touching the edge, several separate objects) I drop the image instead of trusting it."

### 4.6 Synthetic defect generator — `src/shelfready/data/synth_defects.py`
- *What it does:* makes 6 variants of every clean reference. 28% stay clean, 50% get one defect, and 22% get two. Every defect has three severities. The exact parameters are saved, so the answer for every image is known.
- *DIP concepts per defect:*
  - **D01 BLUR:** a Gaussian low-pass filter, or convolution with a line kernel (motion blur). Both remove high frequencies.
  - **D02 NOISE:** additive Gaussian noise (a sensor model) or salt-and-pepper (impulse) noise.
  - **D03 EXPOSURE:** a gamma curve out = in^γ. γ > 1 darkens and γ < 1 brightens; a gain above 1 adds clipping at 255.
  - **D04 LOW_CONTRAST:** a linear squeeze around the product's mean colour, applied to the product only.
  - **D05 COLOR_CAST:** a different gain per R, G, B channel. This is a wrong white balance, and it shows on the white background.
  - **D06 NON_WHITE_BG:** composite the product onto a procedural background using the GT mask.
  - **D07 FRAMING:** a geometric transform (scale + shift); in 20% of cases the product is pushed past the edge (cut off).
  - **D08 LOW_RES:** down-sampling with area interpolation.
  - **D09 TEXT_WATERMARK:** alpha-blended text or a logo. Its boxes are found by closing + connected components.
  - **D10 BORDER:** a coloured frame of fixed width.
- *Why this choice:* synthetic defects give exact labels and exact severities, so we can draw curves of "detection rate vs severity". A known clean reference also lets us compute PSNR/SSIM after a fix. Three pairs are never combined (blur+low-res, exposure+contrast, colour cast+tinted background) because nobody could say which label is correct.
- *Where in code:* one function per defect (`d01_blur()` … `d10_border()`), `plan_variants()`, `generate_variant()`, `base_render()`.
- *Input → output:* clean reference + mask → `data/synthetic/images/*.png` + transformed mask. Figure: `reports/figures/defect_examples.png` (each defect × 3 severities).
- *Teach-back (30 s):* "Every training image is a clean product photo with defects I added myself, so I know exactly what's wrong and how badly. Each defect is a classic image operation: a blur filter, a gamma curve, channel gains, compositing. Different seeds make every variant unique, and the clean reference can be rebuilt exactly."

### 4.7 Group split — `src/shelfready/data/split.py`
- *What it does:* puts each clean *source* into train (70%), val (15%) or test (15%). All 6 variants follow their source.
- *Why:* if a blurred copy of a product were in training and a noisy copy of the same product in testing, the model could recognise the product instead of the defect. That is called **data leakage**, and it makes results look better than they are. Splitting by source prevents it.
- *Where in code:* `assign_splits()`.

### 4.8 Real-holdout labelling — `scripts/label_holdout.py`
- *What it does:* shows each finegrain photo and asks you to type its defects, such as `D06:3 D07:1`, or press Enter for clean. It saves after every image to `data/manifests/real_holdout.csv`, so you can stop and resume at any time.

### 4.9 Segmentation — `src/shelfready/segment/` (comparison C2)
**Why segment at all?** Every later check needs to know which pixels are *product* and which are *background*. Sharpness is measured on the product, whiteness on the background, and framing on the product's bounding box. Segmentation is the first step of the USP "product-aware measurement".

**S1 classical — `classical.py: segment_classical()`**
- *What it does:* turns "how different is each pixel from the background colour?" into a clean product mask. Picture: `reports/figures/seg_steps.png`.
- *DIP concepts, step by step:*
  1. **Background reference colour:** the median Lab colour of a thin strip around the image border. The median ignores the few product pixels that may touch the border.
  2. **ΔE map:** the colour distance of every pixel from that reference. Bright = clearly not background.
  3. **Thresholding:** either Otsu's method (it picks the cut-off that best separates the ΔE histogram into two groups) or a fixed ΔE value. The ablation decides which.
  4. **Opening, then closing:** opening removes isolated specks; closing bridges small gaps in the outline. The *structuring element* (SE) is the small shape these operations slide over the image. Its shape and size are ablated.
  5. **Connected components:** keep the big blobs, drop the crumbs.
  6. **Hole filling:** white parts inside the product (a white label) belong to it.
  7. **Optional Canny edges:** the outline of a light product on white is often its only clear signal, so closed edges are added to the mask before hole filling.
- *Change from the brief:* the brief measured ΔE from *pure white*. S1 measures it from the *estimated background colour*. On a white background the two are identical. On a plain coloured or dark background only the second works, and "ΔE from white" is kept as the comparison row `S1_white`.
- *Teach-back (30 s):* "I estimate the background colour from the border, measure how far each pixel is from it in Lab, and threshold that distance. Opening removes specks and closing joins gaps. I keep the big connected pieces and fill holes. It's fast and fully explainable, but it assumes the background is roughly one colour, so stripes and clutter break it."

**S2 GrabCut — `grabcut.py: segment_grabcut()`**
- *What it does:* starts from a rectangle around S1's mask. It learns one colour model for "inside" and one for "outside", and finds the cheapest boundary between them.
- *DIP concepts:* a **Gaussian mixture model (GMM)**, which describes a set of colours as a mix of a few bell curves, and a **graph cut**: pixels are nodes, and cutting between similar neighbours is expensive, so the cut follows edges.
- *Why:* a classical but *adaptive* method. It can cope with backgrounds that aren't one colour. It runs at 512 px for speed, and the mask is scaled back up.
- *Teach-back:* "GrabCut learns colour models of the product and the background from a rectangle, then finds the boundary that separates them most cheaply. It's slower, and it fails on thin objects, because everything inside the rectangle is assumed to probably be product."

**S3 U²-Net — `learned.py: segment_learned()`**
- *What it does:* a pretrained deep network (U²-Net, a salient-object detector) predicts how likely each pixel is to be "the main object". We run it ourselves with `onnxruntime`, and every step is visible:
  1. resize to 320×320;
  2. normalise with ImageNet mean and std;
  3. run the network;
  4. min-max normalise the output;
  5. resize back to the image size;
  6. threshold at 0.5;
  7. the same component and hole clean-up as S1.
- *Models:* `u2netp` (4.4 MB, the default S3) and `u2net` (168 MB, `S3_full`). Licence: Apache-2.0 (original U²-Net). The ONNX files are exported by the rembg project.
- *Why not `rembg.remove()`?* The course guidelines say not to hide the project behind a single pretrained API call. Also, rembg's dependencies (pymatting, numba) are heavy and lag new numpy versions.
- *Teach-back:* "S3 is the AI/CV link: a CNN trained to find the main object in a photo. I do the pre- and post-processing myself, so I can show each step, and I compare it fairly with the classical methods on the same images."

**Mask confidence — `confidence.py: mask_confidence()`**
- *What it does:* scores from 0 to 1 how trustworthy a mask is. It combines how much independent segmenters agree (mean IoU), whether the mask runs off the frame, whether it's broken into many blobs, and whether it's empty or covers the whole image.
- *Why:* in Phase 5, background whitening is only allowed when the mask is confident. A cluttered photo gets a low score, so it's rejected with a reason instead of being "fixed" badly. `reports/figures/seg_confidence.png` checks whether the score really tracks the true IoU.

**Metrics:** **IoU** (Intersection over Union) = overlap ÷ union of predicted and true masks. **Dice** = 2·overlap ÷ (size A + size B). Both are 1 for a perfect mask. Dice is always at least as large as IoU.

**Evaluation protocol (C2):**
- Choices for S1 are tuned on **val**, one factor at a time: SE shape and size, threshold rule, background reference, Canny on/off. Results are reported once on **test**.
- The test sets:
  - **composites:** every test product pasted onto 6 background styles; the true mask is known exactly.
  - **clean:** white-background variants. *Circular for S1*, because the GT came from the same idea; treat it as an upper bound.
  - **degraded:** other defects (noise, blur, border, text…) on white backgrounds.
  - **finegrain:** 103 real photos with human-drawn masks.
- Speed is measured separately, one image at a time (sequentially), so the numbers aren't distorted by parallel processes.

**Hybrid segmenter H — `scripts/select_segmenter.py` (used by the inspection pipeline)**
- *Rule:* run S1 and S3. If their masks agree (IoU(S1, S3) ≥ τ), use S1's sharper outline; otherwise trust S3.
- *How τ was chosen:* on **val** only, by sweeping τ from 0.5 to 1.0. The hybrid is then scored once on test, using the masks cached by the evaluation run. The chosen τ is in `results/segmenter_choice.json`.
- *Why:* each method is good where the other is weak. Agreement between two *independent* methods is also a confidence signal for free.

**What C2 showed** (numbers: Results snapshot → `results/segmentation.json`; pictures: `reports/figures/seg_*.png`)
1. **No single method wins everywhere.** S1 is the most precise and the fastest on plain backgrounds (white, off-white, solid colour). It collapses on textured backgrounds (gradient, smooth noise, stripes, clutter), because "distance from one background colour" stops being meaningful. U²-Net-p is the best all-rounder.
2. **The brief's original "ΔE from white" is clearly worse than "ΔE from the border colour"**, on the val ablation and on test (row `S1_white`). It is acceptable only on near-white backgrounds.
3. **Ablation (val):** Canny edge refinement gave the biggest gain. A fixed threshold of ΔE 5 beat Otsu, because Otsu often splits *inside* the product rather than between product and background. A larger closing SE helped slightly, and ellipse vs rectangle made little difference. See `seg_ablation_se.png`.
4. **The full U²-Net is not better than the small U²-Net-p**, and it is about 4× slower. So the small one is S3.
5. **GrabCut** is robust to texture but slow. It fails on thin objects such as necklaces, because it assumes "inside the rectangle = probably product" (see `seg_comparison.png`).
6. **A coloured border (D10) breaks S1 and S2:** the border colour becomes the "background reference". S3 is unaffected. The hybrid falls back to S3 because the two methods disagree. In the inspection pipeline the border is detected and cropped *before* segmenting (fix order, Phase 5).
7. **On real photos (finegrain) every method drops a lot**, mostly on cluttered user photos. Real packshots on white are segmented well. This is the synthetic-vs-real gap, to be discussed in Phase 7.
8. **Confidence works:** S1's confidence score separates good from bad masks very well (high AUC). In Phase 5 this decides when background whitening is safe.

### 4.10 Product-aware measurements — `src/shelfready/measure/` (Phase 3)
**The idea (USP 1):** every check is computed twice. Once on the **whole image** (the *global* baseline that a naive inspector would use), and once on the **right region** (*product-aware*): the product, the background, or a thin band around the product's edge. `regions.py: make_regions()` builds these regions from the inspection mask. Erosion gives the product interior, dilation gives the background clear of the soft edge, and the difference between the two is the edge band.

| Check | File / function | DIP concept in plain words | Global vs product-aware |
|---|---|---|---|
| Sharpness | `sharpness.py` | **Variance of the Laplacian:** the Laplacian is a second-derivative filter that lights up at edges, and blur removes edges, so the variance drops. **Tenengrad:** the average squared Sobel gradient. **FFT ratio:** the share of energy at high spatial frequencies, after a Hann window. | whole image vs edge band / product |
| Noise | `noise.py` | **Immerkær's method:** a 3×3 kernel that gives zero on smooth, planar image areas, so what's left is noise; its mean absolute response estimates σ. Also an impulse share: pixels far from their 3×3 median indicate salt-and-pepper noise. | whole image vs background (which should be flat) / product |
| Exposure | `exposure.py` | The **L\* histogram**: mean, 5th and 95th percentiles, clipped highlights (a channel stuck at 255) and crushed shadows, and colour saturation. | whole image (dominated by the white canvas) vs product |
| Contrast | `exposure.py` | **RMS contrast** = standard deviation of L\*; also the robust 5–95 percentile spread. | whole image vs product |
| Colour cast | `color.py` | **Mean a\*, b\*** of pixels that should be neutral. The global version is the *gray-world* assumption (the scene averages to grey), so a red product reads as a "red cast". | whole image vs **background**, which should be exactly a\* = b\* = 0 |
| Background | `background.py` | Share of pixels within **ΔE ≤ 3** of pure white, plus local standard deviation (**texture**, from box filters). | share of *all* pixels (falls just because the product is big) vs share of *background* pixels |
| Framing | `framing.py` | **Bounding box** and **centroid** (image moments) → fill ratio, centre offset, and edge contact (cut-off). | box around every non-white pixel (breaks on a coloured background) vs box of the product mask |
| Resolution | `resolution.py` | Pixel size of the *original* upload, plus a **spectral detail ratio**: an enlarged image has little energy near the highest frequencies. | same |
| Text / watermark | `text.py` | **Morphological gradient** (dilation − erosion) → threshold → **closing** to join letters into words (a horizontal SE for normal text, a round SE plus a rotated-rectangle test for diagonal watermarks) → **connected components** filtered by size, aspect ratio and fill. Also **stroke density on the background**. | all candidates vs candidates on the background (packaging text on the product is legitimate) |
| Border | `border.py` | **Row/column profiles** at each edge: grow the band while rows stay uniform and match the outermost row. **Hough transform** counts long straight lines parallel to an edge. A near-white band is just margin, not a frame. | same |

**Evidence maps — `src/shelfready/evidence/maps.py: all_evidence()`:** a block-wise sharpness heatmap, a noise map, a red overlay on non-white background pixels, clipped-pixel overlays, the bounding box with centre and fill %, text boxes (red on the background, orange on the product) and the detected border band. Picture: `reports/figures/evidence_grid.png`.

**Measurement validation — `scripts/extract_features.py: validate()`:** before any measure is trusted, it's checked against the known defect parameters, using train and val only.
- **Spearman ρ:** does the measure rise or fall steadily with the defect severity? It's rank-based, so only the order matters.
- **AUC:** how well does the measure on its own separate defective from clean images? 1 = perfectly, 0.5 = no better than chance.

Results: Results snapshot and `reports/figures/measure_validation.png`.

**What the validation showed (honest reading):**
1. **Product-aware clearly wins for contrast, colour cast and background.** Global contrast is swamped by the white canvas. Global colour cast (gray-world) is fooled by the product's own colour. The global white fraction falls just because the product is big.
2. **Sharpness: no gain from masking on this dataset.** The "dilution" argument needs a lot of flat background, but our clean references fill 87–95% of the frame on purpose. The effect should appear when the product is small (FRAMING images); C1 in Phase 4 tests that properly.
3. **Laplacian variance is the best sharpness measure** (C5): its AUC is above Tenengrad and the FFT ratio.
4. **Two bugs were found by the validation and fixed:**
   - The white margin around products was being read as a "border" on about 1 in 5 clean images. Near-white bands are now ignored, and the border AUC went to 1.0.
   - Diagonal watermarks were missed. A second, orientation-free closing was added.
5. **Exposure is fundamentally ambiguous for a single measure.** A dark product and an under-exposed light product have the same mean L\*: the clean range spans most of the scale. Histogram-shape features (percentiles, saturation, clipping) were added for the learned models.
6. **Text is the weakest check.** Clean products carry packaging text, and because products fill about 90% of the frame, overlay text mostly lands *on* the product. Worse, the segmenter sometimes counts a bold overlay as part of the product (see the TEXT row of `evidence_grid.png`). This goes in the failure analysis. A learned text detector (C7, EasyOCR) is the obvious remedy, but it's a COULD item.

### 4.11 Decision layer — `src/shelfready/decide/` (Phase 4, comparisons C1 and C3)
- *What it does:* turns the measurements into a list of defects (with severities) and then into a verdict for a marketplace profile.
- *Verdict policy — `verdict.py`, `configs/profiles/*.yaml` → `checks`:* each profile says, per defect, whether it's enforced, from which severity it counts, and up to which severity it may be auto-fixed.
  - No violation → **PASS**.
  - Any violation beyond its fixable severity, any text, or a product cut off at the edge → **REJECT**.
  - Otherwise → **AUTO_FIX**.
  - The same defects can therefore give different verdicts under different profiles (tested in `tests/test_decide.py`).
- *Methods:*
  - **B0 / B1 rules (`rules.py`):** one measure per defect. B0 uses the whole-image version, B1 the product-aware one; that's the *only* difference, so B0 vs B1 is a clean test of USP 1 (C1). The threshold isn't hand-picked: each rule asks "is this more extreme than nearly all **clean training images**?" (empirical CDF of the clean distribution).
  - **M1 gradient boosting (`models.py`):** LightGBM. For each defect, one 4-class model (severity 0–3) on all 75 DIP features. *Gradient boosting* builds many small decision trees one after another, each correcting the previous ones' mistakes. Feature importances (`decision_m1_importance.png`) keep it explainable.
  - **M1g / M1a (ablation):** the same GBM on global-only or product-aware-only features, as a second test of C1 inside a learned model.
  - **M2 CNN embeddings (`embeddings.py`):** a frozen ResNet-18 pretrained on ImageNet turns each image into 512 numbers, and a logistic regression per defect sits on top. No fine-tuning.
  - **M3 fusion:** the GBM on DIP features plus 32 PCA-compressed CNN numbers.
- *Operating point (`calibrate.py`):* one threshold per method, chosen on **val** to maximise macro-F1 while keeping the false-reject rate at or below 5%. It's reported once on **test**. `decision_curves.png` shows the full recall vs false-reject trade-off (USP 4).
- *Metric definitions:*
  - **macro-F1:** the mean of the 10 per-defect F1 scores.
  - **defect recall:** the share of defective images that get at least one flag.
  - **false-reject rate:** the share of clean images that get at least one flag.
  - **macro AUC:** threshold-free ranking quality.

**What C1 and C3 showed** (numbers: Results snapshot → `results/decision.json`; figures `decision_*.png`):
1. **C1 is confirmed twice.** Product-aware rules (B1) beat global rules (B0) on macro-F1 and macro-AUC. The same holds inside gradient boosting: product-aware-only features beat global-only features. The gains are largest for colour cast, contrast and noise, exactly where Phase 3 predicted.
2. **Learning on top of DIP features helps a lot.** M1 clearly beats the best rules, because it can combine several measures. For exposure, for example, no single number works.
3. **CNN embeddings alone (M2) are the weakest learned method.** A 224 px ImageNet embedding doesn't encode "exactly white", "fill ratio" or "pixel count". Its scores are also badly calibrated across the 10 defect models: at any threshold that keeps false rejects under 5%, it flags almost nothing. Its macro-AUC shows it ranks defects better than chance, but worse than any DIP-feature method.
4. **Fusion (M3) ≈ M1.** The CNN adds nothing measurable on top of the DIP features. M3 was chosen as the deployment model only because it had the highest *val* macro-F1, a rule fixed before looking at test; the gap to M1 is within noise.
5. **Weak spots that stay weak:** text/watermark and exposure (see Phase 3 for why).
6. **Real holdout:** not run yet; it needs your labels (`scripts/label_holdout.py`).

### 4.12 Inspection — `src/shelfready/inspect.py: inspect()`
- *What it does:* runs the whole chain on one image.
  1. Working copy.
  2. **Border guard:** if a coloured frame is detected, segment only the inside, because a frame breaks the background estimate (found in Phase 2).
  3. Hybrid segmentation.
  4. All measurements.
  5. The deployed model (`data/models/inspector.joblib`, chosen on val).
  6. Flags, severities and the profile verdict.
  7. **D11 JPEG rule** (§4.16): the DCT quality estimate is measured on the *original* upload (resizing would smear the 8×8 grid) and compared with the calibrated threshold from `results/jpeg_check.json`. It is a rule next to the model, not part of it.
- *Each violation records:* rule ID, measured key value with its unit, the clean-catalogue 1–99% range for context, model score vs threshold, evidence map, whether it's fixable, and a seller message.
- *A non-white background is only "fixable" if the mask confidence is at least `fix.min_mask_confidence`.* That threshold was chosen on val by `scripts/calibrate_mask_confidence.py`: at least 95% of accepted masks must have IoU ≥ 0.9. Plain backgrounds pass; cluttered ones are rejected with a reason.

### 4.13 Auto-fix + re-verify — `src/shelfready/fix/` (Phase 5, comparisons C4, C6)
*Fix order — `pipeline.py`:*

| # | Step | DIP concept | Why here |
|---|---|---|---|
| 0 | JPEG deblocking (`deblock.py`) | grid-aware / bilateral smoothing across 8×8 block edges | first, on the original grid. **No profile enables it** (`fix_max_sev: 0`): it gains ≈ 0.5 dB at best, see §4.16 |
| 1 | Border → painted white | uses the band width from `border.py` | a frame corrupts every later estimate |
| 2 | **White balance from the background** (`white_balance.py`) | per-channel (von Kries) gains so the background's median colour becomes (255, 255, 255) | **must come before background whitening**, which would destroy its reference. *This deliberately changes the brief's order.* |
| 3 | Background whitening (`background.py`) | erosion → Gaussian-feathered alpha → compositing onto white | only with a confident mask |
| 4 | Tone (`tone.py`) | gamma (power law) to reach the clean-catalogue highlight/shadow targets; linear contrast stretch around the product mean; CLAHE compared | needs correct colours first; applied to the product only |
| 5 | Denoise (`denoise.py`) | median for impulse noise, non-local means for Gaussian noise; Gaussian and bilateral compared | **before** sharpening, or sharpening amplifies the grain (order experiment) |
| 6 | Sharpen (`sharpen.py`) | unsharp masking: image + amount × (image − blurred image) | mild blur only |
| 7 | Reframe (`geometry.py`) | crop to the product box, rescale to 90% fill, centre on a white square | geometry after the colour work |
| 8 | Upscale (`geometry.py`) | interpolation: nearest, bilinear, bicubic and Lanczos compared (C6) | last; the output is labelled "upscaled — limited detail" |

*Re-verify:* the fixed image goes through the **full inspection again**. The final verdict is AUTO_FIXED only if it now passes; otherwise it's REJECT with the remaining reason. Example: a product at 30% fill gets enlarged 3× by reframing, and re-inspection then correctly finds it blurred.

*Evaluation — `scripts/eval_restoration.py`:*
- **A, component comparison (C4/C6):** each fix alternative on test images with one defect, compared with the exact clean reference. **PSNR** (peak signal-to-noise ratio, in dB; higher means closer) and **SSIM** (structural similarity, 0–1; compares local structure the way the eye does).
- **B, order experiment:** blur then noise, fixed in both orders.
- **C, end-to-end:** every test image inspected, fixed and re-inspected. **Fix success rate** = the share of attempted fixes that pass re-inspection.

**What C4 / C6 and the loop showed** (numbers: Results snapshot → `results/restoration.json`; figures `restoration_*.png`):
1. **White balance: the background reference beats gray-world by a wide margin.** Gray-world is pulled towards the product's colour.
2. **Denoising: no single filter wins; the noise type decides.** Non-local means is best for Gaussian noise, and the median filter is best for salt-and-pepper (impulse) noise. The bilateral filter and NLM fail on impulses, and the Gaussian blur filter is mediocre on both. The automatic chooser sometimes misses impulse noise and sends it to NLM; that's a known weakness of its impulse detector.
3. **Order matters:** denoise → sharpen beats sharpen → denoise, and sharpening alone makes noisy images *worse*, because it amplifies the grain.
4. **Tone:** gamma to the clean-catalogue targets is the right tool for exposure. A linear stretch to the clean spread is the right tool for low contrast. CLAHE raises local contrast but moves away from the original.
5. **Background whitening** recovers most of the quality, but not all. The gap between the inspection mask and the true mask is the price of imperfect segmentation.
6. **Upscaling (C6):** Lanczos ≥ bicubic > bilinear > nearest. Lanczos is the configured method.
7. **End to end:** most auto-fixes pass re-inspection, and the average image gets much closer to the clean original. Fixes that fail re-inspection are *rejected* with the remaining reason, which is the purpose of the loop.
8. **Two evaluation bugs were found and fixed before reporting:** a Python late-binding bug made all four interpolation methods identical, and exact restorations gave infinite PSNR (now capped at 60 dB).

### 4.14 Report card, CLI and demo — `src/shelfready/report/report_card.py`, `cli.py`, `app/streamlit_app.py` (Phase 6)
- **Report card:** `report.json` (the brief's §8.6 schema plus segmentation info), `evidence/*.png`, `mask.png`, `fixed.png`, and a one-page `panel.png` (original | mask | evidence per violation | fixed | verdict and seller messages).
- **CLI:** `python -m shelfready inspect <file|folder> --profile strict_white_bg --fix --out out/` writes one report card per image plus `out/summary.csv`. Ten demo images are in `data/samples/`.
- **Streamlit demo:** `streamlit run app/streamlit_app.py`. Pages:
  - **Seller upload (the real-world use case):**
    - What happens: a seller uploads photos, or a .zip, before listing. Each photo is inspected, fixed when allowed, and re-inspected.
    - What the seller sees:
      - counts of photos ready to list, fixed automatically, and needing a new photo;
      - for each photo, the evidence image and a plain-language instruction;
      - a download of the listing-ready images (originals that passed plus fixed copies) and a `summary.csv`.
    - Ten demo photos are built in (`data/samples/`).
  - **Pipeline walkthrough:** one image through all 8 stages, with every intermediate image visible.
    1. **Preprocess:** working copy, Lab/HSV/gray channels, L\* histogram.
    2. **Segment:**
       - S1 steps: ΔE map → threshold → opening/closing → components → filled mask;
       - U²-Net saliency and mask;
       - the S1/S3 agreement and the mask confidence.
    3. **Regions:** product, edge band and background overlay, plus which check uses which region.
    4. **Measure:**
       - each check's product-aware value next to its whole-image value and the clean-catalogue range;
       - the operator responses: |Laplacian|, the FFT spectrum, the Immerkær residual, ΔE from white;
       - all evidence maps.
    5. **Decide:** model scores against the validation threshold, the profile's checks, the violations.
    6. **Fix:** the image after **each** fix step, in order, with the DIP concept. This uses the new `trace=True` option of `inspect_fix_verify`.
    7. **Re-verify:** before/after, the measured values before and after the fix, and the download of the fixed image.
    8. **Report card:** the same JSON as the CLI and the API.
  - **Compare profiles:** the same image under all three profiles, side by side.
  - **Results dashboard:** headline numbers, decision/segmentation/fix tables and key figures, all read live from `results/*.json`.
  - **Label real holdout:** sliders per defect; saves to `data/manifests/real_holdout.csv`.

### 4.15 Evaluation and failure analysis — `scripts/make_figures.py`, `benchmark_runtime.py` (Phase 7)
- **Severity curves** (`reports/figures/severity_curves.png`): detection rate at severities 1, 2 and 3 for every defect, comparing B0, B1 and the deployed model. Each point covers only about 8–23 test images, so read the trends, not the decimals.
  - Severe defects are usually caught more often than mild ones. Mild blur is the exception: the learned model catches it better than the rules at every severity.
  - B1 beats B0 most visibly for colour cast and noise.
  - Text and exposure stay low at every severity.
- **Runtime and memory** (`results/runtime.json`): 100 test images run one at a time in one process, timing preprocessing, segmentation, measurement, the decision model, and fix + re-inspection when needed. Peak memory is about 1 GB, mainly the two neural networks: U²-Net and ResNet-18. The **images per minute** figure is in the Results snapshot.
- **Failure gallery** (`reports/figures/failure_gallery.png`, `results/failure_gallery.json`): 8 failures, each **selected automatically by a rule** (for example "first severity-3 text image the model did not flag", or "lowest U²-Net IoU on a real photo"), so they aren't cherry-picked. Each one shows the measured values, the likely cause and a remedy:
  1. **Text missed:** a bold overlay is absorbed into the product mask, and packaging text hides it.
  2. **Exposure missed:** product colour is confused with exposure.
  3. **False reject:** a white, low-texture cabinet reads as blurred.
  4. **Light, printed packaging:** the learned mask fails badly (IoU shown in the figure) and S1 disagrees, so the hybrid trusts the wrong one.
  5. **Cluttered real photo:** correctly rejected because the mask has low confidence.
  6. **A fix that fails re-verification:** denoising leaves the image flagged as low-contrast, so it's rejected with that reason.
  7. **A false flag on a clean image, followed by an unnecessary gamma fix:** it still "passes", but it has moved away from the original. Compliance is not the same as fidelity.
  8. **Over-cautious confidence:** a perfect learned mask on stripes is still not trusted, because confidence depends on S1.
- **Synthetic vs real gap** (`results/gap.json`):
  - **Segmentation** quality drops sharply from synthetic composites to real photos, mostly on cluttered user photos (real packshots on white are fine).
  - **Decisions:** the real-holdout comparison is *not run yet*, because it needs your labels. Once they exist, `python scripts/eval_decision.py` reports real-holdout metrics automatically, and `make_figures.py` puts them next to the synthetic ones.

### 4.16 D11 JPEG compression artefacts — `measure/jpeg.py`, `fix/deblock.py`, `scripts/eval_jpeg.py` (COULD tier)
- **What it does:** flags images that were saved with heavy JPEG compression (rule `QLT-JPEG`), shows where the 8×8 blocks are, and tells the seller to upload the original.
- **DIP concept:** JPEG cuts the image into 8×8 blocks and takes each block's **2-D DCT** (a frequency transform). It then **quantises** each coefficient: divides by a step Q (large for low quality) and rounds. Two traces stay in the decoded image:
  1. **Block edges.** Neighbouring blocks no longer match at their border. This is the *spatial* view.
  2. **Quantisation memory.** On the right 8×8 grid, the DCT coefficients of the decoded image are still (almost) exact multiples of Q. This is the *frequency-domain* view.
- **Two measures, compared fairly (choice on val):**
  - **Blockiness ratio (baseline), `measure_jpeg`:**
    - Take the mean |horizontal difference| per column and fold it by column mod 8. Score = strongest phase ÷ second-strongest (same for rows).
    - This is offset-invariant, and it ignores 2×/4× nearest-neighbour upscales, which light up 2 or 4 phases equally.
    - It is **content-dependent**: a smooth image at quality 85 can score higher than a textured one at quality 30.
  - **DCT quality estimate (deployed), `estimate_quality`:**
    1. **Use only trustworthy blocks.** Drop blocks with any clipped R, G or B value: clipping changes the Y the encoder saw, and this bug was found while building the measure. Count identical blocks (a uniform background) once.
    2. **Find the grid.** Of the 64 possible offsets, pick the one where the most AC coefficients are exactly zero, because the quantiser zeroes them only on the true grid.
    3. **Estimate the step Q** for DC and five low-frequency AC coefficients: the largest Q for which the values sit on multiples of Q (mean cos(2πc/Q) ≥ 0.7). A coefficient with too few clearly non-zero values gives no evidence; it is skipped instead of counting as "Q = 1".
    4. **Convert to quality.** Divide Q by the standard IJG luminance table to get libjpeg's quality scale. Invert it to an **estimated JPEG quality (0–100)**, a number a seller understands.
- **Protocol:**
  - Each val/test synthetic image is re-encoded once: PNG, q95, q85 or q75 count as acceptable; q30, q15 and q5 are severity 1, 2 and 3.
  - Threshold: max F1 on val with ≤ 5% false flags.
  - **Real published images** (900 ABO catalogue JPEGs, 103 finegrain photos) have no D11 labels, so we report their *flag rate*.
- **Result** (numbers in §6):
  - The DCT estimate recovers the encoder's quality almost exactly. It separates acceptable from heavy compression on test with no false flags, and flags almost none of the real images.
  - The blockiness baseline confuses smooth content with compression. It flags a noticeable share of the real images and misses a fifth of the compressed ones.
  - The deployed detector is the DCT estimate.
  - The few real catalogue images it does flag estimate at quality ≈ 20. The one I inspected visually shows clear ringing and blocking around its printed text.
- **Fix policy: never auto-fixed (`fix_max_sev: 0` in every profile).** Five deblocking filters were compared by PSNR against the image before JPEG: Gaussian, bilateral, an H.264-style grid-aware filter (only the 2 pixels each side of a grid line, only where the step is small), grid + bilateral, and NLM. The best gains are about half a dB at q30 and nothing at q15 or q5. Quantisation threw the detail away, and smoothing cannot bring it back, so the honest action is to reject and ask for the original. The deblocking code stays for a profile that wants cosmetic deblocking.
- **Inspector integration:**
  - D11 is a **calibrated rule outside the trained model**. The model is untouched, and the rule is read from `results/jpeg_check.json` by `inspect.jpeg_rule()`.
  - It is measured on the **original upload**, because resizing to the working size smears the 8×8 grid.
  - Evidence map: `evidence/jpeg.png` (block-edge jump ÷ in-block gradient per block).

### 4.17 HTTP API — `src/shelfready/api.py` (COULD tier: industry integration)
- **What it does:** the same inspection as the CLI and the demo, behind an HTTP endpoint, so a marketplace's upload service could call it. Start it with `python -m shelfready serve` (or `uvicorn shelfready.api:app`). Interactive docs are at `http://localhost:8000/docs`.
- **Endpoints:**
  - `GET /health`: status, and whether the trained models and the D11 rule are present.
  - `GET /profiles`: the illustrative profiles and their `checks`.
  - `POST /inspect`: upload a file (multipart). Query options are `profile`, `fix` and `include_images`. It returns the same report card as the CLI (`report_card.build_card`); with `include_images=true` it adds base64 PNGs of the mask, the evidence maps and the fixed image.
- **Errors are explicit:**
  - unknown profile → 404;
  - undecodable upload → 400;
  - more than 20 MB → 413;
  - models missing → 503, with the command that creates them.
- **Design note:** inspection is CPU-bound, so the endpoint is a normal function; FastAPI runs it in its thread pool. No new logic lives here, so every result in this guide also holds for the API.
- **Tests:** `tests/test_api.py`. The test that runs a real inspection is skipped when the trained models are absent.

**What this means for the project (the honest conclusion):** ShelfReady is strong on the checks that are about the **background, framing, resolution, borders, colour cast and noise**, which are exactly the ones product-aware measurement makes possible. It is weak on **text** and **exposure**, where a single image has no reliable reference. The fix loop is safe by design: anything it can't verify is rejected with a reason instead of being shipped.

## 5. Data
Full details are in `docs/DATASET.md`, the dataset card. Its counts are generated from `results/dataset_stats.json`.
- **Clean sources:** Amazon Berkeley Objects (CC BY 4.0). We downloaded 900 candidates and curated them to about 400 compliant clean references, each on a 1024×1024 pure-white canvas.
- **Synthetic set:** 6 variants per source with defects D01–D10 at 3 severities. Labels, parameters and GT masks are stored in `data/manifests/synthetic.csv`.
- **Split:** a group split by source, 70/15/15.
- **Real holdout:** the 103 finegrain photos (MIT licence), to be hand-labelled with `scripts/label_holdout.py`. Their 120 human-made masks are also used for real-photo segmentation testing in Phase 2.
- **Rebuild everything:** `python scripts/build_dataset.py` (about 15 min on CPU the first time, mostly downloading; cached after that). `--quick` builds a 30-source subset.

## 6. Results snapshot
<!-- RESULTS_SNAPSHOT_START -->
**`results/dataset_stats.json`** (generated 2026-11-04T19:52:01+00:00)

Clean sources kept: 400 of 900 candidates (262 product types). Split train/val/test: sources 280/60/60, synthetic images 1680/360/360. Full tables: `docs/DATASET.md` §7.

**`results/decision.json`** (generated 2026-11-04T21:08:48+00:00)

Synthetic test n=360 (threshold chosen on val n=360); real holdout: not run yet — no holdout images labelled.

| method | macro-F1 | defect recall | false-reject rate | macro AUC | verdict acc. (strict) | ms/image* |
|---|---|---|---|---|---|---|
| B0 rules, global | 0.502 | 0.703 | 0.058 | 0.838 | 0.672 | 757 |
| B1 rules, product-aware | 0.579 | 0.727 | 0.067 | 0.887 | 0.703 | 1596 |
| M1 GBM, DIP features | 0.796 | 0.875 | 0.029 | 0.957 | 0.825 | 1596 |
| M1g GBM, global features only | 0.709 | 0.812 | 0.077 | 0.921 | 0.772 | 757 |
| M1a GBM, product-aware only | 0.770 | 0.855 | 0.038 | 0.958 | 0.808 | 1596 |
| M2 CNN embeddings + LR | 0.000 | 0.000 | 0.000 | 0.772 | 0.289 | 1596 |
| M3 fusion GBM (DIP + CNN) | 0.790 | 0.875 | 0.058 | 0.959 | 0.814 | 1596 |

Deployment model (chosen on val): **M3 fusion GBM (DIP + CNN)**.

_*ms = segmentation + measurement (timed inside 6 parallel workers, an upper bound) + model._

**`results/failure_gallery.json`** (generated 2026-11-04T21:38:48+00:00)

8 automatically selected failure cases (figure `reports/figures/failure_gallery.png`): Text/watermark missed; Exposure defect missed; False reject of a clean image; Light product on white: learned mask fails; Cluttered real photo; Auto-fix fails re-verification; Fix passes but moves away from the original; Good mask, but not trusted for whitening.

**`results/gap.json`** (generated 2026-11-04T21:38:48+00:00)

Hybrid segmentation IoU: synthetic composites 0.910 vs real photos 0.579.
Decision on real holdout: not run yet — holdout not labelled (scripts/label_holdout.py or the Streamlit page)

**`results/jpeg_check.json`** (generated 2026-11-05T18:02:52+00:00)

D11 JPEG artefacts (COULD) — val/test synthetic images re-encoded at PNG/q95/q85/q75 (acceptable) or q30/q15/q5 (severity 1/2/3); threshold on val (max F1, false flags ≤ 5%). Deployed: **dct_quality** (flag if `jpeg_quality_est` ≤ 52.50).

| detector | val F1 | test AUC | test F1 | test recall | test false-flag rate | flag rate ABO JPEGs | flag rate finegrain |
|---|---|---|---|---|---|---|---|
| blockiness | 0.884 | 0.947 | 0.864 | 0.788 | 0.041 | 0.166 | 0.117 |
| dct_quality | 0.995 | 0.995 | 0.997 | 0.995 | 0.000 | 0.003 | 0.000 |

Deployed detector, test flag rate by encoding: png: 0.00 (n=75), 95: 0.00 (n=27), 85: 0.00 (n=32), 75: 0.00 (n=37), 30: 1.00 (n=73), 15: 1.00 (n=51), 5: 0.98 (n=65); severity exact among detected: 0.995.

Real published images (no D11 labels → flag rate, not a measured error rate): ABO catalogue JPEGs n=900, median estimated quality 66, flagged 0.003; finegrain photos n=103, median estimated quality 96, flagged 0.000.

Deblocking (test, PSNR dB vs the image before JPEG):

| method | sev 1 (q30) | sev 2 (q15) | sev 3 (q5) |
|---|---|---|---|
| none | 37.89 | 34.57 | 28.01 |
| gaussian | 36.59 | 34.29 | 28.20 |
| bilateral | 38.36 | 34.85 | 28.05 |
| grid | 38.10 | 34.74 | 28.04 |
| grid+bilateral | 38.30 | 34.85 | 28.05 |
| nlm | 37.69 | 35.03 | 27.77 |

Full inspector on clean test references (strict_white_bg): q30: n=60, QLT-JPEG 1.00, final {'REJECT': 60}; q75: n=60, QLT-JPEG 0.00, final {'PASS': 54, 'REJECT': 3, 'AUTO_FIXED': 3}; no_jpeg: n=60, QLT-JPEG 0.00, final {'PASS': 55, 'AUTO_FIXED': 3, 'REJECT': 2}. D11 measurement time 1168 ms/image, timed inside 6 parallel workers next to the deblocking runs (an upper bound; the sequential per-stage cost is in `runtime.json`).

**`results/measure_validation.json`** (generated 2026-11-04T21:01:21+00:00)

2503 images featurised, 75 features. Train+val images that are clean or carry only the checked defect:

| check | n | global ρ | global AUC | product-aware ρ | product-aware AUC |
|---|---|---|---|---|---|
| sharpness: Laplacian variance | 667 | -0.597 | 0.969 | -0.600 | 0.971 |
| sharpness: Tenengrad | 667 | -0.503 | 0.892 | -0.447 | 0.845 |
| sharpness: FFT high-frequency ratio | 667 | -0.534 | 0.916 | -0.482 | 0.878 |
| noise σ (Immerkær) | 660 | +0.617 | 0.997 | +0.621 | 1.000 |
| exposure: mean L* | 660 | +0.237 | 0.563 | +0.238 | 0.542 |
| contrast: RMS of L* | 659 | -0.133 | 0.607 | -0.466 | 0.872 |
| colour cast: chroma | 670 | +0.541 | 0.915 | +0.698 | 0.997 |
| background: white fraction | 642 | -0.572 | 0.998 | -0.729 | 1.000 |
| framing: fill ratio | 678 | -0.658 | 1.000 | -0.652 | 0.995 |
| resolution: longest side | 656 | -1.000 | 1.000 | -1.000 | 1.000 |
| exposure: 95th percentile L* | 660 | +nan | 0.500 | +0.158 | 0.585 |
| exposure: clipped highlights | 660 | +0.107 | 0.520 | +0.089 | 0.564 |
| text: candidate area | 665 | +0.075 | 0.554 | +0.145 | 0.577 |
| text: stroke density | 665 | +0.063 | 0.550 | +0.260 | 0.609 |
| border: band width | 672 | +1.000 | 1.000 | +1.000 | 1.000 |

**`results/restoration.json`** (generated 2026-11-09T09:57:19+00:00)

C4/C6 — mean PSNR (dB) / SSIM vs the exact clean reference, test images with one defect (oracle type):

| defect | method | PSNR | SSIM | ms | n |
|---|---|---|---|---|---|
| D01 | (degraded, no fix) | 32.76 | 0.929 | 0 | 25 |
| D01 | unsharp amount 0.5 | 33.46 | 0.932 | 54 | 25 |
| D01 | unsharp amount 1.0 | 34.04 | 0.934 | 53 | 25 |
| D01 | unsharp amount 2.0 | 34.54 | 0.935 | 52 | 25 |
| D02 gaussian | (degraded, no fix) | 28.64 | 0.548 | 0 | 7 |
| D02 gaussian | auto (median if impulses else NLM) | 34.16 | 0.950 | 661 | 7 |
| D02 gaussian | bilateral | 31.58 | 0.732 | 20 | 7 |
| D02 gaussian | gaussian | 32.04 | 0.900 | 1 | 7 |
| D02 gaussian | median | 33.85 | 0.832 | 2 | 7 |
| D02 gaussian | nlm | 34.16 | 0.950 | 676 | 7 |
| D02 salt_pepper | (degraded, no fix) | 19.87 | 0.552 | 0 | 11 |
| D02 salt_pepper | auto (median if impulses else NLM) | 34.39 | 0.927 | 167 | 11 |
| D02 salt_pepper | bilateral | 19.87 | 0.547 | 21 | 11 |
| D02 salt_pepper | gaussian | 28.58 | 0.678 | 1 | 11 |
| D02 salt_pepper | median | 38.56 | 0.977 | 2 | 11 |
| D02 salt_pepper | nlm | 20.29 | 0.572 | 660 | 11 |
| D03 | (degraded, no fix) | 20.84 | 0.920 | 0 | 17 |
| D03 | CLAHE | 21.18 | 0.917 | 78 | 17 |
| D03 | gamma (to clean targets) | 26.21 | 0.948 | 148 | 17 |
| D03 | stretch | 20.74 | 0.915 | 136 | 17 |
| D04 | (degraded, no fix) | 26.05 | 0.950 | 0 | 17 |
| D04 | CLAHE | 25.69 | 0.971 | 79 | 17 |
| D04 | gamma | 18.30 | 0.901 | 140 | 17 |
| D04 | stretch (to clean spread) | 28.61 | 0.958 | 153 | 17 |
| D05 | (degraded, no fix) | 21.39 | 0.988 | 0 | 17 |
| D05 | gray-world | 25.52 | 0.994 | 44 | 17 |
| D05 | white patch on background | 34.73 | 0.996 | 67 | 17 |
| D06 | (degraded, no fix) | 16.03 | 0.904 | 0 | 15 |
| D06 | whitening, inspection mask | 31.05 | 0.983 | 68 | 15 |
| D06 | whitening, true mask (upper bound) | 36.11 | 0.992 | 68 | 15 |
| D08 | bicubic | 38.68 | 0.980 | 3 | 15 |
| D08 | bilinear | 36.20 | 0.973 | 1 | 15 |
| D08 | lanczos | 38.97 | 0.980 | 4 | 15 |
| D08 | nearest | 31.54 | 0.959 | 1 | 15 |
| D09 | (degraded, no fix) | 25.42 | 0.981 | 0 | 10 |
| D10 | (degraded, no fix) | 14.28 | 0.936 | 0 | 17 |
| D10 | paint detected border white | 56.48 | 1.000 | 1 | 17 |

Order experiment (blur + noise): degraded: 29.05 dB / 0.671, denoise → sharpen: 32.17 dB / 0.931, sharpen only: 26.13 dB / 0.450, sharpen → denoise: 29.90 dB / 0.916

Reframing: mean |fill − 0.9| = 0.0004, mean centre offset = 0.037 (n=12).

End-to-end (strict_white_bg, 360 test images): first verdicts {'AUTO_FIX': 137, 'PASS': 130, 'REJECT': 93}, final {'PASS': 130, 'REJECT': 116, 'AUTO_FIXED': 114}. **Fix success rate 0.832** (among truly fixable: 0.836). PSNR 24.26 → 35.46 dB, SSIM 0.910 → 0.971; fixes lowering PSNR: 0.117.

| flagged defect | attempted | success rate |
|---|---|---|
| D01 | 17 | 0.706 |
| D02 | 19 | 0.684 |
| D03 | 2 | 0.500 |
| D04 | 22 | 0.955 |
| D05 | 29 | 0.897 |
| D06 | 7 | 1.000 |
| D07 | 22 | 0.682 |
| D08 | 10 | 1.000 |
| D10 | 31 | 0.968 |

**`results/runtime.json`** (generated 2026-11-09T10:00:25+00:00)

100 images, sequential, one process (22 logical cores, 16.6 GB RAM): stages preprocess 1 ms, segment 361 ms, measure 771 ms, decide 91 ms; fix + re-inspect 1411 ms when a fix runs (32% of images). Total per image: mean 1696 ms, p95 2855 ms → **35.0 images/minute**; peak memory 1117 MB.

**`results/segmentation.json`** (generated 2026-11-04T20:27:55+00:00)

S1 configuration selected on val: `{'se_shape': 'ellipse', 'close_kernel': 11, 'threshold': 5.0, 'reference': 'border', 'canny_refine': True}`

Mean IoU on **test** (Dice in brackets); ms = sequential ms/image at 1024 px:

| method | composites (n=360) | clean (n=104) | degraded (n=222) | finegrain (n=103) | ms/image |
|---|---|---|---|---|---|
| S1 | 0.623 (0.720) | 0.991 (0.995) | 0.825 (0.868) | 0.338 (0.416) | 80 |
| S1_white | 0.367 (0.508) | 0.991 (0.995) | 0.744 (0.802) | 0.296 (0.372) | 71 |
| S2 | 0.877 (0.920) | 0.937 (0.960) | 0.830 (0.876) | 0.435 (0.529) | 1745 |
| S3 | 0.911 (0.941) | 0.918 (0.945) | 0.899 (0.931) | 0.590 (0.674) | 150 |
| S3_full | 0.919 (0.947) | 0.914 (0.943) | 0.891 (0.924) | 0.585 (0.664) | 627 |
| **H hybrid** (τ=0.7 on val) | 0.910 (0.940) | 0.942 (0.958) | 0.909 (0.937) | 0.579 (0.667) | ≈ S1 + S3 |

Hybrid uses S1 on: composites 39%, clean 91%, degraded 74%, finegrain 27% of images (otherwise S3).

_'clean' is circular for S1 (GT masks were made by the same idea) — an upper bound only; 'degraded' is partly so (same GT, degraded pixels)._

Composite IoU by background style:

| style | S1 | S1_white | S2 | S3 | S3_full |
|---|---|---|---|---|---|
| clutter | 0.502 | 0.338 | 0.638 | 0.821 | 0.841 |
| gradient | 0.534 | 0.328 | 0.903 | 0.935 | 0.946 |
| off_white | 0.944 | 0.551 | 0.952 | 0.913 | 0.911 |
| smooth_noise | 0.332 | 0.328 | 0.855 | 0.932 | 0.939 |
| solid | 0.984 | 0.328 | 0.944 | 0.944 | 0.949 |
| stripes | 0.440 | 0.328 | 0.970 | 0.922 | 0.930 |

Mask confidence vs true IoU:

| mask | Spearman ρ | AUC (flag IoU<0.8) | share IoU<0.8 |
|---|---|---|---|
| S1 | 0.867 | 0.988 | 0.458 |
| S3 | 0.632 | 0.885 | 0.200 |
<!-- RESULTS_SNAPSHOT_END -->

## 7. Decisions log
| Date | Decision | Reason |
|---|---|---|
| 2026-11-04 | Solo project, CPU-only, deadline under 3 weeks → MUST tier first, ~400 clean images, ~100 real holdout | Fits the timeline; the brief allows 400–600 images |
| 2026-11-04 | Python 3.12 (via uv) in `.venv` | The system Python was a 3.10 release candidate (pre-release); 3.12 is stable and in the brief's range |
| 2026-11-04 | torch/torchvision CPU-only build | No GPU; the CPU build is much smaller |
| 2026-11-04 | `rembg` (U²-Net) deferred to Phase 2 | It is a heavy dependency; the brief says to ask first |
| 2026-11-04 | Package installed in editable mode (`-e .` in requirements) | `python -m shelfready` works from anywhere and the tests import the real code |
| 2026-11-05 | Clean sources from ABO (CC BY 4.0), fetched image by image | Licence is clear, images are full resolution on white backgrounds, and per-file access avoids the 110 GB archive. The student's `Images/` folder (Myntra) was dropped: unknown licence, and 329 of its images were 60×80 thumbnails |
| 2026-11-05 | finegrain-product-masks-lite (MIT) used as the real holdout and as a real-photo segmentation test set | Suggested by the student. Its human-made masks avoid testing the classical segmenter against masks made by the same method |
| 2026-11-05 | Clean references normalised: pure-white background, square 1024 px canvas, product fills 90%, centred | Raw ABO backgrounds are often near-white, not exactly white, and fill ratios vary. Without this, "clean" images would break the strict profile and the false-reject rate would be meaningless |
| 2026-11-05 | Every variant starts from a random compliant base render (flip, fill 0.87–0.95, shift ≤ 2%) | Avoids exact duplicate clean images. The reference is rebuilt from the stored `base_params` |
| 2026-11-05 | LOW_CONTRAST applied to the product only; COLOR_CAST applied to the whole image | Squeezing the background would also make it grey (a second, unlabelled defect). A colour cast really does tint the whole photo, including the background |
| 2026-11-05 | Pairs never combined: BLUR+LOW_RES, EXPOSURE+LOW_CONTRAST, COLOR_CAST+NON_WHITE_BG | The correct label would be ambiguous |
| 2026-11-05 | Variant seeds come from the source ID | A source's variants are identical in the full and `--quick` builds, so the image cache stays valid |
| 2026-11-05 | S1 measures ΔE from the border-estimated background colour, not from pure white | Identical on white; works on plain coloured backgrounds. Kept "from white" as an ablation row, and it loses on val and test |
| 2026-11-05 | U²-Net run directly with onnxruntime (u2netp 4.4 MB; u2net 168 MB for comparison), not `rembg` | The guidelines say not to hide behind a single pretrained API call; this shows every pre- and post-processing step. Also avoids rembg's heavy pymatting/numba dependencies |
| 2026-11-05 | Segmentation benchmark uses dedicated composites (every val/test source × 6 background styles) | The natural D06 images were too few for per-style numbers (34 in test). Composites have an exact GT |
| 2026-11-05 | Accuracy evaluated in parallel; speed timed separately, one image at a time | Sequential evaluation of all methods would take more than 30 min; timing in parallel would be distorted by contention |
| 2026-11-05 | Inspection segmenter = hybrid (S1 if IoU(S1, S3) ≥ τ else S3), τ chosen on val | Better than S3 alone on clean and degraded images, equal on composites, slightly lower on real photos. Its agreement value doubles as a confidence signal |
| 2026-11-05 | Measures validated on train+val only (Spearman ρ vs severity, AUC vs clean) before any is used | Test stays untouched for Phase 4; bad measures are caught before they mislead a model |
| 2026-11-05 | Near-white edge bands are not borders; text detection adds an orientation-free pass and background stroke density | Bugs found by the validation (19% false borders on clean images; diagonal watermarks missed) |
| 2026-11-05 | Profiles gained a label-level `checks` block (enforce, min_sev, fix_max_sev) | Turns defects into verdicts in one transparent place per profile; the same image gets different verdicts under different profiles |
| 2026-11-05 | Rule thresholds = empirical quantile of CLEAN training images; one operating threshold per method, chosen on val (macro-F1, false-reject ≤ 5%) | No hand-tuned numbers; one knob trades recall against seller friction (USP 4) |
| 2026-11-05 | Macro-AUC added next to the operating-point metrics | M2's scores are badly calibrated across defects, so its operating-point result alone would be unfair to it |
| 2026-11-05 | Deployment model = best val macro-F1 (M3 fusion; M1 statistically equal) | The rule was fixed before seeing test; it isn't changed afterwards |
| 2026-11-05 | Fix order: white balance BEFORE background whitening (brief had it after) | WB uses the background as its white reference; whitening first would erase the evidence of the cast |
| 2026-11-05 | Border fix = paint the detected band white (instead of crop + reframe) | Keeps the image size (cropping alone would push 1024 px below the 1000 px rule); reframing is applied anyway when framing is flagged |
| 2026-11-05 | Background whitening only if mask confidence ≥ 0.7 (chosen on val: ≥ 95% of accepted masks have IoU ≥ 0.9) | Cluttered backgrounds are rejected with a reason instead of being badly "fixed"; plain backgrounds are accepted |
| 2026-11-05 | Inspection segments inside a detected frame (border guard) | Phase 2 showed a coloured frame breaks the background-colour estimate |
| 2026-11-05 | PSNR capped at 60 dB | Exact restorations (e.g. border removal) give infinite PSNR, which breaks averages |
| 2026-11-05 | D11 JPEG first skipped (COULD item, deadline) | Superseded by the 2026-11-09 rows below |
| 2026-11-09 | D11 added as a calibrated rule outside the trained model; evaluated by re-encoding val/test images at eval time | Adding D11 to the synthetic generator would re-roll every variant and invalidate all earlier results; a separate, seeded protocol keeps them valid |
| 2026-11-09 | D11 detector = DCT-domain quality estimate (not the spatial blockiness ratio) | Chosen on val (higher F1); the blockiness ratio confuses smooth content with compression |
| 2026-11-09 | D11 never auto-fixed (all profiles `fix_max_sev: 0`) | Best deblocking filter gained about half a dB at q30 and nothing at q15/q5: the detail is gone, so reject and ask for the original |
| 2026-11-09 | HTTP API with FastAPI (`/health`, `/profiles`, `/inspect`) | COULD tier; reuses the CLI's code path and report card, so all reported results apply to it. Light dependency (uvicorn, starlette, python-multipart already came with Streamlit) |
| 2026-11-05 | Torch pinned in its own file, `requirements-torch-cpu.txt`, installed first | With one file and two indexes, `uv` took `tqdm` from the PyTorch index (wrong version) and a fresh install failed. Separate files keep each index for its own packages |

## 8. Current status & phase checklist
- [x] **Phase 0 — Setup:** scaffold, venv, pinned requirements, config loader, CLI, guide skeleton, tests, first commit
- [x] **Phase 1 — Data:** ABO download + curation, GT masks, clean references, synthetic generator (D01–D10), group split, finegrain holdout, dataset card, contact sheets, generator tests
- [x] **Phase 2 — Segmentation:** S1 classical, S2 GrabCut, S3 U²-Net (small + full), confidence score, val ablation (SE shape/size, threshold, reference, Canny), test evaluation on 4 sets, hybrid segmenter, figures
- [x] **Phase 3 — Measurements + evidence maps:** 10 checks (global + product-aware, 75 features), evidence maps, cached feature table for 2,503 images, measurement validation (C5 included), two measurement bugs found and fixed
- [x] **Phase 4 — Decision layer:** verdict policy per profile, B0/B1 rules, M1 GBM (+ global/aware ablation), M2 CNN embeddings, M3 fusion, val calibration, operating curves, C1 + C3 write-up. Real holdout: waiting for labels
- [x] **Phase 5 — Auto-fix + re-verify:** border, white balance (background vs gray-world), background whitening (confidence-gated), gamma/stretch/CLAHE, Gaussian/median/bilateral/NLM, unsharp masking, reframe, 4 interpolations; order experiment; end-to-end fix success rate
- [x] **Phase 6 — Report card + CLI + demo:** JSON + evidence + one-page panel; `python -m shelfready inspect … --fix`; Streamlit (stage tabs, profile comparison, batch, holdout labelling)
- [x] **Phase 7 — Evaluation & failure analysis:** severity curves, runtime/memory benchmark, 8 rule-selected failure cases with cause and remedy, synthetic-vs-real gap (segmentation; decisions waiting for labels)
- [x] **Phase 8 — Submission packaging:** README (problem, USPs, quick start, generated results, limitations, licences, disclaimer), block-diagram PNG, `run_all.py` (+ `--quick`), report + slides outlines, 34 viva questions. **Verified 2026-11-05: fresh clone → install → `pytest` (95 passed, 3 skipped: they need trained models) → `run_all.py --quick` finished every step in 8 min.**

- [x] **COULD — D11 JPEG artefacts:** two detectors (spatial blockiness vs DCT quality estimate), val calibration, real-image flag rates, 5 deblocking filters compared, inspector rule + evidence map, never auto-fixed (§4.16)
- [x] **COULD — HTTP API:** FastAPI `/health`, `/profiles`, `/inspect`; `python -m shelfready serve` (§4.17)
- [ ] **COULD — C7 EasyOCR text-detector comparison:** not started; it needs a heavy new dependency (EasyOCR + model download), so it waits for your go-ahead

**Definition of Done (PROJECT_BRIEF §14):** all items met except **"Real-world holdout evaluated"**. The 103 holdout photos and the labelling tools are ready, but the labels have to come from you.

**Waiting on you:**
1. Copy the two course PDFs into `docs/course/`.
2. Label the real holdout: run `python scripts/label_holdout.py` (about 103 images, roughly 30–45 min, resumable). This is needed before Phase 4 reports real-holdout results.
3. Look over `reports/figures/curation_*.png` and `gt_mask_spotcheck.png`, and tell me about any bad masks.

## 9. Viva prep
1. **Q: What problem does ShelfReady solve?** A: It automatically checks whether product photos follow marketplace image rules (white background, framing, sharpness, exposure, no text). It explains each failure with evidence, and fixes what can be fixed.
2. **Q: Why convert to Lab instead of measuring in RGB?** A: Lab separates lightness from colour, and Euclidean distance in Lab (ΔE) roughly matches perceived colour difference. "How far from white" is therefore meaningful, and the colour cast shows up directly as non-zero a*, b*.
3. **Q: Why work on a resized copy?** A: Measurements like sharpness depend on image size. A fixed working size makes images comparable and keeps runtime predictable. The original is still used for the resolution rule.
4. **Q: How do you make results reproducible?** A: One seed in the config seeds Python, NumPy and PyTorch. Library versions are pinned in `requirements.txt` and written into every results file. One script, `run_all.py`, regenerates everything.
5. **Q: Why are thresholds in YAML profiles and not in the code?** A: Different marketplaces, and different image slots, have different rules. With policy-as-config, one engine serves all of them, and the same image can get different verdicts under different profiles.
6. **Q: Why is text/watermark never auto-removed?** A: A watermark can mean the image was copied from someone else. Erasing it would hide a possible copyright problem, so the right action is to reject it with the text boxes as evidence.

7. **Q: Where does your data come from, and may you use it?** A: The clean product photos come from Amazon Berkeley Objects (CC BY 4.0, credited, changes listed in the dataset card). The real test photos come from finegrain-product-masks-lite (MIT licence). Defects, backgrounds and text are generated by my own code, so there's no extra licence.
8. **Q: Why synthetic defects instead of only real bad photos?** A: With synthetic defects I know the exact label and severity of every image, and I have the clean original. That lets me measure detection against severity and compute PSNR/SSIM after a fix. Real photos are still used as a separate holdout, to show how well this transfers.
9. **Q: How do you get ground-truth masks without labelling by hand?** A: On a pure-white background the product is simply "everything that is not white". I threshold the ΔE distance from white, then clean the mask with opening, closing, largest components and hole filling. Unreliable masks are dropped, and I spot-check a contact sheet.
10. **Q: Isn't it circular to test your classical segmenter on masks made by a classical method?** A: Yes, if done naively. That's why segmentation is evaluated on composites (the product pasted onto a new background, where the true mask is known exactly) and on finegrain's human-made masks of real photos.
11. **Q: What is data leakage, and how do you avoid it?** A: Leakage happens when information about test images gets into training. Here, variants of the same product in both train and test would let a model recognise the product instead of the defect. I split by source product, so all of a product's variants are in one split.
12. **Q: Why are some defect pairs never combined?** A: Because the correct label would be ambiguous. For example, a colour cast and a tinted background both make the background coloured, and blur and low resolution both remove detail.
13. **Q: Why opening before closing in the mask?** A: Opening first removes isolated noise specks. If closing came first, it could merge specks into the product. Closing then repairs small gaps in the product outline.

14. **Q: What do IoU and Dice measure?** A: Both measure the overlap between the predicted and the true mask. IoU = overlap ÷ union. Dice = 2·overlap ÷ (total size of both masks). 1 is perfect. Dice is always at least IoU, and it's more forgiving of small errors.
15. **Q: What is a structuring element and why does its size matter?** A: It's the small shape that erosion and dilation slide over the mask. Closing removes gaps narrower than the SE. Too small leaves gaps; too large merges the product with nearby clutter and rounds off thin parts. The ablation measured this on val.
16. **Q: Why did a fixed threshold beat Otsu?** A: Otsu picks the threshold that best splits the ΔE histogram into two groups. On a product with dark and light parts the biggest split is often *inside* the product, so the light parts get labelled background. A small fixed ΔE (just above "visibly different from the background") keeps them.
17. **Q: How does GrabCut work?** A: It learns two colour models (Gaussian mixtures), one for the inside of a rectangle and one for the outside. It then finds the cheapest cut through a graph of pixels, where cutting between similar neighbours is expensive. It repeats this a few times.
18. **Q: Why combine S1 and U²-Net instead of using only the neural network?** A: The classical method is more precise and faster on plain backgrounds, which is most marketplace images. The network is more robust on textured backgrounds. When two independent methods agree, the result is very likely right; when they disagree, we fall back to the robust one and know to be careful.
19. **Q: Isn't U²-Net a black box?** A: The network is, but its use isn't. Resizing, normalisation, thresholding and clean-up are our own visible code, and it's compared fairly against the classical methods on the same images and metrics.

20. **Q: Why the variance of the Laplacian as a sharpness measure?** A: The Laplacian is a second-derivative filter, so it responds strongly at edges and fine texture. Blur removes exactly those, so the spread (variance) of the Laplacian response drops. On our data it separated blurred from sharp images better than Tenengrad or the FFT ratio.
21. **Q: How do you estimate noise without a clean reference?** A: Immerkær's method uses a 3×3 kernel built from two Laplacians that cancels any locally smooth (planar) image structure, so what's left is mostly noise. I measure it on the background, which should be perfectly flat.
22. **Q: Why measure the colour cast on the background and not on the whole image?** A: The whole-image average (gray-world) assumes the scene averages to grey, so a red product reads as a "red cast". The background of a product photo should be exactly white (a\* = b\* = 0), so any tint there *is* the cast.
23. **Q: Which check is weakest, and why?** A: Text. Products carry legitimate printed text, products fill most of the frame so overlays land on them, and the segmenter sometimes treats a bold overlay as part of the product. I show this as a failure case rather than hide it.

24. **Q: What is the difference between B0 and B1?** A: Only the region each measure is computed on: whole image (B0) vs product, background or edge band (B1). Everything else is identical, including how thresholds are learned, so any difference in results comes from product-aware measurement. B1 wins.
25. **Q: Why gradient boosting and not a deep network on the pixels?** A: The DIP features already capture what the rules are about (exact white, fill ratio, noise level). A small boosted-tree model on 75 interpretable numbers trains in seconds on a CPU, shows which measurements it uses, and beat the CNN-embedding model here.
26. **Q: How do you pick the operating threshold, and why not on test?** A: On validation I choose the threshold with the best macro-F1 while at most 5% of clean images are flagged. Choosing on test would make the test result optimistic, because test would no longer be unseen.
27. **Q: What is the false-reject rate and why does a marketplace care?** A: It's the share of perfectly good images that the system flags. Every false reject costs a seller time and trust. A marketplace can move along the curve: catch more defects, at the price of annoying more sellers.
28. **Q: Why does the CNN-embedding model do badly?** A: ImageNet features describe *what* is in the picture, not whether the background is exactly white, how many pixels there are, or how much of the frame the product fills. At 224 px, low resolution can't even be seen. Its probabilities also aren't calibrated across 10 separate classifiers.

29. **Q: Why white-balance using the background and not gray-world?** A: Gray-world assumes the whole picture averages to grey, but a product photo is mostly one product colour, so it invents a cast. The background is supposed to be pure white, so it's a known reference: one gain per channel maps it back to (255, 255, 255). On our test images this was far closer to the original than gray-world.
30. **Q: Why denoise before sharpening?** A: Sharpening adds back high-frequency detail, and noise *is* high-frequency, so it would be amplified and then harder to remove. Our order experiment showed denoise → sharpen beats sharpen → denoise, and sharpening alone makes a noisy image worse.
31. **Q: Median filter or non-local means?** A: It depends on the noise. Salt-and-pepper noise is isolated extreme pixels, and the median of a neighbourhood ignores them. Gaussian noise affects every pixel a little; non-local means averages pixels whose surrounding patches look alike, so it removes noise while keeping edges. The pipeline picks automatically from the measured impulse share.
32. **Q: What does "re-verify" add?** A: Every fixed image is inspected again with the same rules. A fix can create a new problem: reframing a tiny product enlarges it 3×, which makes it blurred. Instead of shipping that, the system rejects it with the remaining reason. Only images that pass after fixing are reported as AUTO_FIXED.
33. **Q: What are PSNR and SSIM?** A: Both compare the fixed image with the known clean original. PSNR (dB) is based on the average squared pixel error; higher means closer. SSIM (0–1) compares local brightness, contrast and structure, closer to how people judge similarity.
34. **Q: Why are watermarks never removed automatically?** A: A watermark often means the photo belongs to someone else. Erasing it would hide a possible copyright problem, so the right action for a marketplace is to reject it and show the seller where the text is.

35. **Q: How can you tell a JPEG's quality from the decoded pixels alone?** A: JPEG divides each 8×8 block's DCT coefficients by a step and rounds them. If I take the DCT of the decoded image on the same grid, the coefficients are still almost exact multiples of that step. I find the largest step that fits, divide by the standard quantisation table, and invert libjpeg's quality formula. On our test images this recovers the encoder's quality almost exactly.
36. **Q: How do you find the 8×8 grid if the image was cropped?** A: I try all 64 offsets and pick the one where the most AC coefficients are exactly zero. Quantisation zeroes many of them, but only on the true grid.
37. **Q: Why not just measure the block edges?** A: I did, as the baseline. Edge strength depends on content: a smooth gradient shows faint blocks even at good quality, while texture hides them at bad quality. On real catalogue images it flagged a noticeable share of acceptable photos; the DCT estimate flagged almost none.
38. **Q: Why don't you deblock and pass the image?** A: I measured five deblocking filters against the image before compression. The best gained about half a dB at quality 30 and nothing at lower qualities. Quantisation removed the detail, and smoothing can't bring it back, so the honest answer is "upload the original".

## 10. Change log
### 2026-11-12 — Demo script as a PDF
- **What:** a detailed presenter PDF, `docs/DEMO_SCRIPT.pdf` (19 pages), built from `submission/src/demo_script.html` by `submission/tools/build_demo_script.py`. It has a roadmap with timings, the setup procedure, and SAY/DO/DIP/IF-ASKED blocks for each stage, including the operator formulas (ΔE, morphology, Canny, Immerkær, von Kries, unsharp mask, PSNR). It ends with a Q&A doubt clinic, failure recovery and a one-page cheat sheet.
- **Why:** the user asked for a printable step-by-step script focused on DIP.
- **Verify:** `python submission/tools/build_demo_script.py` rebuilds the PDF. No code or results changed.
### 2026-11-12 — Presenter demo script
- **What changed:** added `docs/DEMO_SCRIPT.md`: talk track, a tab-by-tab walkthrough of the DIP pipeline with likely questions, and backup plans.
- **Why:** a final presentation with live questions.
- **How to verify:** follow §0 of the script and open each app page.

### 2026-11-12 — Demo rebuilt around the real-world use case and a visible pipeline
- **What changed:**
  - `app/streamlit_app.py` was rebuilt. There is a new **Seller upload** page: batch check, plain-language results, and a download of listing-ready images plus a summary.
  - A new **Pipeline walkthrough** page shows every intermediate image of all 8 stages, including each fix step.
  - The **Compare profiles** page now works with the demo photos as well as uploads.
  - A new in-app **Results dashboard** page.
  - `fix/pipeline.py`: `apply_fixes(..., trace=)` and `inspect_fix_verify(..., trace=True)` return the image after every fix step. Default behaviour is unchanged.
  - `cli.py`: ASCII arrow in the summary line, which crashed on cp1252 consoles when output was redirected.
  - New test `test_fix_trace_records_every_step_for_the_demo`.
- **Why:** the demo has to show each DIP stage and a real use case that solves the problem statement (PROJECT_BRIEF §10, Streamlit demo).
- **How to verify:** `pytest -q` (117 pass); `streamlit run app/streamlit_app.py`, then open each page.

### 2026-11-09 — COULD tier: D11 JPEG artefacts + HTTP API
- **What changed:**
  - `src/shelfready/measure/jpeg.py`: a blockiness ratio plus a DCT-domain JPEG quality estimate, with an evidence map.
  - `src/shelfready/fix/deblock.py`: five deblocking filters.
  - `scripts/eval_jpeg.py`: detector comparison, val calibration, real-image flag rates, deblocking comparison and an inspector loop (`--figures-only` redraws the figures).
  - The inspector applies a D11 rule (`QLT-JPEG`, read from `results/jpeg_check.json`). Profiles gained `D11` (never auto-fixed). There is an evidence map `jpeg`, and the Streamlit score chart shows D11 separately.
  - `src/shelfready/api.py` (FastAPI) and `python -m shelfready serve`. `report_card.build_card()` was extracted so the CLI and the API share it.
  - `requirements.txt` pins fastapi, uvicorn, python-multipart and httpx.
  - `run_all.py` runs `eval_jpeg.py`. The snapshot renders `jpeg_check.json`.
  - Tests: `tests/test_jpeg.py` (13) and `tests/test_api.py` (5).
- **Bugs found while building the D11 measure, fixed before any reported number:**
  - Blocks with a clipped colour channel broke the quantisation evidence.
  - Heavy JPEG flattens blocks to DC only, so DC is needed and a texture filter dropped exactly the worst images.
  - A high-frequency-energy grid search picked the wrong offset on smooth images, so it now uses the share of near-zero AC coefficients.
  - The example figure swapped two panels.
- **Re-runs so every result reflects the current inspector:**
  - `eval_restoration.py`: the verdicts, fix success rate and PSNR/SSIM are **identical** (no D11 flags on non-JPEG images); only timings changed.
  - `benchmark_runtime.py`: the measure stage now includes the D11 estimate on the original image, and throughput dropped (see the snapshot). The segment stage was also slower with no code change, so part of the drop is run-to-run machine load.
- **Why:** COULD items of PROJECT_BRIEF §8.2 (D11), §8.3 (JPEG blockiness) and §10 (FastAPI). C7 EasyOCR is not done: it is a heavy dependency and needs your go-ahead.
- **How to verify:**
  - `pytest -q` (116 pass with trained models present).
  - `python scripts/eval_jpeg.py --workers 6` (about 10 min).
  - `python -m shelfready serve`, then open http://127.0.0.1:8000/docs.

### 2026-11-05 — Phases 7 and 8: evaluation, failure analysis, submission packaging
- **What changed:**
  - Added `scripts/make_figures.py` (severity curves, the rule-selected failure gallery, the synthetic-vs-real gap), `scripts/benchmark_runtime.py` (stage times, images/minute, peak memory) and `scripts/draw_pipeline.py` (the block-diagram PNG).
  - `run_all.py` now runs every phase. `--quick` uses `*_quick` manifests and `results/quick/`, so a fresh clone works without the full data.
  - Added `config.manifest()`.
  - Rewrote the README (its results are generated by the snapshot script) and added `docs/REPORT_OUTLINE.md` and `docs/SLIDES_OUTLINE.md`.
- **Why:** Phases 7 and 8 of PROJECT_BRIEF.md.
- **How to verify:** `python scripts/make_figures.py`; `python scripts/benchmark_runtime.py`; fresh clone → install → `python scripts/run_all.py --quick`.

### 2026-11-05 — Phases 5 and 6: auto-fix + re-verify, report card, CLI, demo
- **What changed:**
  - Added `src/shelfready/fix/` (`white_balance`, `background`, `tone`, `denoise`, `sharpen`, `geometry`, `pipeline`) and `src/shelfready/inspect.py`.
  - Added `src/shelfready/report/report_card.py`, the CLI `inspect` command and `app/streamlit_app.py`.
  - Added the scripts `eval_restoration.py`, `calibrate_mask_confidence.py`, `make_samples.py` and `benchmark_runtime.py`.
  - Added `data/samples/` (10 demo images) and the tests `test_fix.py` and `test_end_to_end.py`.
- **Why:** Phases 5 and 6 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q`. `python scripts/eval_restoration.py --workers 6` (about 10 min). `python -m shelfready inspect data/samples --fix --out out/demo`. `streamlit run app/streamlit_app.py`.

### 2026-11-05 — Phase 4: decision layer (C1, C3)
- **What changed:**
  - Added `src/shelfready/decide/` (`verdict`, `rules`, `calibrate`, `models`, `embeddings`) and `scripts/eval_decision.py`.
  - Added the `checks` block to the three profiles, plus `tests/test_decide.py`.
  - The deployment model bundle is saved to `data/models/inspector.joblib`.
- **Why:** Phase 4 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q`; `python scripts/eval_decision.py` (about 3 min after the first embedding run) reproduces `results/decision.json` and `reports/figures/decision_*.png`.

### 2026-11-05 — Phase 3: measurements + evidence maps
- **What changed:**
  - Added `src/shelfready/measure/`: `regions`, `sharpness`, `noise`, `exposure`, `color`, `background`, `framing`, `resolution`, `text`, `border`, `pipeline`.
  - Added `src/shelfready/evidence/maps.py` and `src/shelfready/segment/select.py` (the hybrid segmenter used by inspection).
  - Added `scripts/extract_features.py` and the tests `tests/test_measure.py` and `tests/test_fix.py`.
  - Border and text measurement bugs were found by the validation and fixed.
- **Why:** Phase 3 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q`. `python scripts/extract_features.py --workers 6` (about 11 min) reproduces `data/features/features.parquet`, `results/measure_validation.json` and `reports/figures/{measure_validation,evidence_grid}.png`.

### 2026-11-05 — Phase 2: segmentation (C2)
- **What changed:**
  - Added `src/shelfready/segment/` (`classical`, `grabcut`, `learned`, `postprocess`, `confidence`) and `src/shelfready/report/` (`style`, `figures`).
  - Added the scripts `eval_segmentation.py` and `select_segmenter.py`, plus `tests/test_segmentation.py`.
  - Added the `segmentation` block to `configs/default.yaml` and pinned `onnxruntime` in `requirements.txt`.
  - The snapshot script now renders readable tables.
- **Why:** Phase 2 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q`. Then `python scripts/eval_segmentation.py --workers 6` (about 15 min) followed by `PYTHONPATH=scripts python scripts/select_segmenter.py`. That reproduces `results/segmentation.json` and `reports/figures/seg_*.png`.

### 2026-11-05 — Phase 1: dataset
- **What changed:**
  - Added `src/shelfready/data/` (`fetch_abo`, `fetch_finegrain`, `curate`, `gt_masks`, `synth_defects`, `split`, `stats`) and `src/shelfready/colorspace.py`.
  - Added the scripts `build_dataset.py`, `update_dataset_card.py` and `label_holdout.py`.
  - Extended `configs/default.yaml` (sources, curation, gt_mask, clean_reference) and `configs/defects.yaml` (active list, excluded pairs, apply order, D06 styles).
  - Wrote out `docs/DATASET.md` in full and added `tests/test_data_pipeline.py` (26 tests).
  - `run_all.py` now builds the data.
- **Why:** Phase 1 of PROJECT_BRIEF.md.
- **Files touched:** the files above, plus `.gitignore` (quick outputs), `docs/GUIDE.md`, and the manifests in `data/manifests/`.
- **How to verify:** `pytest -q` passes. `python scripts/build_dataset.py` reproduces `results/dataset_stats.json` and the figures in `reports/figures/`.

### 2026-11-05 — Fix: fresh install failed with uv
- **What changed:** moved torch/torchvision out of `requirements.txt` into the new `requirements-torch-cpu.txt`. The install is now two commands (see How to run).
- **Why:** `.venv` had been emptied, and rebuilding it from scratch exposed the problem. `uv` only looks for a package on the first index that has it, and the PyTorch index carries an old `tqdm`.
- **Files touched:** `requirements.txt`, `requirements-torch-cpu.txt`, `README.md`, `docs/GUIDE.md`.
- **How to verify:** delete `.venv`, run the two install commands, then `pytest -q` → 17 passed.

### 2026-11-04 — Phase 0: project scaffold
- **What changed:** created the repo layout, `.venv` (Python 3.12), pinned `requirements.txt` + `pyproject.toml`, config files (`default.yaml`, `defects.yaml`, 3 illustrative profiles), `config.py`, `io.py`, `versions.py`, `cli.py`, `scripts/update_results_snapshot.py`, `scripts/run_all.py` (stub), tests, `CLAUDE.md`, this guide, `README.md`, `docs/DATASET.md`, and `docs/figures/pipeline.mmd`.
- **Why:** Phase 0 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q` passes; `python -m shelfready --help` prints the commands.
