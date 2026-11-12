# ShelfReady — presentation and live-demo script

**Presenter:** Shivam Shaurya (23CS2039) · **Length:** about 12 minutes plus questions.

**How to read this script:**
- **SAY** is what you speak.
- **SHOW** is what you click.
- **IF ASKED** blocks are likely questions at that point, with short answers.

Numbers come from `results/*.json`; they are the same as in the README and the paper.

---

## 0. Ten minutes before you start

1. Open PowerShell in the project folder and start the app:
   ```powershell
   .venv\Scripts\Activate.ps1
   streamlit run app/streamlit_app.py
   ```
2. **Warm it up.** Open every sidebar page once:
   - **Seller upload** with the demo photos;
   - **Pipeline walkthrough** with `offwhite_bg.jpg`;
   - **Compare profiles**.

   The first run loads the models (about 5 s). After that every page is cached and instant.
3. **Backup if the app fails.** The ready-made report cards in `out/demo/<image>/panel.png`. To recreate them: `python -m shelfready inspect data/samples --fix --out out/demo`.
4. **Keep open:** the slides (`submission/build/slides.pptx`) and the paper PDF.

**Know your demo photos.** These are their real verdicts under the strict profile:

| Photo | Verdict | Why it's useful |
|---|---|---|
| `offwhite_bg.jpg` | AUTO_FIXED (BG-01, background whitened) | Main walkthrough image |
| `colour_cast.jpg` | AUTO_FIXED (CLR-CAST, white balance) | Shows white balance |
| `noise.jpg` | AUTO_FIXED (QLT-NOISE, denoise) | Shows denoising |
| `small_product.jpg` | AUTO_FIXED (FRM-01, reframe) | Shows geometry |
| `border.jpg` | AUTO_FIXED (CNT-BORDER, border painted white) | Shows border detection |
| `coloured_bg.jpg` | REJECT (BG-01, mask not confident enough to whiten) | Safety: rejects instead of a bad fix |
| `real_photo_finegrain_MIT.jpg` | REJECT | Real cluttered photo |
| `clean.jpg` | PASS | |
| `text.jpg`, `low_contrast.jpg` | PASS (**these are misses**) | Do not use them as success examples. If someone picks them, see §9 |

---

## 1. Opening (30 s)

**SAY:** "My project is ShelfReady, an automated quality and compliance inspector for e-commerce product photos. It is built on classical digital image processing. It finds the product in the photo, measures quality on the right part of the image, decides pass, auto-fix or reject for a marketplace's rules, shows pixel-level evidence for every decision, repairs what it safely can, and then inspects the repaired image again to prove the repair worked."

---

## 2. Problem statement (1 min)

**SHOW:** the slide with the three sample photos (`coloured_bg`, `small_product`, `text`).

**SAY:**
- "Marketplaces have strict rules for the main product photo: a pure white background, the product filling most of the frame, sharp focus, correct exposure and colour, enough resolution, and no text, watermark or border."
- "Small sellers shoot on phones and break these rules all the time. Here: a coloured background, a product that is far too small, and a promotional text overlay."
- "Manual review is slow and inconsistent, and a seller who is rejected usually isn't told what exactly is wrong."
- "So the problem is: **automatically check a product photo against a marketplace's image rules, say which rule is broken and where, and fix it when that's safe.**"

---

## 3. Initial approach, and why it changed (1.5 min)

Tell this as a short story. Examiners like seeing that the design came from evidence.

**SAY:**
1. **"My first idea was whole-image quality measures.** These are the classic no-reference measures: variance of the Laplacian for blur, mean brightness for exposure, average colour for colour cast."
2. **"That fails on product photos for a simple reason: most of the image is the white canvas.**
   - The canvas dominates every whole-image statistic.
   - A red product looks like a red colour cast.
   - A whole-image score can't say *which* rule is broken or *where*.
3. **"So the key idea became: segment first, then measure.** Find the product, split the image into product, background and a thin edge band, and measure each property on the region where it makes sense:
   - sharpness on the product's edges;
   - noise and colour cast on the background, which should be flat, pure white;
   - framing from the product's bounding box."
4. **"I tested this directly; it's comparison C1 in my report.** The same rules, changing only the region they are measured on, improved macro-F1 from 0.502 to 0.579. The same machine-learning model improved from 0.709 to 0.770."

**Other evidence-driven changes you can mention:**
- **Background reference:** segmentation first measured colour distance from *pure white*. Measuring it from the colour estimated *at the image border* works on coloured backgrounds too, and won clearly on validation and test.
- **Threshold:** Otsu's automatic threshold was replaced by a small fixed ΔE threshold. Otsu often split *inside* the product.
- **Fix order:** white balance was moved *before* background whitening. Whitening destroys the white reference that white balance needs.

---

## 4. Architecture (2 min)

**SHOW:** the flowchart slide (`submission/build/fig_flowchart.png`).

**SAY:** "The pipeline has six stages, and every stage is classical DIP that you can see."

| # | Stage | What happens | Code |
|---|---|---|---|
| 1 | Preprocess | Working copy at most 1024 px; Lab, HSV and grayscale versions | `io.py`, `colorspace.py` |
| 2 | Segment | Classical S1 + U²-Net S3 → hybrid mask + confidence | `segment/` |
| 3 | Measure | Product / edge band / background regions; 11 checks, 75 numbers | `measure/` |
| 4 | Decide | Model scores + the marketplace's YAML profile → PASS / AUTO-FIX / REJECT | `decide/`, `configs/profiles/` |
| 5 | Fix + re-verify | Ordered classical fixes, then the **whole inspection again** | `fix/` |
| 6 | Report | JSON report card + evidence images; CLI, web demo, HTTP API | `report/`, `app/`, `api.py` |

**SAY:** "Three design rules hold everywhere.
- First, every threshold is chosen on validation data and every result is reported on a separate test set.
- Second, the marketplace's rules live in YAML files, not in code.
- Third, nothing is called fixed until it passes a second inspection."

**The data, in one breath:**
- "Clean product photos from the Amazon Berkeley Objects dataset: 900 downloaded, 400 kept after curation."
- "Ten defect types at three severities were added synthetically, so every label and the clean original are known exactly. That gives 2,400 images, split by product so no product appears in both training and test."
- "And 103 real photos with human-drawn masks to test on real data."

---

## 5. Live demo, part A: the DIP pipeline, stage by stage (5 min, the core)

**SHOW:** sidebar → **Pipeline walkthrough** → demo photo `offwhite_bg.jpg`, profile `strict_white_bg`.

**SAY:** "This page takes one photo through every stage and shows every intermediate image."

Point at the stage-time line at the top: "Segmentation, measurement and decision take about a second on a laptop CPU."

### Tab 1 · Preprocess

**SHOW:** the working copy, then L\*, a\*, b\*, HSV saturation, grayscale, and the L\* histogram.

**SAY:**
- **Working copy:** "First, a working copy whose longest side is at most 1024 pixels. I shrink with *area interpolation*, which averages the source pixels, so there is no aliasing. I never enlarge. A fixed size makes measurements like sharpness comparable between photos and keeps the runtime predictable."
- **Original kept:** "The original stays untouched. The resolution check and the JPEG check need the original pixels."
- **Lab:** "Then colour-space conversion. **Lab** separates lightness, L\*, from colour, a\* and b\*. The distance between two colours in Lab, called ΔE, roughly matches how different they look to a person. So 'how far is this pixel from white' becomes a meaningful number."
- **HSV and grayscale:** "HSV gives saturation. Grayscale is used for sharpness, noise and text."
- **Histogram:** "This histogram shows the problem from my first approach. The tall bar on the right is the white canvas. Whole-image statistics are dominated by it."

**IF ASKED:**
- **Why not RGB?** "In RGB, brightness and colour are mixed in all three channels, and Euclidean distance doesn't match perceived difference. In Lab, a colour cast shows directly as non-zero a\* or b\*."
- **Why area interpolation?** "It averages every source pixel that falls into a destination pixel, which is a built-in low-pass filter. Nearest-neighbour or bilinear can alias fine patterns when shrinking."
- **Isn't resizing losing information?** "Yes, which is why resolution and JPEG are measured on the original. Every other check only needs 1024 px."
- **Do you do noise removal or histogram equalisation as preprocessing?** "Not before measuring. That would destroy exactly what I'm trying to measure: noise, contrast, exposure. Filtering happens only in the *fix* stage, and only when a defect was found."

### Tab 2 · Segment

**SHOW:** the top row (classical S1, five images), then the bottom row (U²-Net and the final mask).

**SAY, top row, left to right:**
1. **ΔE map.** "I estimate the background colour as the median Lab colour of a thin strip along the image border. Then I compute every pixel's ΔE from it."
2. **Threshold.** "Pixels clearly different from the background, ΔE above 5, become product."
3. **Morphology.** "*Opening* removes isolated specks; *closing* fills small gaps in the outline. I also add *Canny edges*, because a white product on a white background has almost no colour difference, but it does have an edge."
4. **Connected components.** "Keep the large connected components and drop small debris."
5. **Hole filling.** "Fill the holes, for example a product's own white label."

**SAY, bottom row:**
- "The second method is a small pretrained salient-object network, U²-Net, run with my own resizing, normalisation, thresholding and clean-up."
- **Hybrid rule:** "If the classical mask and the network mask agree, with overlap above 0.7, I use the classical mask, because it is sharper on plain backgrounds. If they disagree, I use the network, which copes with textured backgrounds."
- **Confidence:** "The agreement also becomes a **confidence score**. Background whitening is only allowed when confidence is at least 0.7. Otherwise the photo is rejected instead of being badly fixed."

**IF ASKED:**
- **Why opening before closing?** "Opening first removes specks. If closing came first, it could merge specks into the product."
- **What is a structuring element?** "The small shape that erosion and dilation slide over the mask; I use an 11-pixel ellipse for closing. Larger closes bigger gaps but rounds off thin parts. I chose the size on validation data."
- **Why not only the neural network?** "On plain backgrounds, which most marketplace photos have, the classical method is more precise: IoU 0.98 on solid colours. The network is more robust on texture. Two independent methods that agree are very likely right."
- **Why a fixed threshold and not Otsu?** "Otsu splits the ΔE histogram into the two most separated groups. With a dark-and-light product, the biggest split is often *inside* the product."
- **GrabCut?** "I implemented and compared it. It was good but about ten times slower, so the hybrid uses the classical method and U²-Net."
- **How good is segmentation?** "Mean IoU about 0.91 on synthetic composites. On real cluttered photos it drops to about 0.58, which is my biggest synthetic-to-real gap."

### Tab 3 · Regions

**SHOW:** the coloured overlay (blue = product, orange = edge band, green = background) and the table of which check uses which region.

**SAY:**
- "This is my first USP, product-aware measurement. *Erosion* shrinks the mask to get the product interior, and *dilation* grows it to get a safe background. The ring between them is the **edge band**."
- "Each check runs where it makes sense:
  - sharpness on the edge band, because focus is judged at edges;
  - noise and colour cast on the background, which should be flat white;
  - exposure and contrast on the product;
  - framing from the mask's bounding box."

### Tab 4 · Measure

**SHOW:** the table (product-aware value, whole-image value, clean-catalogue range), then the four operator images, then the evidence maps.

**SAY, operator images:**
- **Laplacian:** "The second derivative. It is bright at sharp edges and fine texture. Blur removes exactly that, so the *variance* of the Laplacian drops."
- **FFT:** "The log-magnitude spectrum. Energy away from the centre is fine detail."
- **Immerkær:** "A 3×3 kernel built from two Laplacians that cancels smooth image structure. What remains is mostly noise, so I can estimate the noise level without a clean reference."
- **ΔE from pure white:** "Used for background whiteness and framing."

**SAY, evidence maps:** "This is my second USP, evidence for every flag. Each check produces an image a person can verify: a sharpness heatmap, the non-white background overlay, clipped pixels, the bounding box with fill percentage, text boxes and the border band."

**IF ASKED:**
- **Which checks are strongest and weakest?** "Strongest: background whiteness, noise, colour cast, framing, resolution and border, all near-perfect separation. Weakest: text, because products carry their own printed text, and exposure, because a dark product and an underexposed photo look the same without a reference."
- **What is the clean-catalogue range?** "The 1st–99th percentile of that measure over clean training images. It gives every number context."
- **The JPEG check?** "JPEG rounds each 8×8 block's DCT coefficients to multiples of a quantisation step. On the right grid, the decoded image's coefficients still sit on those multiples. I estimate the step and convert it back to a JPEG quality number. It is measured on the original, because resizing destroys the 8×8 grid."

### Tab 5 · Decide

**SHOW:** the score table with bars and the profile columns, then the verdict and the violation table.

**SAY:**
- "A gradient-boosted tree model, LightGBM, turns the 75 measurements into one score per defect. A defect is flagged above a threshold chosen on validation data: best F1 while at most 5% of clean images are flagged."
- "Then the **marketplace profile**, a YAML file, decides which defects count, from which severity, and which may be auto-fixed. This is the fourth USP, policy as config."
- "Each violation has a rule ID, the measured value with its unit, the clean range, the score against the threshold, and a message for the seller."

**IF ASKED:**
- **Why not a deep network on the pixels?** "I compared one: ImageNet ResNet-18 features. Those features describe *what* is in the photo, not whether the background is exactly white or how much of the frame the product fills. The small tree model on interpretable DIP measurements was clearly better, macro-F1 0.796. It also trains in seconds on a CPU and shows which measurements it uses."
- **Why is the fusion model deployed?** "My rule, fixed before I looked at the test set, was 'deploy the best validation score'. Fusion won on validation; on test it is practically tied with the plain model. I didn't change the rule afterwards."

### Tab 6 · Fix

**SHOW:** the image after each fix step, in order.

**SAY:** "The fixes are classical DIP, and the order matters:
1. Paint a detected border white.
2. **White balance** using the background as the white reference.
3. **Background whitening:** erode the mask, feather it with a Gaussian, composite onto pure white.
4. **Gamma** for exposure, **contrast stretch** for flat images.
5. **Denoise**: median filter for salt-and-pepper noise, non-local means for grain.
6. **Unsharp mask**, for mild blur only.
7. **Reframe** to 90% fill, centred.
8. **Lanczos upscaling.**"

**SAY, why that order:** "White balance must come before whitening, because whitening erases the reference it needs. Denoising must come before sharpening. Sharpening boosts high frequencies, and noise is high-frequency."

**IF ASKED:**
- **Proof that the order matters?** "Measured on blur-plus-noise images: denoise then sharpen gives 32.2 dB PSNR; sharpen then denoise gives 29.9 dB."
- **Why background white balance instead of gray-world?** "Gray-world assumes the whole picture averages to grey. A product photo is mostly one product colour, so it invents a cast. On my test images, background white balance reached 34.7 dB against 25.5 dB for gray-world."
- **Why are text and watermarks never removed?** "A watermark often means the photo belongs to someone else. Erasing it would hide a possible copyright problem, so the system rejects and shows where the text is."
- **Why is JPEG damage never fixed?** "I measured five deblocking filters. The best gained only about half a dB. Detail removed by quantisation can't be restored, so the seller is asked for the original."

### Tab 7 · Re-verify

**SHOW:** before and after, then the table of measured values before and after.

**SAY:** "This is the third USP. The fixed image goes through the *entire* inspection again. It counts as AUTO_FIXED only if it now passes; otherwise it's REJECT with the remaining reason. Across 360 test images, 83% of the attempted fixes passed re-inspection, and average PSNR against the clean original rose from 24.3 to 35.5 dB."

**IF ASKED: an example where re-verification caught a problem?** "Reframing a tiny product enlarges it about three times, which can make it blurred. Re-inspection catches that and rejects it instead of shipping it."

### Tab 8 · Report card

**SAY:** "Everything ends in one JSON report card. The command-line tool and the HTTP API produce exactly the same card."

---

## 6. Live demo, part B: the real-world use case (1.5 min)

**SHOW:** sidebar → **Seller upload** → keep "Use the 10 demo photos" switched on.

**SAY:**
- "This is how it solves the problem statement for a seller. Before listing, the seller drops in all their product photos."
- **Point at the counters:** "Ten photos: three ready to list as they are, five fixed automatically, two need a new photo."
- **Scroll the list:** "Rejections first, each with the evidence and a plain instruction, for example 're-shoot on plain white'. For fixed photos, before and after."
- **Point at the downloads:** "One click gives the seller only the listing-ready images, originals that passed plus the fixed copies, and a CSV summary. A catalogue team would use the same thing through the command line or the HTTP API."

**IF ASKED: why was `coloured_bg.jpg` rejected and not fixed?** "The mask confidence was below the threshold. Whitening with an uncertain mask would cut into the product, so the safe decision is to reject with a reason."

---

## 7. Live demo, part C: policy as config (45 s)

**SHOW:** sidebar → **Compare profiles** → `offwhite_bg.jpg`, then `coloured_bg.jpg`.

**SAY:** "The same photo under three illustrative marketplace profiles:
- the off-white background is **fixed** under the strict main-image profile but **passes** the fashion and lifestyle profiles, which allow a light studio background;
- the coloured background is **rejected** for main images but **passes** as a secondary lifestyle image.

Changing policy means editing a YAML file, not code."

---

## 8. Results (1 min)

**SHOW:** sidebar → **Results dashboard**, or the dashboard slide.

**SAY:**
- "On the held-out test set, the model on DIP measurements reaches **macro-F1 0.796**. It catches **87.5%** of defects while flagging only **2.9%** of clean images."
- "Product-aware measurement beats whole-image measurement: 0.502 to 0.579 for rules, 0.709 to 0.770 for the model."
- "Segmentation: hybrid IoU 0.91 on synthetic composites."
- "Fixes: 83% pass re-inspection; PSNR from 24.3 to 35.5 dB."
- "It runs at about **35 images a minute on one laptop CPU core**, with no GPU."

---

## 9. Limitations and future work (45 s)

**SAY:**
- **Text** detection is the weakest check: products carry real packaging text. `text.jpg` in my demo set is a known miss. Next step: compare with a learned text detector.
- **Exposure** can't be judged reliably from one photo without a reference.
- **Real cluttered photos** are hard to segment: IoU 0.91 synthetic against 0.58 real.
- **The real-photo decision test is pending**, because the 103 real photos still need hand labels. The labelling tool is built into the app.
- **The marketplace profiles are illustrative**, modelled on public seller guidelines, not official rules.

---

## 10. Closing (15 s)

**SAY:** "To summarise: ShelfReady segments first and then measures, so every decision is product-aware and comes with pixel-level evidence. It repairs photos with classical DIP and only calls a photo fixed after a second inspection. The whole pipeline reproduces with one command, `python scripts/run_all.py`. Thank you. I'm happy to take questions."

---

## 11. Extra questions (any time)

- **What is IoU, and what is Dice?** "Overlap between predicted and true masks. IoU is intersection over union; Dice is 2 × intersection over the sum of both sizes. 1 is perfect."
- **What is PSNR? What is SSIM?**
  - "PSNR is based on mean squared pixel error, in dB; higher means closer to the original."
  - "SSIM compares local brightness, contrast and structure, from 0 to 1. It is closer to how people judge similarity."
- **What is macro-F1?** "F1 is the harmonic mean of precision and recall. Macro means averaged over the ten defect types equally, so rare defects count as much as common ones."
- **Why synthetic defects?** "They give an exact label, the severity, and the clean original, which is needed to measure detection by severity and to compute PSNR after a fix. Real photos are kept as a separate test."
- **What is data leakage, and how did you avoid it?** "If variants of the same product were in both training and test, a model could recognise the product instead of the defect. I split by product."
- **Is it reproducible?** "One seed in the config, pinned library versions in every results file, and one script that regenerates everything. There are 117 automated tests."
- **What did you build yourself, and what is pretrained?**
  - "All the DIP is my own code: segmentation steps, measurements, evidence maps, fixes, evaluation."
  - "Pretrained: U²-Net for one of the segmenters and ResNet-18 for one compared model."
  - "I used an AI coding assistant for pair programming, as stated in the README. Every result comes from the repository's scripts."
- **How would a company deploy it?** "As the HTTP API, `python -m shelfready serve`: upload a photo, get the report card. Runs on CPU."

## 12. If something goes wrong during the demo

- **App is slow or frozen:** wait. The first image of a new photo takes a few seconds. Otherwise switch to the slides.
- **App crashes:** open `out/demo/offwhite_bg/panel.png` and `out/demo/summary.csv`, and narrate from them.
- **Someone picks `text.jpg` or `low_contrast.jpg`:** say: "This one is a known miss. Text is my weakest check, and this contrast reduction is mild enough to stay under the threshold, which is set so that no more than 5% of good photos are wrongly rejected. That trade-off is shown in the operating curve on the dashboard."
