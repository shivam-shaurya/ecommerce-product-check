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
Everyday commands:
| Command | What you should see | Time |
|---|---|---|
| `pytest -q` | all tests pass | a few seconds |
| `python -m shelfready --help` | the list of commands | instant |
| `python -m shelfready profiles` | the three profile names | instant |
| `python scripts/run_all.py --quick` | each pipeline step; later phases are "skip" until implemented | instant (Phase 0) |
| `streamlit run app/streamlit_app.py` | the demo app | not built yet (Phase 6) |

## 3. Pipeline at a glance
Diagram source: `docs/figures/pipeline.mmd` (exported to PNG in Phase 8).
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

_Modules added in later phases: segment (2), measure + evidence (3), decide (4), fix (5), report + app (6)._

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

| key | value |
|---|---|
| curation.candidates_checked | 900 |
| curation.kept | 400 |
| curation.outcome_counts.kept | 400 |
| curation.outcome_counts.border_not_white | 266 |
| curation.outcome_counts.over_target | 129 |
| curation.outcome_counts.no_dominant_product | 85 |
| curation.outcome_counts.too_many_components | 39 |
| curation.outcome_counts.touches_edge | 19 |
| curation.outcome_counts.mask_too_small | 2 |
| curation.kept_product_types | 262 |
| curation.kept_light_products_meanL_gt_75 | 139 |
| sources_per_split.train | 280 |
| sources_per_split.val | 60 |
| sources_per_split.test | 60 |
| synthetic_images_per_split.train | 1680 |
| synthetic_images_per_split.val | 360 |
| synthetic_images_per_split.test | 360 |
| clean_variants_per_split.train | 472 |
| clean_variants_per_split.val | 89 |
| clean_variants_per_split.test | 104 |
| n_defects_distribution.0 | 665 |
| n_defects_distribution.1 | 1182 |
| n_defects_distribution.2 | 553 |
| cutoff_variants | 51 |
| finegrain.masks | 120 |
| … | 1 more values in the file |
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
| 2026-11-05 | D11 JPEG not generated | It's a COULD item; dropped because of the deadline |
| 2026-11-05 | Torch pinned in its own file, `requirements-torch-cpu.txt`, installed first | With one file and two indexes, `uv` took `tqdm` from the PyTorch index (wrong version) and a fresh install failed. Separate files keep each index for its own packages |

## 8. Current status & phase checklist
- [x] **Phase 0 — Setup:** scaffold, venv, pinned requirements, config loader, CLI, guide skeleton, tests, first commit
- [x] **Phase 1 — Data:** ABO download + curation, GT masks, clean references, synthetic generator (D01–D10), group split, finegrain holdout, dataset card, contact sheets, generator tests
- [ ] Phase 2 — Segmentation
- [ ] Phase 3 — Measurements + evidence maps
- [ ] Phase 4 — Decision layer
- [ ] Phase 5 — Auto-fix + re-verify
- [ ] Phase 6 — Report card + CLI + demo
- [ ] Phase 7 — Evaluation & failure analysis
- [ ] Phase 8 — Submission packaging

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

## 10. Change log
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
