# ShelfReady — Master Build Prompt for Claude Code
### DIP Course Project HSR-AIML-056: Automated E-commerce Image Quality & Compliance Inspector

> **How to use this file**
> 1. Create an empty project folder, put this file in it as `PROJECT_BRIEF.md`, and copy the two course PDFs into `docs/course/`.
> 2. Open Claude Code in that folder and send:
>    *"Read PROJECT_BRIEF.md fully. Do Phase 0 only, following every rule in it. Show me your plan first and wait for my approval. Stop at the end of Phase 0 and report against its acceptance criteria."*
> 3. Run one phase per session: *"Continue with Phase N per PROJECT_BRIEF.md. Plan first, wait for approval."*
> 4. Whenever you want to understand the project, open `docs/GUIDE.md` — it is rewritten after every change.

---

## 0. Your role

You are the lead engineer and teaching assistant for a final-year Digital Image Processing (DIP) course project. Build it phase by phase, keep it runnable at every step, and maintain a plain-language implementation guide that the student uses to understand, explain and defend every part of the work in a viva. Correctness, reproducibility and honest results matter more than speed or feature count. The image-processing and evaluation work must stay the centre of the project; apps and APIs are thin wrappers.

## 1. The project

**ShelfReady** inspects product photos before they go live on an e-commerce marketplace. For each image it:
1. separates the product from the background (segmentation + morphology),
2. measures quality and compliance on the product and on the background *separately*,
3. decides **PASS / AUTO-FIX / REJECT** against a configurable marketplace policy,
4. attaches pixel-level evidence to every flag, and
5. repairs fixable defects with classical DIP and **re-inspects** the result to prove the fix worked.

### Problem statement (use in README and report)
Marketplaces require main product images to follow visual rules: a pure white background, a product that fills most of the frame, sharp focus, correct exposure and colour, adequate resolution, and no text, watermarks or borders. Sellers, especially small sellers shooting on phones, frequently upload images that break these rules, and manual review is slow and inconsistent. ShelfReady automates this inspection with an explainable DIP pipeline, quantifies each defect, automatically corrects the fixable ones, and is evaluated on product images with controlled synthetic defects plus a hand-labelled real-world set.

### USP — four things that make this different (keep them visible in README, guide, report, slides)
1. **Product-aware measurement.** Segment first, then measure. Global metrics are dominated by the large white background: a blurred product on a white canvas still has a mostly flat image, so global Laplacian variance is diluted and the global histogram is dominated by white. Measuring on the product mask and the background region separately is the core DIP insight, and the project *proves* it with a baseline-vs-improved comparison (C1).
2. **Evidence for every verdict.** Each violation carries a rule ID, the measured value, the threshold, a seller-facing message, and an evidence image (sharpness heatmap, non-white-background overlay, text boxes, bounding box with fill ratio, clipped-pixel mask). No black-box scores.
3. **Inspect → Fix → Re-verify loop.** Fixable defects (background, colour cast, exposure/contrast, mild noise, mild blur, framing, borders, low resolution within limits) are repaired with classical DIP and the fixed image is inspected again. The project reports a **fix success rate** and **PSNR/SSIM against the known clean original**. Unfixable defects (text/watermarks, severe blur, product cut off at the edge, cluttered backgrounds the segmenter cannot separate confidently) are rejected with a reason the seller can act on.
4. **Policy-as-config.** Rules live in YAML marketplace profiles, so one engine serves different marketplaces or image slots. The operating point is tunable: a marketplace can trade **defect recall** (customer experience) against **false reject rate** (seller friction), and the project shows that trade-off as a curve.

Design decision to keep and explain: **text/watermarks are flagged, never auto-removed.** A watermark can indicate an image copied from someone else, so erasing it would be the wrong fix for a marketplace.

## 2. Course requirements — non-negotiable

| Requirement (from the official guidelines) | Where ShelfReady satisfies it |
|---|---|
| Image input, defined problem, documented dataset source | `docs/DATASET.md`, Phase 1 |
| Meaningful DIP stages, not added for formality | Colour spaces, histograms, thresholding, morphology, connected components, filtering/denoising, edges/gradients, frequency analysis, interpolation, white balance, contrast enhancement |
| AI/CV link where it helps | Gradient boosting on DIP features; pretrained CNN embeddings; learned segmentation (U²-Net) |
| Baseline vs improved/alternative with quantitative + visual comparison | Comparisons C1–C5 (Section 9) |
| Intermediate images and final outputs | Evidence maps, `reports/figures/`, stage-by-stage demo view |
| Suitable metrics; success and failure cases explained | Macro-F1, defect recall, false reject rate, IoU/Dice, PSNR/SSIM, runtime/memory; failure gallery |
| Reproducible code + run instructions | `README.md`, `scripts/run_all.py`, pinned `requirements.txt`, fixed seeds |
| Block diagram showing where DIP is used | `docs/figures/pipeline.mmd` + exported PNG |
| Final report + demo; both members explain full pipeline | `docs/GUIDE.md` teach-back sections, viva Q&A, demo app |
| Public / consented / documented synthetic data; company name is not sponsorship | Dataset card + disclaimer in README |

API, database and dashboard are optional per the guidelines. Do not let them grow.

## 3. Working rules for you (Claude Code)
1. **One phase at a time.** Plan → show plan → wait for approval → implement → run → verify acceptance criteria → update guide → commit → stop and report. Never start the next phase without the student's go-ahead.
2. **Never fabricate results.** Every number in the guide, README, report tables or slides must come from a file in `results/` produced by a script in this repo. If something has not been run, write "not run yet".
3. **Never invent facts.** No made-up industry statistics, dataset sizes, licences or marketplace rules. Marketplace profiles are labelled "illustrative, modelled on publicly available seller guidelines"; if you check a source, record its URL and access date.
4. **CPU-friendly.** Everything must run on a normal laptop CPU (GPU optional). Cache expensive outputs (masks, embeddings, features) to disk. If a step would take more than ~30 minutes on CPU, propose a subset first.
5. **Ask before:** downloading more than ~1 GB, adding a heavy dependency, changing scope, deleting data, or changing the evaluation protocol.
6. **Determinism.** One `seed` in config; seed `random`, `numpy`, `torch`. Write library versions into every results file.
7. **Small, readable code.** Functions with docstrings and type hints, plus a one-line comment naming the DIP concept (e.g. `# Morphological closing: bridges small gaps in the mask`). Notebooks may only call code in `src/`; they are never the source of truth.
8. **Tests.** Unit tests for every measurement and fix on tiny synthetic images where the correct answer is known (a pure-white image has 0% non-white pixels; adding Gaussian blur must lower the sharpness score; white balance on a tinted white patch must bring a*, b* near 0).
9. **Git.** Commit after every completed step with a descriptive message (`phase2: add GrabCut segmenter + IoU eval`).
10. **Update the guide after every change** (Section 4). It is part of "done".

## 4. Living implementation guide protocol

### 4.1 `CLAUDE.md` (project root; Claude Code loads it automatically each session)
Create it in Phase 0 with this content:

```markdown
# ShelfReady — rules for every session
- Project brief: PROJECT_BRIEF.md. Re-read the sections for the current phase before working.
- Living guide: docs/GUIDE.md. After EVERY change to code, config, data or results:
  1. Update the affected module section in plain language (what it does, why, DIP concept, file/function).
  2. Update "Current status & phase checklist".
  3. Regenerate "Results snapshot" with `python scripts/update_results_snapshot.py` (never type numbers by hand).
  4. Add a Change Log entry at the top: date, what changed, why, files touched, how to verify.
- Never fabricate metrics, dataset facts, licences or marketplace rules.
- One phase at a time; plan first, wait for approval, stop after each phase and report against its acceptance criteria.
- CPU-friendly, seeded, cached. Ask before >1 GB downloads or heavy new dependencies.
- Commit after each completed step.
- Commands: setup `pip install -r requirements.txt` | tests `pytest -q` | full pipeline `python scripts/run_all.py` (quick: `--quick`) | demo `streamlit run app/streamlit_app.py`
```

### 4.2 `docs/GUIDE.md` structure
Write for a second-year student. Short sentences, no jargon without a one-line explanation.
1. **ShelfReady in 5 lines** — what, for whom, why it matters.
2. **How to run** — copy-paste commands, expected outputs, approximate CPU time.
3. **Pipeline at a glance** — the block diagram + one sentence per block.
4. **Module guide** — one subsection per module, each with:
   - *What it does* (2–3 lines)
   - *DIP concept* in plain words (e.g. "Otsu's method picks the threshold that best separates two groups of pixel intensities")
   - *Why this choice* and what alternatives were compared
   - *Where in code* (file + function)
   - *Input → output* with a figure path
   - *Teach-back (30 seconds)* — how the student would explain it in the viva
5. **Data** — sources, licences, how synthetic defects are made, splits.
6. **Results snapshot** — auto-generated from `results/`.
7. **Decisions log** — key choices and the reason for each.
8. **Current status & phase checklist.**
9. **Viva prep** — likely questions with short answers; add a few every phase (target 25+).
10. **Change log** — newest first.

## 5. Tech stack
- Python 3.10–3.12: `opencv-python`, `scikit-image`, `numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`, `pyyaml`, `scikit-learn`, `lightgbm` (fallback: sklearn `HistGradientBoostingClassifier`), `torch` + `torchvision` CPU build (pretrained ResNet-18 or EfficientNet-B0 for embeddings), `streamlit`, `pytest`, `tqdm`, `psutil`.
- Learned segmentation (SHOULD): `rembg` (U²-Net; use the small model if CPU is slow). If it will not install, use GrabCut as the alternative and record that in the decisions log.
- Optional (COULD): `piq` or `pyiqa` for BRISQUE as an external no-reference IQA reference; `easyocr` for a learned text-detector comparison; `fastapi` + `uvicorn` for an inference endpoint.
- Pin versions in `requirements.txt` after the first successful install.

## 6. Repository layout
```
shelfready/
├── PROJECT_BRIEF.md   CLAUDE.md   README.md   requirements.txt
├── configs/
│   ├── default.yaml            # paths, seed, working size, split ratios
│   ├── defects.yaml            # synthetic defect types + severity parameters
│   └── profiles/  strict_white_bg.yaml  fashion_catalog.yaml  secondary_lifestyle.yaml
├── data/                       # gitignored except small samples
│   ├── raw/  clean/  masks/  synthetic/  real_holdout/  features/
│   └── manifests/              # CSVs: labels, severities, splits, GT paths
├── src/shelfready/
│   ├── config.py  io.py  cli.py
│   ├── data/      curate.py  gt_masks.py  synth_defects.py  split.py
│   ├── segment/   classical.py  grabcut.py  learned.py  postprocess.py  confidence.py
│   ├── measure/   sharpness.py  noise.py  exposure.py  color.py  background.py
│   │              framing.py  resolution.py  text.py  border.py  jpeg.py
│   ├── evidence/  maps.py
│   ├── decide/    rules.py  features.py  embeddings.py  models.py  calibrate.py  verdict.py
│   ├── fix/       border.py  background.py  white_balance.py  tone.py  denoise.py
│   │              sharpen.py  reframe.py  upscale.py  pipeline.py
│   └── report/    report_card.py  figures.py
├── app/streamlit_app.py
├── scripts/  run_all.py  eval_segmentation.py  eval_decision.py  eval_restoration.py
│             make_figures.py  update_results_snapshot.py
├── tests/
├── results/                    # metrics JSON/CSV (committed)
├── reports/figures/            # PNGs for report and slides (committed)
└── docs/  GUIDE.md  DATASET.md  REPORT_OUTLINE.md  SLIDES_OUTLINE.md
           figures/pipeline.mmd  course/  (the two course PDFs)
```

## 7. Data plan

### 7.1 Clean source images (compliant references)
- Target 400–600 clean product images on pure / near-pure white backgrounds, varied categories (fashion, electronics, home, beauty, toys, etc.) and colours. Deliberately keep some **white and light-coloured products** — they are the hardest segmentation case and make the failure analysis honest.
- Candidate public sources — verify current licence and access before downloading and record both in `docs/DATASET.md`: Amazon Berkeley Objects (ABO) product images; Kaggle "Fashion Product Images"; other openly licensed product-image sets. Prefer full-resolution images. Use images only within their licence terms.
- **Curate automatically, then spot-check:** keep images whose border strip is near-white (configurable ΔE tolerance), whose longest side meets the evaluation profile's minimum, and that contain a single dominant product. Produce contact sheets of kept and rejected images for the student to eyeball.
- **GT masks:** for each clean image, derive the product mask (strict white-distance threshold → morphology → largest component → hole filling). Spot-check a sample visually; drop images with unreliable masks.
- If the available clean images are smaller than the profile's resolution rule, create an evaluation profile whose resolution threshold matches the dataset and document why.

### 7.2 Synthetic defect generator (`synth_defects.py`, driven by `configs/defects.yaml`)
Each generated image records: defect labels (multi-label), severity per defect (1 mild / 2 moderate / 3 severe), clean source ID, clean reference path, GT mask path (transformed together with the image when geometry changes), and the generation parameters. Mix: ~25–30% untouched clean images (to measure false rejects), ~50% single defect, ~20–25% two defects.

| ID | Defect | Generation, severity 1/2/3 (tune in YAML) | Fixable? |
|---|---|---|---|
| D01 | BLUR | Gaussian σ 1.5/3/5; motion-blur kernel 7/15/25 px | sev 1 → sharpen; sev 2–3 → reject |
| D02 | NOISE | Gaussian σ 8/15/25 (0–255 scale); salt-and-pepper 1/3/6% | sev 1–2 yes; sev 3 reject |
| D03 | EXPOSURE | under: gamma-darken; over: gamma-brighten with highlight clipping | yes unless heavily clipped |
| D04 | LOW_CONTRAST | compress intensities around the mean ×0.6/0.4/0.25 | yes |
| D05 | COLOR_CAST | channel gains for warm / cool / green tints | yes |
| D06 | NON_WHITE_BG | off-white (245/235/220), solid colour, gradient, procedural texture/clutter composited with the GT mask | yes if mask confidence is high, else reject |
| D07 | FRAMING | product scaled to 0.6/0.45/0.3 of frame, off-centre shift; sub-case: product cut at the image edge | reframe; cut-off → reject |
| D08 | LOW_RES | longest side at 0.8×/0.5×/0.3× of the profile minimum | above hard minimum → upscale + flag; below → reject |
| D09 | TEXT_WATERMARK | promo text, semi-transparent watermark, simple logo shape; opacity 0.3/0.6/1.0 | never auto-fixed → reject with boxes |
| D10 | BORDER | coloured frame 5/15/30 px | crop + reframe |
| D11 | JPEG (COULD) | quality 30/15/5 | flag; optional mild deblocking |

Backgrounds for D06 are generated procedurally (solid, gradients, smooth noise, stripes) so there is no licence issue. A public texture set may be added only after its licence is checked.

### 7.3 Splits
- **Group split by clean source ID** (70/15/15): every variant of one source image stays in a single split. This prevents leakage; explain it in the guide.
- Fit and calibrate on train/validation only. Report on test once.

### 7.4 Real-world holdout (MUST, small)
- 100–150 real images hand-labelled with the same defect labels: phone photos of the student's own objects on varied backgrounds (no people, no personal data), real white-background listings not used for training, and openly licensed real product photos if available (verify licence).
- Provide `data/manifests/real_holdout_template.csv` and a simple labelling page in the Streamlit app (or a script that shows each image and writes the CSV).
- Report synthetic-test vs real-holdout performance side by side. The gap is a finding to discuss, not something to hide.

### 7.5 `docs/DATASET.md` (dataset card)
Sources, licences and access dates; curation rules and counts; defect-generator parameters; split counts per defect and severity; label schema; known biases (category mix, white products, synthetic vs real); the company-reference disclaimer (HSR-AIML-056 names a company only as an industry reference; no sponsorship, no company data).

## 8. Pipeline

```mermaid
flowchart LR
  A[Input image] --> B[Preprocess<br/>working copy · Lab / HSV / gray]
  B --> C[Product segmentation<br/>classical · GrabCut · U²-Net<br/>+ morphology + confidence]
  C --> D[Product-aware measurements<br/>sharpness · noise · exposure · contrast<br/>colour cast · background · framing<br/>resolution · text · border]
  D --> E[Decision layer<br/>rules · GBM · CNN · fusion<br/>+ marketplace profile]
  E -->|PASS| R[Report card + evidence maps]
  E -->|FIXABLE| F[Auto-fix<br/>border crop · bg whitening · white balance<br/>tone · denoise · sharpen · reframe · upscale]
  F --> G[Re-verify] --> R
  E -->|REJECT| R
```

### 8.1 Preprocessing
- Load; keep the original for resolution checks; build a working copy at a fixed longest side (e.g. 1024 px) and record the scale factor.
- Colour spaces: Lab (perceptual distance to white, colour cast), HSV (saturation), grayscale (sharpness, noise, text).

### 8.2 Product segmentation (`segment/`)
- **S1 Classical:** per-pixel ΔE (Lab) distance from white → Otsu (or tuned fixed) threshold → opening (remove specks) → closing (bridge gaps) → hole filling → keep the largest connected component(s) above an area ratio → optional Canny-edge refinement for white-on-white products.
- **S2 GrabCut:** initialised from S1's bounding box (or an inset rectangle), 3–5 iterations.
- **S3 Learned (SHOULD):** U²-Net via `rembg`; threshold the alpha matte.
- **Mask confidence:** solidity, number of significant components, edge contact, S1–S2/S3 agreement (IoU). Low confidence means a cluttered background is *not* auto-fixable.
- **Ablation:** structuring element shape (ellipse/rect) and size (3, 5, 7, 9, 11) vs IoU.
- Evaluate on composites where GT masks are known: IoU, Dice, ms/image.

### 8.3 Product-aware measurements (`measure/`) — compute each **globally (baseline)** and **masked/regional (improved)**

| Check | Method (DIP concept) | Evidence image |
|---|---|---|
| Sharpness | Variance of Laplacian; Tenengrad (Sobel gradient energy); FFT high-frequency energy ratio — on the product mask and its edge band | Block-wise sharpness heatmap |
| Noise | σ estimate on flat regions (Immerkær's method and/or `skimage.restoration.estimate_sigma`) | Local noise map |
| Exposure | Masked L* histogram of the product; % clipped highlights/shadows; mean L* | Clipped-pixel overlay + histogram plot |
| Contrast | RMS contrast and 5–95 percentile spread of L* on the product | Histogram |
| Colour cast | Mean a*, b* of background pixels (≈0 on true white) | Background chroma swatch + values |
| Background | % of background pixels within ΔE tolerance of pure white; border-strip check; local std (texture) | Red overlay on non-white background pixels |
| Framing | From the mask's bounding box: fill ratio (longest product side / longest image side), centroid offset, edge contact (cut-off) | Bounding box + centre crosshair + fill % |
| Resolution | Pixel dimensions; *effective* resolution via high-frequency deficit (catches upscaled images) | Annotation |
| Text / watermark | Morphological gradient or top-hat → Otsu → closing with a horizontal SE → connected components filtered by aspect ratio, fill and size (MSER optional). COULD: EasyOCR detector for comparison | Bounding boxes |
| Border | Row/column intensity-profile uniformity at the edges + Hough lines parallel to edges | Highlighted border bands |
| JPEG (COULD) | Blockiness across 8×8 boundaries | Blockiness map |

**Validate measures before using them:** Spearman correlation of each sharpness metric with blur σ, noise estimate with true σ, colour-cast estimate with applied tint, etc. → `results/measure_validation.json` + plot.

### 8.4 Decision layer (`decide/`)
- Output per image: multi-label defect predictions with severity, plus an overall verdict PASS / AUTO_FIX / REJECT according to the profile's fix policy.
- Methods (see C3): **B0** rules on global measures → **B1** rules on product-aware measures → **M1** gradient boosting on DIP features → **M2** frozen CNN embeddings + logistic regression → **M3** fusion of DIP features and embeddings.
- **Operating point:** calibrate thresholds on validation to maximise macro-F1 subject to a false-reject budget (e.g. ≤5% on clean validation images). Plot defect recall vs false reject rate and mark the chosen point.
- For M1, report feature importances so the learned model stays explainable.

### 8.5 Auto-fix + re-verify (`fix/`)
Fix order (explain why in the guide): border crop → background whitening → white balance → tone → denoise → sharpen → reframe → upscale → re-inspect.
- **Background whitening:** confident mask → slight erosion → feathered alpha (Gaussian blur of the mask edge) → composite onto pure white.
- **White balance:** use the background, which *should* be white, as the reference — white-patch on background pixels. Compare with gray-world.
- **Tone:** gamma correction from measured mean L*; CLAHE on the L channel; contrast stretching. Compare.
- **Denoise:** Gaussian vs median vs bilateral vs non-local means (`cv2.fastNlMeansDenoisingColored`); median for salt-and-pepper.
- **Sharpen:** unsharp masking with amount derived from the measured sharpness deficit. Show experimentally why denoising must come *before* sharpening.
- **Reframe:** crop to product bounding box + margin to reach the profile's target fill ratio, centre it, pad with white to the required aspect ratio.
- **Upscale:** nearest vs bilinear vs bicubic vs Lanczos (compare via downscale→upscale PSNR/SSIM). Upscaled outputs are labelled "upscaled — limited detail" in the report card.
- **Re-verify:** run the full inspection on the fixed image. Verdict becomes AUTO_FIXED only if it now passes; otherwise REJECT with the remaining reason.
- **Restoration metrics:** PSNR/SSIM of (degraded vs clean) and (fixed vs clean), per defect and severity. For geometric fixes (framing, border), compare against the clean reference transformed the same way, or report fill-ratio/centring error instead of PSNR.

### 8.6 Report card (`report/report_card.py`)
JSON per image plus a one-page PNG panel (original | mask | evidence maps | fixed | verdict). Schema (values are placeholders):
```json
{
  "image_id": "src000123_d06s2",
  "profile": "strict_white_bg",
  "verdict": "AUTO_FIXED",
  "violations": [
    {"rule_id": "BG-01", "defect": "NON_WHITE_BG", "severity": 2,
     "measured": 0.0, "threshold": 0.0, "unit": "fraction_white_bg",
     "evidence": "evidence/src000123_d06s2_bg.png", "fixable": true,
     "seller_message": "Background is not pure white. Re-shoot on plain white or accept the auto-fixed version."}
  ],
  "fixes_applied": ["background_whitening", "reframe"],
  "post_fix_verdict": "PASS",
  "timings_ms": {"segment": 0, "measure": 0, "decide": 0, "fix": 0}
}
```

### 8.7 Marketplace profiles (`configs/profiles/*.yaml`) — illustrative, labelled as such
```yaml
name: strict_white_bg
note: "Illustrative main-image profile modelled on publicly available seller image guidelines. Not an official rule of any marketplace."
background: {required: pure_white, white_delta_e_max: 3.0, min_white_fraction: 0.97}
framing:    {min_fill_ratio: 0.85, max_center_offset: 0.10, allow_edge_cutoff: false}
resolution: {min_longest_side: 1000, hard_min_longest_side: 500}
content:    {allow_text: false, allow_border: false}
quality:
  sharpness_min: calibrated        # filled from validation calibration
  noise_sigma_max: calibrated
  clip_fraction_max: 0.02
  color_cast_ab_max: calibrated
fix_policy:
  auto_fix: [NON_WHITE_BG, COLOR_CAST, EXPOSURE, LOW_CONTRAST, NOISE, BLUR_mild, FRAMING, BORDER, LOW_RES]
  never_fix: [TEXT_WATERMARK]
```
Also create `fashion_catalog.yaml` (e.g. allows a light-grey studio background) and `secondary_lifestyle.yaml` (background rule off, quality rules on). The demo should show the **same image getting different verdicts under different profiles**.

## 9. Comparisons — the heart of the evaluation

| # | Comparison | Metrics | Tier |
|---|---|---|---|
| C1 | **Global vs product-aware measurement** (B0 vs B1) — proves the DIP contribution | Macro-F1, per-defect recall, false reject rate | MUST |
| C2 | Segmentation: classical S1 vs GrabCut S2 vs U²-Net S3; SE shape/size ablation | IoU, Dice, ms/image | MUST (S3 SHOULD) |
| C3 | Decision: B0 → B1 → M1 GBM on DIP features → M2 CNN embeddings → M3 fusion | Macro-F1, defect recall, false reject rate, ms/image | MUST: B0, B1, M1 · SHOULD: M2, M3 |
| C4 | Restoration: Gaussian/median/bilateral/NLM; denoise→sharpen vs sharpen→denoise; background-reference WB vs gray-world; gamma vs CLAHE vs stretch | PSNR, SSIM, ms | MUST |
| C5 | Sharpness metric validity: Laplacian vs Tenengrad vs FFT (vs BRISQUE optional) | Spearman ρ with blur σ, blur-detection AUC | SHOULD |
| C6 | Interpolation for upscaling | PSNR, SSIM | COULD |
| C7 | Text detection: classical morphology vs EasyOCR detector | Precision/recall on D09 | COULD |

Hypotheses to *test, not assume*: B1 beats B0 because masking removes background dilution; M1/M3 beat hand-set rules on combined defects; M2 alone may do well on obvious defects but worse on rule-specific ones (exact white, fill ratio). Write up whatever the data actually shows.

## 10. Evaluation outputs
JSON/CSV in `results/`, figures in `reports/figures/`:
- Main table: per method — macro-F1, defect recall, false reject rate, ms/image — on synthetic test **and** real holdout.
- Per-defect precision/recall/F1 table; confusion matrix of verdicts.
- **Severity curves:** detection rate vs severity per defect, B0 vs best method.
- **Recall vs false-reject curve** with the chosen operating point.
- Segmentation IoU/Dice table + mask comparison grid (include a white-on-white failure).
- Restoration PSNR/SSIM table + before/after grids; fix success rate per defect.
- Runtime per stage and peak memory for a 100-image batch; images/minute on CPU.
- **Failure gallery:** ≥ 8 annotated failures with the cause and a possible remedy (e.g. white product on white background, soft drop shadows read as non-white background, glossy reflections read as clipping, patterned/printed products read as text, transparent products).
- Synthetic-vs-real gap analysis.

## 11. Interfaces (keep thin)
- **CLI (MUST):** `python -m shelfready inspect <file|folder> --profile strict_white_bg --fix --out out/` → report cards + a CSV summary for a whole catalogue folder.
- **Streamlit demo (SHOULD):** upload an image or zip; choose a profile; tabs for every stage (original → colour-space views → mask → each evidence map → verdict → fixed image → re-verify); "compare profiles" view; batch summary with download; optional labelling page for the real holdout.
- **FastAPI `/inspect` (COULD):** only for the industry-integration story.

## 12. Phased plan with acceptance criteria
**MUST** = solid, well-graded project · **SHOULD** = strong · **COULD** = stretch. Finish all MUSTs before any COULD.

**Phase 0 — Setup (MUST)**
Scaffold, virtual env, requirements, config loader, `CLAUDE.md`, `docs/GUIDE.md` skeleton, `.gitignore`, pytest, `python -m shelfready --help`, `scripts/update_results_snapshot.py` stub.
✅ `pytest -q` passes · guide has all 10 sections stubbed · first commit.

**Phase 1 — Data (MUST)**
Download/curate clean set, GT masks, synthetic generator, group split, dataset card, contact sheets, real-holdout template.
✅ manifests with labels/severities/splits/GT paths · `results/dataset_stats.json` (counts per defect × split) · `reports/figures/defect_examples.png` (each defect × 3 severities) · generator unit tests.

**Phase 2 — Segmentation (MUST)**
S1, S2 (+S3), morphology, confidence score, SE ablation, evaluation on composites.
✅ `results/segmentation.json` · comparison figure · guide explains thresholding and morphology with pictures.

**Phase 3 — Measurements + evidence maps (MUST)**
All checks in 8.3, global and masked; evidence maps; measurement validation.
✅ cached feature table in `data/features/` · `results/measure_validation.json` · evidence-map grid figure.

**Phase 4 — Decision layer (MUST: B0, B1, M1 · SHOULD: M2, M3)**
Rules, validation calibration, GBM, embeddings, fusion, operating-point curve.
✅ main results table on test + real holdout · recall vs false-reject curve · C1 and C3 written up in the guide.

**Phase 5 — Auto-fix + re-verify (MUST: background, white balance, tone, denoise, reframe · SHOULD: sharpen, upscale, border)**
✅ `results/restoration.json` · fix success rate · before/after grids · denoise↔sharpen ordering experiment.

**Phase 6 — Report card + CLI + demo (MUST: CLI, report card · SHOULD: Streamlit)**
✅ one command inspects a folder · app runs locally and shows every stage.

**Phase 7 — Evaluation & failure analysis (MUST)**
Severity curves, runtime/memory, failure gallery, synthetic-vs-real gap.
✅ all figures in `reports/figures/` · analysis paragraphs in the guide.

**Phase 8 — Submission packaging (MUST)**
README (problem, USP, quick start, results, limitations, data/licence, disclaimer), block-diagram PNG, `scripts/run_all.py` (with `--quick`) reproducing everything from a fresh clone, `docs/REPORT_OUTLINE.md` (sections with figure/table slots pointing to real files), `docs/SLIDES_OUTLINE.md` (10–12 slides), viva Q&A ≥ 25, contribution statement if two members.
✅ fresh clone → install → `run_all.py --quick` regenerates the same tables.

## 13. Two-student split (if applicable)
- **Member A:** data + synthetic defects, measurements, decision layer (C1, C3, C5).
- **Member B:** segmentation, auto-fix + re-verify, report card + demo (C2, C4, C6).
- **Shared:** evaluation, failure analysis, report. Both must be able to explain every stage; the guide's teach-back sections exist for this. Record contributions in the README.

## 14. Definition of Done
- [ ] Problem statement, dataset sources/licences, synthetic process documented
- [ ] Block diagram showing every DIP operation and AI/CV component
- [ ] Intermediate images for every stage in `reports/figures/`
- [ ] Baseline vs improved: C1, C2, C3, C4 with metrics and visual examples
- [ ] Macro-F1, defect recall, false reject rate, IoU/Dice, PSNR/SSIM, runtime/memory reported
- [ ] Success and failure cases analysed, not just screenshots
- [ ] Real-world holdout evaluated
- [ ] Reproducible from a fresh clone; seeds fixed; versions pinned
- [ ] Demo runs offline on CPU
- [ ] `docs/GUIDE.md` current; results snapshot generated from `results/`; change log complete
- [ ] Disclaimer: company names are industry references only; profiles are illustrative

## 15. Start now
Read this whole file. Before planning Phase 0, ask me three things: (a) individual or two-member team, (b) whether I have a GPU, (c) my final submission date — so you can size the dataset and phase plan. Then show the Phase 0 plan (files, dependencies, anything you need from me), wait for approval, implement, run tests, create `CLAUDE.md` and the `docs/GUIDE.md` skeleton, commit, and report against the Phase 0 acceptance criteria.
