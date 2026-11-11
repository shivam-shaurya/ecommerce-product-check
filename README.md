# ShelfReady
**Automated e-commerce image quality & compliance inspector** — DIP course project HSR-AIML-056 (individual project).

ShelfReady checks product photos before they go live on a marketplace. It separates the product from the background, measures quality and compliance **on the product and on the background separately**, decides **PASS / AUTO-FIX / REJECT** against a configurable marketplace profile, attaches pixel-level evidence to every flag, repairs fixable defects with classical DIP and **re-inspects** the result to prove the fix worked.

![pipeline](docs/figures/pipeline.png)

## Problem
Marketplaces require main product images to follow visual rules: a pure white background, a product that fills most of the frame, sharp focus, correct exposure and colour, adequate resolution, and no text, watermarks or borders. Sellers, especially small sellers shooting on phones, frequently upload images that break these rules, and manual review is slow and inconsistent. ShelfReady automates this inspection with an explainable DIP pipeline, quantifies each defect, automatically corrects the fixable ones, and is evaluated on product images with controlled synthetic defects plus a hand-labelled real-world set.

## What makes it different
1. **Product-aware measurement.** Segment first, then measure. Whole-image statistics are dominated by the white canvas or confused by the product's own colour. Measuring on the product, its edge band and the background separately beats the global baseline (comparison C1: rules B0 vs B1, and the same GBM on global vs product-aware features).
2. **Evidence for every verdict.** Each violation has a rule ID, the measured value with its unit, the clean-catalogue reference range, the model score vs threshold, a seller message and an evidence image (sharpness heatmap, non-white overlay, clipped pixels, bounding box with fill %, text boxes, border band).
3. **Inspect → Fix → Re-verify.** Fixes use classical DIP: background-referenced white balance, confidence-gated background whitening, gamma/contrast stretch, median/non-local-means denoising, unsharp masking, reframing and Lanczos upscaling. Every fixed image is inspected again and only counts as AUTO_FIXED if it passes. **Text and watermarks are flagged, never removed**, because a watermark can mean the image belongs to someone else.
4. **Policy-as-config.** YAML profiles (`configs/profiles/`) say which defects count, from which severity, and what may be auto-fixed. The same image gets different verdicts under different profiles, and the operating point trades defect recall against false rejects (`reports/figures/decision_curves.png`).

**Beyond the core checks (COULD tier):**
- **JPEG compression artefacts (D11).** Estimates the JPEG quality from the DCT coefficients themselves: on the 8×8 grid they are still multiples of the quantisation step. It is compared with a spatial blockiness baseline. Heavy compression is rejected and never "deblocked", because the measured gain of five deblocking filters is too small to recover the lost detail.
- **An HTTP API.**

## Quick start (Windows/macOS/Linux, CPU only, Python 3.10–3.12)
```bash
python -m venv .venv            # or: uv venv --python 3.12 .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-torch-cpu.txt
pip install -r requirements.txt
pytest -q
```
- **Inspect images:** `python -m shelfready inspect data/samples --profile strict_white_bg --fix --out out/`. This writes `out/<image>/report.json`, `panel.png`, `evidence/*.png` and `fixed.png`, plus `out/summary.csv`.
  - The first inspection needs the trained models. A fresh clone gets them from `python scripts/run_all.py --quick` (or the full run).
- **HTTP API:** `python -m shelfready serve`, then open http://127.0.0.1:8000/docs. `POST /inspect` (multipart `file`, query `profile`, `fix`, `include_images`) returns the same report card as the CLI.
- **Demo app:** `streamlit run app/streamlit_app.py`. Pages:
  - **Seller upload:** the real-world use case. Check a batch of photos before listing and download the listing-ready images.
  - **Pipeline walkthrough:** every intermediate image of all 8 DIP stages, including each fix step.
  - **Compare profiles.**
  - **Results dashboard.**
  - **Holdout labelling.**
- **Reproduce everything:** `python scripts/run_all.py` (full run, about 1.5–2 h on a laptop CPU, about 1.3 GB download).
- **Quick check:** `python scripts/run_all.py --quick` (30-source subset; writes to `results/quick/`, so the committed full results are not overwritten).

## Results
All numbers below are generated from `results/*.json` by `scripts/update_results_snapshot.py`; none are typed by hand. Figures are in `reports/figures/`.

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

## Limitations (see `docs/GUIDE.md` §4.15 and the failure gallery)
- **Text/watermark detection is the weakest check.** Products carry legitimate packaging text, overlays mostly land on the product (products fill about 90% of the frame), and the segmenter can absorb a bold overlay into the product mask.
- **Exposure can't be judged reliably from one image without a reference.** Product colour and exposure are confounded.
- **Synthetic vs real:** segmentation drops sharply on cluttered real user photos. Decision metrics on the real holdout need the hand labels (not run yet).
- **Mask confidence is conservative on textured backgrounds:** it relies on agreement with the classical segmenter, so some correct masks are not trusted for whitening.
- **Small test cells:** each defect × severity cell of the synthetic test split has only about 8–23 images.

## Data and licences
- **Amazon Berkeley Objects (ABO)**, CC BY 4.0, https://amazon-berkeley-objects.s3.amazonaws.com/index.html (accessed 2026-11-05). Images are resized, the background is normalised to pure white, products are re-centred and synthetic defects are added.
- **finegrain-product-masks-lite**, MIT, https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite (accessed 2026-11-05). Used for the real holdout and real-photo segmentation evaluation only.
- **Pretrained weights:**
  - U²-Net (Qin et al., Apache-2.0; ONNX export from the rembg project).
  - ResNet-18 (torchvision, ImageNet).
- **Procedural backgrounds and text** are generated by our own code.
- Raw data is not redistributed: `data/` is gitignored except manifests and the demo samples. Full details are in `docs/DATASET.md`.

## Documentation
- `docs/GUIDE.md`: the living implementation guide, with module explanations, a decisions log, viva Q&A and the change log (start here).
- `docs/DATASET.md`: the dataset card.
- `docs/REPORT_OUTLINE.md` and `docs/SLIDES_OUTLINE.md`: the report and presentation skeletons, pointing at real figures and tables.
- `PROJECT_BRIEF.md`: the full specification.

## Contribution
Individual project. All design, implementation, experiments and documentation were done by the student, with AI pair-programming assistance (Claude Code). Every result was produced by the scripts in this repository.

## Disclaimer
HSR-AIML-056 names a company only as an industry reference. There is no sponsorship and no company data. The marketplace profiles are illustrative, modelled on publicly available seller guidelines, and are not official rules of any marketplace.
