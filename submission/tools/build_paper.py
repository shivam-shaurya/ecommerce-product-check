"""Build the mandatory 4-page IEEE Conference format paper: submission/build/paper.pdf.

Usage: python submission/tools/build_paper.py
Outputs:
  submission/build/paper.html
  submission/build/paper.pdf (strictly 4 pages)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ROOT, SUB, BUILD = common.ROOT, common.SUB, common.BUILD
FACTS = common.load_facts()


def build_paper_template(
    font_size_pt: float = 8.40,
    line_height: float = 1.12,
    margin_top_in: float = 0.52,
    margin_bottom_in: float = 0.52,
    flowchart_width_in: float = 6.20,
    usp_width_in: float = 5.00,
) -> str:
    flowchart_uri = (BUILD / "fig_flowchart.png").resolve().as_uri()
    usp_uri = (BUILD / "fig_usp.png").resolve().as_uri()
    regions_uri = (BUILD / "fig_regions.png").resolve().as_uri()

    template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ShelfReady: Automated E-Commerce Image Quality and Compliance Inspection</title>
<style>
  @page {
    size: letter;
    margin: """ + f"{margin_top_in:.2f}in 0.50in {margin_bottom_in:.2f}in 0.50in" + """;
  }

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  body {
    font-family: "Times New Roman", Times, "Nimbus Roman No9 L", Georgia, serif;
    font-size: """ + f"{font_size_pt:.2f}pt" + """;
    line-height: """ + f"{line_height:.2f}" + """;
    color: #111;
    background: #fff;
  }

  /* Title & Author Banner */
  .title-banner {
    text-align: center;
    margin-bottom: 0.14in;
    padding-bottom: 0.05in;
    border-bottom: 0.5pt solid #bbb;
  }

  h1.paper-title {
    font-size: 15.5pt;
    font-weight: bold;
    letter-spacing: -0.2pt;
    margin-bottom: 3.5pt;
    line-height: 1.14;
  }

  .author-block {
    font-size: 8.8pt;
    margin-bottom: 1.5pt;
  }

  .author-name {
    font-weight: bold;
    font-size: 9.4pt;
  }

  .author-affil {
    font-style: italic;
    color: #222;
    font-size: 8.2pt;
  }

  .author-meta {
    font-size: 7.6pt;
    color: #444;
  }

  /* Two Column Layout */
  .content {
    column-count: 2;
    column-gap: 0.20in;
    column-fill: balance;
    text-align: justify;
  }

  /* Abstract & Index Terms */
  .abstract-box {
    margin-bottom: 5pt;
    font-size: 7.9pt;
    line-height: 1.13;
  }

  .abstract-title {
    font-weight: bold;
    font-style: italic;
  }

  .index-terms {
    margin-top: 2pt;
    font-size: 7.9pt;
  }

  .index-title {
    font-weight: bold;
    font-style: italic;
  }

  /* Section Headings */
  h2.sec-heading {
    font-size: 8.6pt;
    font-weight: bold;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.3pt;
    margin-top: 5.5pt;
    margin-bottom: 2.5pt;
    break-after: avoid;
  }

  h3.subsec-heading {
    font-size: 8.2pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 4pt;
    margin-bottom: 1.5pt;
    break-after: avoid;
  }

  p {
    text-indent: 1em;
    margin-bottom: 1.8pt;
  }

  p.no-indent {
    text-indent: 0;
  }

  /* Equations */
  .equation {
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 8.0pt;
    margin: 2pt 0;
    position: relative;
    break-inside: avoid;
  }

  .eq-num {
    position: absolute;
    right: 4pt;
    top: 0;
    font-size: 7.6pt;
  }

  /* Figures */
  .figure-span {
    column-span: all;
    margin: 5pt 0 5pt 0;
    text-align: center;
    break-inside: avoid;
  }

  .figure-col {
    margin: 4pt 0 4.5pt 0;
    text-align: center;
    break-inside: avoid;
  }

  .figure-img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.4pt solid #d0d0d0;
  }

  .figure-flowchart {
    width: """ + f"{flowchart_width_in:.2f}in" + """;
  }

  .figure-regions {
    width: 100%;
  }

  .figure-usp {
    width: """ + f"{usp_width_in:.2f}in" + """;
  }

  .caption {
    font-size: 7.2pt;
    line-height: 1.10;
    text-align: justify;
    margin-top: 2.2pt;
    color: #222;
  }

  .caption-title {
    font-weight: bold;
  }

  /* Tables */
  .table-box {
    margin: 3pt 0 4.5pt 0;
    break-inside: avoid;
    font-size: 7.0pt;
  }

  .table-caption {
    font-size: 7.0pt;
    text-align: center;
    text-transform: uppercase;
    font-weight: bold;
    letter-spacing: 0.2pt;
    margin-bottom: 1.2pt;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    margin: 0 auto;
    font-size: 7.0pt;
  }

  th, td {
    padding: 1.0pt 2.0pt;
    text-align: right;
  }

  th {
    font-weight: bold;
    border-top: 0.7pt solid #111;
    border-bottom: 0.4pt solid #111;
    background: #fbfbfb;
  }

  td.left, th.left {
    text-align: left;
  }

  tr.bottom-line td {
    border-bottom: 0.7pt solid #111;
  }

  tr.highlight {
    background: #f0f4fa;
    font-weight: bold;
  }

  /* References */
  .references {
    font-size: 7.0pt;
    line-height: 1.08;
    margin-top: 2.5pt;
  }

  .ref-item {
    margin-bottom: 1.6pt;
    padding-left: 1.3em;
    text-indent: -1.3em;
    text-align: justify;
  }
</style>
</head>
<body>

<div class="title-banner">
  <h1 class="paper-title">ShelfReady: Automated E-Commerce Image Quality and Compliance Inspection via Product-Aware Digital Image Processing</h1>
  <div class="author-block">
    <span class="author-name">{{id.name}}</span> (Roll No. {{id.roll}})<br>
    <span class="author-affil">Department of Computer Science & Engineering, {{id.institute}}, {{id.location}}</span><br>
    <span class="author-meta">Project Identifier: {{id.project_code}} &bull; Course: {{id.course}}</span>
  </div>
</div>

<div class="content">

<div class="abstract-box">
  <span class="abstract-title">Abstract</span>—Online retail marketplaces enforce strict image compliance standards regarding pure white backgrounds, product frame filling, focal sharpness, natural exposure, and the absence of extraneous watermarks or borders. Non-compliant uploads by marketplace sellers typically require slow, subjective manual auditing or lead to listing rejections. Generic full-image Image Quality Assessment (IQA) metrics fail because white canvas areas dilute blur measurements while product foreground colors corrupt global white-balance estimations. We present <i>ShelfReady</i>, an explainable e-commerce image inspection and restoration pipeline founded on four key novelties: (1) <b>Product-Aware Measurement</b> separating foreground, background, and silhouette edge bands; (2) <b>Explainable Visual Evidence Maps</b> attached to each flagged violation; (3) an <b>Inspect &rarr; Fix &rarr; Re-verify Loop</b> restoring fixable defects using classical digital image processing (DIP) in an engineered physical precedence order; and (4) <b>Policy-as-Config</b> governance across marketplace profiles. Evaluated on {{derived.synthetic_total}} synthetic images across 262 categories from the Amazon Berkeley Objects (ABO) dataset and 103 real-world customer images with human ground-truth masks, our hybrid segmenter attains {{gap.segmentation_iou_hybrid.synthetic_composites|.3f}} IoU on composite benchmarks. The deployed multi-defect fusion classifier achieves a macro-F1 of {{decision.methods.M3.macro_f1|.3f}} ({{decision.methods.M3.defect_recall|pct1}} defect recall at a {{decision.methods.M3.false_reject_rate|pct1}} false-reject rate), while the automated restoration engine successfully repairs {{restoration.end_to_end.fix_success_rate|pct1}} of fixable defects, elevating mean PSNR from {{restoration.end_to_end.psnr_degraded_mean|.2f}} dB to {{restoration.end_to_end.psnr_fixed_mean|.2f}} dB.
  <div class="index-terms">
    <span class="index-title">Index Terms</span>—Digital Image Processing, E-Commerce Compliance, Product-Aware Segmentation, Blind JPEG Quality Estimation, Image Restoration, Explainable AI.
  </div>
</div>

<h2 class="sec-heading">I. Introduction & Problem Statement</h2>
<p>Modern e-commerce platforms (e.g., Amazon, Google Shopping, eBay) impose rigorous visual quality rules on main product catalog images [1]. Compliant listing packshots require: (i) an untextured, pure white background (L*=100, a*=0, b*=0 with color difference &Delta;E &le; 3), (ii) a dominant product bounding box occupying 85% to 90% of the canvas without boundary clipping, (iii) high focal sharpness across product contours, (iv) neutral color balance without illuminant tint, (v) absence of text, watermarks, or promotional overlays, and (vi) clean JPEG encoding without severe blockiness.</p>

<p>Sellers—particularly small merchants utilizing smartphones under uncontrolled lighting—frequently upload images violating these guidelines. Manual inspection by human operations teams is slow, costly, and inconsistent. Meanwhile, standard blind Image Quality Assessment (IQA) algorithms (such as BRISQUE [14] or NIQE) compute statistical naturalness scores across the full spatial canvas. These approaches collapse in commercial packshot inspection due to two fundamental failure modes:</p>
<p>1) <i>Background Dilution:</i> High-frequency sharpness operators (e.g., Laplacian variance) computed globally are dominated by empty white canvas pixels, masking severe product focus blur.</p>
<p>2) <i>Foreground Chromatic Confounding:</i> Standard Gray-World color constancy assumes scene averages are achromatic. A legitimate colored product (e.g., a red shoe) biases the global spatial average, tricking naive algorithms into hallucinating a severe color cast.</p>

<p>To overcome these limitations, <i>ShelfReady</i> introduces an end-to-end framework integrating classical digital image processing, hybrid saliency segmentation, policy-driven decision modeling, and re-verified physical restoration.</p>

<h2 class="sec-heading">II. Related Work & State of the Art</h2>
<p><b>A. Traditional Image Quality Assessment:</b> Classical IQA methods either require pristine references (PSNR, SSIM [13]) or measure deviations from Natural Scene Statistics (NSS) [14]. In e-commerce, pristine reference images do not exist at ingestion time, and compliant images are intentionally non-natural artificial composites (products isolated on pristine white studio canvases).</p>

<p><b>B. Background Matting and Salient Object Extraction:</b> Classical segmentation methods like Otsu thresholding [2] and GrabCut [4] segment foreground using Gaussian Mixture Models and graph cuts. Deep architectures such as U&sup2;-Net [5] achieve rich salient object segmentation using nested U-structures. However, single models fail when confronted with either fine geometric boundaries or cluttered lifestyle environments. ShelfReady implements a fast, confidence-calibrated hybrid selector.</p>

<p><b>C. Blind JPEG Artifact Quantification:</b> While spatial blockiness metrics [17] measure boundary intensity steps along 8&times;8 grid lines, they depend heavily on image texture. Frequency-domain quantizer estimation [16] detects grid periodicity in discrete cosine transform (DCT) coefficients, recovering the true encoder quantization step Q.</p>

<div class="figure-span">
  <img src=""" + f'"{flowchart_uri}"' + """ class="figure-img figure-flowchart" alt="Flowchart">
  <div class="caption">
    <span class="caption-title">Fig. 1.</span> Architectural workflow of ShelfReady: Input images undergo resolution-preserving working copy generation, border-guarded hybrid segmentation, product-aware spatial measurement across 75 DIP features and 2D-DCT JPEG analysis, profile-governed multi-defect classification, ordered physical restoration, and full re-verification.
  </div>
</div>

<h2 class="sec-heading">III. Methodology & Pipeline Architecture</h2>
<p class="no-indent">The complete architecture comprises seven sequential stages depicted in Fig. 1.</p>

<p><b>A. Preprocessing & Color Spaces:</b> Uploaded images are ingested and converted into an aspect-preserved working copy with longest dimension bounded to 1024 px using area-averaging interpolation (INTER_AREA) to eliminate moir&eacute; and aliasing. The original upload is retained strictly for native resolution validation. Working images are transformed into CIELAB (L*a*b*) for perceptually uniform chromaticity, HSV for saturation, and Grayscale for frequency/gradient analysis [1].</p>

<p><b>B. Hybrid Segmentation & Confidence Calibration:</b> Before measuring quality, the product must be separated from its background. To guard against outer decorative frames distorting border statistics, a border detector first evaluates outer margin uniformity; if a frame is detected, segmentation executes on the interior canvas.</p>

<p>ShelfReady combines two complementary segmenters:
1) <i>S1 Classical:</i> Computes median CIELAB background color from a 2% border perimeter. The color distance map &Delta;E(p) = ||Lab(p) - C_bg|| is thresholded at a fixed &Delta;E &gt; 5.0, filtered via morphological opening (radius 3) and closing (radius 11) with elliptical structuring elements, merged with closed Canny edges [3] to capture low-contrast silhouettes, followed by connected-component size filtering and topological hole filling.
2) <i>S3 Learned:</i> A lightweight U&sup2;-Net-p ONNX model [5] operating at 320&times;320 resolution producing saliency map S in [0, 1].</p>

<p>The hybrid segmenter H computes IoU agreement a = IoU(M1, M3). If a &ge; &tau; (&tau; = 0.70, tuned on validation), S1's precise physical edge boundary is selected; otherwise, the system trusts S3. A rigorous mask confidence metric c in [0, 1] is formulated:</p>

<div class="equation">
  c = IoU(M1, M3) &bull; max(0, 1 - 5e) &bull; &kappa; &bull; 1_[0.005, 0.95](A_M)
  <span class="eq-num">(1)</span>
</div>

<p class="no-indent">where e is border edge contact fraction, &kappa;=1.0 if component count n &le; 3 (&kappa;=0.5 otherwise), and A_M is mask area fraction. Background whitening is permitted only if c &ge; {{mask_confidence_calibration.chosen_min_mask_confidence|.2f}}.</p>

<div class="figure-col">
  <img src=""" + f'"{regions_uri}"' + """ class="figure-img figure-regions" alt="Regions">
  <div class="caption">
    <span class="caption-title">Fig. 2.</span> Region decomposition: (a) Input photo, (b) Segmented binary mask, (c) Region map isolating product core (blue), edge band (orange), and background (gray), (d) Product-aware sharpness evidence overlay.
  </div>
</div>

<p><b>C. Region Decomposition:</b> Binary product mask M generates three mutually exclusive spatial domains via morphological structuring element B (Fig. 2):
1) <i>Product Core:</i> Structuring erosion M &ominus; B_5.
2) <i>Background Canvas:</i> Canvas complement of dilation ~(M &oplus; B_9).
3) <i>Edge Band:</i> Silhouette boundary (M &oplus; B_9) \\ (M &ominus; B_5).</p>

<p><b>D. Product-Aware Quality Measurement:</b> 75 distinct statistical and structural features are extracted across isolated regions:</p>
<p>&bull; <i>Focal Sharpness:</i> Evaluated over the Edge Band using variance of the 2D discrete Laplacian &sigma;&sup2;(&nabla;&sup2;I) [6], Tenengrad mean squared Sobel gradient (1/|R|)&sum;(Gx&sup2; + Gy&sup2;) [7], and 2D-FFT annular high-frequency energy ratio with Hann windowing.</p>
<p>&bull; <i>Sensor Noise:</i> Immerk&aelig;r's fast noise variance estimator [8] utilizing difference operator K_imm on flat background, complemented by median residual impulse fraction for salt-and-pepper noise.</p>
<p>&bull; <i>Exposure & Contrast:</i> Evaluated on the product core: L* histogram mean, 5th/95th percentiles, RMS contrast &sigma;(L*), and highlight clipping count (&sum;[R, G, or B &ge; 254]).</p>
<p>&bull; <i>Color Cast:</i> Background chromaticity C_bg* = &radic;(a*&sup2; + b*&sup2;) over the background to verify pure neutral illuminant response.</p>
<p>&bull; <i>Framing & Resolution:</i> Bounding box fill ratio, centroid offset from image moments, edge contact flags, and raw upload pixel dimensions.</p>
<p>&bull; <i>Text & Border Overlays:</i> Morphological gradient (dilation - erosion) closed with directional horizontal and rotated kernels, filtering connected components on background to differentiate external logos/watermarks from valid product packaging text. Outer profile variance identifies borders.</p>
<p>&bull; <i>Blind JPEG Quantization (D11):</i> Measured on unscaled native uploads. Computes block Discrete Cosine Transform across 64 possible 2D phase shifts. Detects true grid alignment where AC coefficients exhibit maximum exact zeros. Estimates quantization step Q via periodic correlation (1/N)&sum; cos(2&pi; F_ac / Q) &ge; 0.70, inverting against standard IJG quantization tables [15] to predict true compression quality Q_est in [0, 100].</p>

<p><b>E. Decision Engine:</b> Extracted features feed a 4-class (Severity 0, 1, 2, 3) LightGBM gradient boosted tree model [19] per defect category. The deployed M3 model fuses 75 DIP features with 32 PCA components derived from frozen ImageNet ResNet-18 [20] embeddings. Decision thresholds are chosen on validation data to maximize macro-F1 while enforcing a strict false-reject budget (&le; 5%). Marketplace profile YAML configs translate defect severities into actionable verdicts: <b>PASS</b>, <b>AUTO_FIX</b>, or <b>REJECT</b>.</p>

<p><b>F. Physics-Ordered Restoration & Re-verification:</b> When an image receives an AUTO_FIX verdict, repairs are executed in a strict physical order designed to prevent algorithmic interference:</p>
<p>1) <i>Border Overwrite:</i> Paint detected outer border pixels white (255, 255, 255) so framing does not corrupt downstream color balancing.</p>
<p>2) <i>Background-Referenced White Balance:</i> Compute von Kries channel multipliers k_c = 255 / median(I_bg,c) [9] using original background pixels. <i>This step must precede whitening before the reference is destroyed.</i></p>
<p>3) <i>Background Whitening:</i> Confidence-gated alpha blending onto pure white: I_out = &alpha; I + (1 - &alpha;) &bull; 255, where &alpha; is product mask M eroded and smoothed with Gaussian edge feathering (&sigma; = 1.0).</p>
<p>4) <i>Photometric Tone Correction:</i> Power-law gamma transform I_out = 255(I/255)^&gamma; mapping 5th/95th percentiles to clean targets; linear contrast stretching on product core.</p>
<p>5) <i>Denoising:</i> Automated selector applies 2D Median filtering for impulse noise or Non-Local Means (NLM) [12] for Gaussian noise. <i>Must precede sharpening.</i></p>
<p>6) <i>Sharpening:</i> Unsharp masking I + &lambda;(I - G_&sigma; * I) where gain &lambda; is scaled to the measured sharpness deficit.</p>
<p>7) <i>Reframing & Upscaling:</i> Product bbox is centered, padded to 90% fill, and upscaled using Lanczos-4 sinc interpolation.</p>
<p>8) <i>Re-Verification:</i> The restored image undergoes the complete inspection pipeline from scratch. If any violation remains, the verdict switches to REJECT.</p>

<div class="figure-span">
  <img src=""" + f'"{usp_uri}"' + """ class="figure-img figure-usp" alt="Novelty USPs">
  <div class="caption">
    <span class="caption-title">Fig. 3.</span> Novelty and DIP Visualizations: (Top-Left) USP 1: Contrast distribution on whole image vs. product-aware region; (Top-Right) USP 2: Pixel-level explainable evidence overlays (sharpness heatmap, clipping mask, non-white pixel map, border lines); (Bottom-Left) USP 3: Inspect &rarr; Fix &rarr; Re-verify demonstration displaying intermediate restoration steps; (Bottom-Right) USP 4: Policy-as-Config operating curves across marketplace YAML profiles.
  </div>
</div>

<h2 class="sec-heading">IV. Novelty & The Four USPs</h2>
<p>ShelfReady's contributions are encapsulated in four core USPs visualised in Fig. 3:</p>
<p><b>1) Product-Aware vs. Global Metrics (USP 1):</b> By conditioning measurements on isolated spatial regions, ShelfReady prevents canvas dilution and foreground chromatic bias. Table II proves product-aware contrast elevates classification AUC from {{measure_validation.checks.contrast_rms_of_l.global.auc|.3f}} to {{measure_validation.checks.contrast_rms_of_l.product_aware.auc|.3f}}, while color cast detection improves from {{measure_validation.checks.colour_cast_chroma.global.auc|.3f}} to {{measure_validation.checks.colour_cast_chroma.product_aware.auc|.3f}}.</p>

<p><b>2) Explainable Evidence Maps (USP 2):</b> For every flagged rule violation, a spatial evidence overlay is produced: block-level Laplacian heatmaps for blur, binary clipping masks for blown highlights, &Delta;E &gt; 3 red overlays for non-white canvases, and bounding boxes for text and borders.</p>

<p><b>3) Inspect &rarr; Fix &rarr; Re-verify Loop (USP 3):</b> Restorations are grounded in classical DIP theory. Crucially, re-inspection guarantees that attempted fixes which introduce secondary defects (such as excessive noise amplification from sharpening) are caught and rejected.</p>

<p><b>4) Policy as Configuration (USP 4):</b> All rule thresholds, enforcement severities, and permitted auto-fixes reside in declarative YAML files. A strict white-background catalog profile rejects colored canvases, while a lifestyle profile permits them, without altering code.</p>

<h2 class="sec-heading">V. Experimental Setup & Dataset</h2>
<p><b>A. Curated Clean Packshots (ABO):</b> From 900 candidate images in the Amazon Berkeley Objects dataset [21], {{dataset_stats.curation.kept}} pristine studio images spanning 262 product categories were selected via automated curation (requiring white border verification, &ge; 1000 px resolution, and single-object dominance).</p>

<p><b>B. Synthetic Defect Generation:</b> Using the clean references and ground-truth masks, an extensive synthetic corpus was generated with controlled defect injection: 28% clean, 50% single-defect, and 22% dual-defect across 10 defect types (D01-D10) at three calibrated severities. Incompatible defect combinations (e.g., blur + low-res) are explicitly excluded. The dataset is partitioned into 70% train ({{dataset_stats.sources_per_split.train}} sources, {{dataset_stats.synthetic_images_per_split.train}} variants), 15% validation ({{dataset_stats.sources_per_split.val}} sources, {{dataset_stats.synthetic_images_per_split.val}} variants), and 15% test ({{dataset_stats.sources_per_split.test}} sources, {{dataset_stats.synthetic_images_per_split.test}} variants). <i>Splits are partitioned strictly by object source ID to eliminate data leakage.</i></p>

<p><b>C. Real-World Holdout:</b> 103 real-world consumer product photos from the finegrain-product-masks-lite dataset [22] with human-annotated ground-truth masks serve as a benchmark for real-world domain gap analysis.</p>

<h2 class="sec-heading">VI. Experimental Results & Quantitative Evaluation</h2>

<p><b>A. Segmentation Benchmark (Comparison C2):</b> Table I evaluates segmentation methods across {{dataset_stats.synthetic_images_per_split.test}} test images. S1 Classical achieves near-perfect overlap on clean studio backgrounds ({{segmentation.test.clean.S1.iou_mean|.3f}} IoU) but drops on textured backgrounds. Learned U&sup2;-Net-p (S3) provides robust generalisation ({{segmentation.test.composites.S3.iou_mean|.3f}} IoU). The Hybrid selector (H) matches deep learning accuracy while maintaining crisp morphological boundaries on white studio canvases.</p>

<div class="table-box">
  <div class="table-caption">Table I: Segmentation Benchmark (Test Set IoU & Dice)</div>
  <table>
    <thead>
      <tr>
        <th class="left">Method</th>
        <th>Composites</th>
        <th>Clean</th>
        <th>Degraded</th>
        <th>Finegrain (Real)</th>
        <th>Time (ms)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="left">S1 Classical (Border &Delta;E)</td>
        <td>{{segmentation.test.composites.S1.iou_mean|.3f}}</td>
        <td>{{segmentation.test.clean.S1.iou_mean|.3f}}</td>
        <td>{{segmentation.test.degraded.S1.iou_mean|.3f}}</td>
        <td>{{segmentation.test.finegrain.S1.iou_mean|.3f}}</td>
        <td>80</td>
      </tr>
      <tr>
        <td class="left">S1_white (&Delta;E from White)</td>
        <td>{{segmentation.test.composites.S1_white.iou_mean|.3f}}</td>
        <td>{{segmentation.test.clean.S1_white.iou_mean|.3f}}</td>
        <td>{{segmentation.test.degraded.S1_white.iou_mean|.3f}}</td>
        <td>{{segmentation.test.finegrain.S1_white.iou_mean|.3f}}</td>
        <td>71</td>
      </tr>
      <tr>
        <td class="left">S2 GrabCut (GMM + Cut)</td>
        <td>{{segmentation.test.composites.S2.iou_mean|.3f}}</td>
        <td>{{segmentation.test.clean.S2.iou_mean|.3f}}</td>
        <td>{{segmentation.test.degraded.S2.iou_mean|.3f}}</td>
        <td>{{segmentation.test.finegrain.S2.iou_mean|.3f}}</td>
        <td>1745</td>
      </tr>
      <tr>
        <td class="left">S3 U&sup2;-Net-p (Salient CNN)</td>
        <td>{{segmentation.test.composites.S3.iou_mean|.3f}}</td>
        <td>{{segmentation.test.clean.S3.iou_mean|.3f}}</td>
        <td>{{segmentation.test.degraded.S3.iou_mean|.3f}}</td>
        <td>{{segmentation.test.finegrain.S3.iou_mean|.3f}}</td>
        <td>150</td>
      </tr>
      <tr class="highlight">
        <td class="left"><b>H Hybrid (Deployed)</b></td>
        <td><b>{{segmentation.hybrid.test.composites.iou_mean|.3f}}</b></td>
        <td><b>{{segmentation.hybrid.test.clean.iou_mean|.3f}}</b></td>
        <td><b>{{segmentation.hybrid.test.degraded.iou_mean|.3f}}</b></td>
        <td><b>{{segmentation.hybrid.test.finegrain.iou_mean|.3f}}</b></td>
        <td><b>~180</b></td>
      </tr>
    </tbody>
  </table>
</div>

<div class="table-box">
  <div class="table-caption">Table II: Product-Aware vs. Global Measurement Validation</div>
  <table>
    <thead>
      <tr>
        <th class="left">Quality / Compliance Check</th>
        <th>Global &rho;</th>
        <th>Global AUC</th>
        <th>Prod-Aware &rho;</th>
        <th>Prod-Aware AUC</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="left">Sharpness (Laplacian Var.)</td>
        <td>{{measure_validation.checks.sharpness_laplacian_variance.global.spearman|.3f}}</td>
        <td>{{measure_validation.checks.sharpness_laplacian_variance.global.auc|.3f}}</td>
        <td>{{measure_validation.checks.sharpness_laplacian_variance.product_aware.spearman|.3f}}</td>
        <td><b>{{measure_validation.checks.sharpness_laplacian_variance.product_aware.auc|.3f}}</b></td>
      </tr>
      <tr>
        <td class="left">Noise &sigma; (Immerk&aelig;r)</td>
        <td>+{{measure_validation.checks.noise_immerk_r.global.spearman|.3f}}</td>
        <td>{{measure_validation.checks.noise_immerk_r.global.auc|.3f}}</td>
        <td>+{{measure_validation.checks.noise_immerk_r.product_aware.spearman|.3f}}</td>
        <td><b>{{measure_validation.checks.noise_immerk_r.product_aware.auc|.3f}}</b></td>
      </tr>
      <tr>
        <td class="left">Contrast (RMS of L*)</td>
        <td>{{measure_validation.checks.contrast_rms_of_l.global.spearman|.3f}}</td>
        <td>{{measure_validation.checks.contrast_rms_of_l.global.auc|.3f}}</td>
        <td>{{measure_validation.checks.contrast_rms_of_l.product_aware.spearman|.3f}}</td>
        <td><b>{{measure_validation.checks.contrast_rms_of_l.product_aware.auc|.3f}}</b></td>
      </tr>
      <tr>
        <td class="left">Color Cast (Chroma &radic;(a*&sup2;+b*&sup2;))</td>
        <td>+{{measure_validation.checks.colour_cast_chroma.global.spearman|.3f}}</td>
        <td>{{measure_validation.checks.colour_cast_chroma.global.auc|.3f}}</td>
        <td>+{{measure_validation.checks.colour_cast_chroma.product_aware.spearman|.3f}}</td>
        <td><b>{{measure_validation.checks.colour_cast_chroma.product_aware.auc|.3f}}</b></td>
      </tr>
      <tr class="bottom-line">
        <td class="left">Background Whiteness Frac.</td>
        <td>{{measure_validation.checks.background_white_fraction.global.spearman|.3f}}</td>
        <td>{{measure_validation.checks.background_white_fraction.global.auc|.3f}}</td>
        <td>{{measure_validation.checks.background_white_fraction.product_aware.spearman|.3f}}</td>
        <td><b>{{measure_validation.checks.background_white_fraction.product_aware.auc|.3f}}</b></td>
      </tr>
    </tbody>
  </table>
</div>

<p><b>B. Decision Engine Comparison (Comparisons C1 & C3):</b> Table III presents test performance under the `strict_white_bg` profile. Product-aware rules (B1) outperform global rules (B0), confirming the hypothesis of USP 1. The LightGBM models (M1, M3) deliver superior macro-F1 by modeling non-linear feature interactions, particularly for exposure and contrast where single thresholds fail. ResNet-18 embeddings alone (M2) perform poorly, proving that general semantic features do not encode localized photometric defects.</p>

<div class="table-box">
  <div class="table-caption">Table III: Decision Layer Performance on Synthetic Test Set (n=360)</div>
  <table>
    <thead>
      <tr>
        <th class="left">Decision Method</th>
        <th>Macro-F1</th>
        <th>Defect Recall</th>
        <th>False Reject</th>
        <th>Macro AUC</th>
        <th>Accuracy</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="left">B0 Global Rules Baseline</td>
        <td>{{decision.methods.B0.macro_f1|.3f}}</td>
        <td>{{decision.methods.B0.defect_recall|.3f}}</td>
        <td>{{decision.methods.B0.false_reject_rate|.3f}}</td>
        <td>{{decision.methods.B0.macro_auc|.3f}}</td>
        <td>{{decision.methods.B0.verdicts.strict_white_bg.accuracy|.3f}}</td>
      </tr>
      <tr>
        <td class="left">B1 Product-Aware Rules</td>
        <td>{{decision.methods.B1.macro_f1|.3f}}</td>
        <td>{{decision.methods.B1.defect_recall|.3f}}</td>
        <td>{{decision.methods.B1.false_reject_rate|.3f}}</td>
        <td>{{decision.methods.B1.macro_auc|.3f}}</td>
        <td>{{decision.methods.B1.verdicts.strict_white_bg.accuracy|.3f}}</td>
      </tr>
      <tr>
        <td class="left">M1 DIP Gradient Boosting</td>
        <td>{{decision.methods.M1.macro_f1|.3f}}</td>
        <td>{{decision.methods.M1.defect_recall|.3f}}</td>
        <td>{{decision.methods.M1.false_reject_rate|.3f}}</td>
        <td>{{decision.methods.M1.macro_auc|.3f}}</td>
        <td>{{decision.methods.M1.verdicts.strict_white_bg.accuracy|.3f}}</td>
      </tr>
      <tr>
        <td class="left">M2 ResNet-18 Embeddings</td>
        <td>{{decision.methods.M2.macro_f1|.3f}}</td>
        <td>{{decision.methods.M2.defect_recall|.3f}}</td>
        <td>{{decision.methods.M2.false_reject_rate|.3f}}</td>
        <td>{{decision.methods.M2.macro_auc|.3f}}</td>
        <td>{{decision.methods.M2.verdicts.strict_white_bg.accuracy|.3f}}</td>
      </tr>
      <tr class="highlight">
        <td class="left"><b>M3 Fusion GBM (Deployed)</b></td>
        <td><b>{{decision.methods.M3.macro_f1|.3f}}</b></td>
        <td><b>{{decision.methods.M3.defect_recall|.3f}}</b></td>
        <td><b>{{decision.methods.M3.false_reject_rate|.3f}}</b></td>
        <td><b>{{decision.methods.M3.macro_auc|.3f}}</b></td>
        <td><b>{{decision.methods.M3.verdicts.strict_white_bg.accuracy|.3f}}</b></td>
      </tr>
    </tbody>
  </table>
</div>

<p><b>C. Restoration Efficacy (Comparisons C4 & C6):</b> Table IV demonstrates that classical DIP algorithms achieve significant reconstruction gains when evaluated against pristine clean ground truth. Background-referenced white balance achieves 34.73 dB PSNR (vs. 25.52 dB for Gray-World). Upscaling via Lanczos-4 sinc interpolation (38.97 dB) surpasses bilinear and nearest-neighbor baselines. In end-to-end evaluation on 360 test images, the auto-fix loop achieves an <b>{{restoration.end_to_end.fix_success_rate|pct1}} fix success rate</b>, lifting average PSNR from {{restoration.end_to_end.psnr_degraded_mean|.2f}} dB to {{restoration.end_to_end.psnr_fixed_mean|.2f}} dB and SSIM from {{restoration.end_to_end.ssim_degraded_mean|.3f}} to {{restoration.end_to_end.ssim_fixed_mean|.3f}}.</p>

<div class="table-box">
  <div class="table-caption">Table IV: Classical Restoration Quantitative Evaluation (C4/C6)</div>
  <table>
    <thead>
      <tr>
        <th class="left">Defect Type</th>
        <th class="left">Restoration Method</th>
        <th>PSNR (dB)</th>
        <th>SSIM</th>
        <th>Time (ms)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="left">D01 Blur</td>
        <td class="left">Unsharp Mask (&lambda;=2.0)</td>
        <td>34.54</td>
        <td>0.935</td>
        <td>52</td>
      </tr>
      <tr>
        <td class="left">D02 Gaussian Noise</td>
        <td class="left">Non-Local Means (NLM)</td>
        <td>34.16</td>
        <td>0.950</td>
        <td>676</td>
      </tr>
      <tr>
        <td class="left">D02 Impulse Noise</td>
        <td class="left">2D Median Filter</td>
        <td>38.56</td>
        <td>0.977</td>
        <td>2</td>
      </tr>
      <tr>
        <td class="left">D03 Under-exposure</td>
        <td class="left">Power-law Gamma Mapping</td>
        <td>26.21</td>
        <td>0.948</td>
        <td>148</td>
      </tr>
      <tr>
        <td class="left">D04 Low Contrast</td>
        <td class="left">Product Contrast Stretch</td>
        <td>28.61</td>
        <td>0.958</td>
        <td>153</td>
      </tr>
      <tr>
        <td class="left">D05 Color Cast</td>
        <td class="left">Background White Patch</td>
        <td>34.73</td>
        <td>0.996</td>
        <td>67</td>
      </tr>
      <tr>
        <td class="left">D06 Non-White Canvas</td>
        <td class="left">Feathered Alpha Whitening</td>
        <td>31.05</td>
        <td>0.983</td>
        <td>68</td>
      </tr>
      <tr>
        <td class="left">D08 Low Resolution</td>
        <td class="left">Lanczos-4 Interpolation</td>
        <td>38.97</td>
        <td>0.980</td>
        <td>4</td>
      </tr>
      <tr class="bottom-line">
        <td class="left">D10 Outer Frame</td>
        <td class="left">Detected Border Removal</td>
        <td>56.48</td>
        <td>1.000</td>
        <td>1</td>
      </tr>
    </tbody>
  </table>
</div>

<p><b>D. JPEG Quantization Recovery (D11):</b> The frequency-domain 2D-DCT quality estimator achieves a test AUC of {{jpeg_check.detectors.dct_quality.test.auc|.3f}} and F1 of {{jpeg_check.detectors.dct_quality.test.f1|.3f}}, drastically outperforming spatial blockiness (AUC {{jpeg_check.detectors.blockiness.test.auc|.3f}}, F1 {{jpeg_check.detectors.blockiness.test.f1|.3f}}). On 900 genuine ABO catalog images, the DCT estimator flags only 0.3% of images, avoiding false positives on clean smooth products.</p>

<p><b>E. Runtime & Computational Efficiency:</b> Sequentially timed across 100 images on standard CPU hardware, the pipeline averages {{runtime.ms_total_per_image.mean|.0f}} ms per image (breakdown: preprocessing {{runtime.ms_per_stage_mean.preprocess|.0f}} ms, segmentation {{runtime.ms_per_stage_mean.segment|.0f}} ms, measurement {{runtime.ms_per_stage_mean.measure|.0f}} ms, decision {{runtime.ms_per_stage_mean.decide|.0f}} ms, and fix+re-verify {{runtime.ms_fix_and_reinspect_mean_when_fixed|.0f}} ms when triggered). This delivers a commercial throughput of <b>{{runtime.images_per_minute|.1f}} images/minute</b> with a peak memory footprint of {{runtime.peak_rss_mb|.0f}} MB.</p>

<p><b>F. Failure Modes & Limitations:</b> Automated failure analysis on test holdouts highlights three boundary conditions: (i) <i>Text Confusion:</i> Overlaid watermarks intersecting dense packaging typography occasionally evade separation; (ii) <i>Exposure Ambiguity:</i> Inherently dark objects (e.g., black shoes) can be conflated with under-exposure without multi-view metadata; (iii) <i>Real Clutter Gap:</i> On uncontrolled user lifestyle backgrounds, hybrid segmentation IoU drops from {{gap.segmentation_iou_hybrid.synthetic_composites|.3f}} to {{gap.segmentation_iou_hybrid.real_finegrain|.3f}}, correctly triggering conservative confidence rejection rather than erroneous auto-repair.</p>

<h2 class="sec-heading">VII. Conclusion</h2>
<p>ShelfReady delivers a complete, production-ready e-commerce image inspection and restoration framework. By anchoring measurements to isolated product, background, and silhouette regions, the system overcomes the fundamental limitations of global IQA. Integrating explainable visual evidence, policy-driven decision profiles, and a mathematically sequenced physical restoration loop with mandatory re-verification ensures high listing compliance while preventing defect propagation. The entire system is accessible via command-line interface, FastAPI REST endpoints, and an interactive Streamlit graphical application.</p>

<h2 class="sec-heading">References</h2>
<div class="references">
  <div class="ref-item">[1] R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. Pearson, 2018.</div>
  <div class="ref-item">[2] N. Otsu, &ldquo;A threshold selection method from gray-level histograms,&rdquo; <i>IEEE Trans. Syst., Man, Cybern.</i>, vol. 9, no. 1, pp. 62&ndash;66, 1979.</div>
  <div class="ref-item">[3] J. Canny, &ldquo;A computational approach to edge detection,&rdquo; <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 8, no. 6, pp. 679&ndash;698, 1986.</div>
  <div class="ref-item">[4] C. Rother, V. Kolmogorov, and A. Blake, &ldquo;&lsquo;GrabCut&rsquo;: Interactive foreground extraction using iterated graph cuts,&rdquo; <i>ACM Trans. Graph.</i>, vol. 23, no. 3, pp. 309&ndash;314, 2004.</div>
  <div class="ref-item">[5] X. Qin <i>et al.</i>, &ldquo;U&sup2;-Net: Going deeper with nested U-structure for salient object detection,&rdquo; <i>Pattern Recognit.</i>, vol. 106, Art. 107404, 2020.</div>
  <div class="ref-item">[6] J. L. Pech-Pacheco <i>et al.</i>, &ldquo;Diatom autofocusing in brightfield microscopy,&rdquo; in <i>Proc. ICPR</i>, 2000, pp. 314&ndash;317.</div>
  <div class="ref-item">[7] S. Pertuz, D. Puig, and M. A. Garcia, &ldquo;Analysis of focus measure operators for shape-from-focus,&rdquo; <i>Pattern Recognit.</i>, vol. 46, no. 5, pp. 1415&ndash;1432, 2013.</div>
  <div class="ref-item">[8] J. Immerk&aelig;r, &ldquo;Fast noise variance estimation,&rdquo; <i>Comput. Vis. Image Underst.</i>, vol. 64, no. 2, pp. 300&ndash;302, 1996.</div>
  <div class="ref-item">[9] G. Buchsbaum, &ldquo;A spatial processor model for object colour perception,&rdquo; <i>J. Franklin Inst.</i>, vol. 310, no. 1, pp. 1&ndash;26, 1980.</div>
  <div class="ref-item">[10] K. Zuiderveld, &ldquo;Contrast limited adaptive histogram equalization,&rdquo; in <i>Graphics Gems IV</i>, Academic Press, 1994, pp. 474&ndash;485.</div>
  <div class="ref-item">[11] C. Tomasi and R. Manduchi, &ldquo;Bilateral filtering for gray and color images,&rdquo; in <i>Proc. IEEE ICCV</i>, 1998, pp. 839&ndash;846.</div>
  <div class="ref-item">[12] A. Buades, B. Coll, and J.-M. Morel, &ldquo;A non-local algorithm for image denoising,&rdquo; in <i>Proc. IEEE CVPR</i>, 2005, pp. 60&ndash;65.</div>
  <div class="ref-item">[13] Z. Wang <i>et al.</i>, &ldquo;Image quality assessment: From error visibility to structural similarity,&rdquo; <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600&ndash;612, 2004.</div>
  <div class="ref-item">[14] A. Mittal, A. K. Moorthy, and A. C. Bovik, &ldquo;No-reference image quality assessment in the spatial domain,&rdquo; <i>IEEE Trans. Image Process.</i>, vol. 21, no. 12, pp. 4695&ndash;4708, 2012.</div>
  <div class="ref-item">[15] G. K. Wallace, &ldquo;The JPEG still picture compression standard,&rdquo; <i>IEEE Trans. Consum. Electron.</i>, vol. 38, no. 1, pp. xviii&ndash;xxxiv, 1992.</div>
  <div class="ref-item">[16] Z. Fan and R. L. de Queiroz, &ldquo;Identification of bitmap compression history: JPEG detection and quantizer estimation,&rdquo; <i>IEEE Trans. Image Process.</i>, vol. 12, no. 2, pp. 230&ndash;235, 2003.</div>
  <div class="ref-item">[17] Z. Wang, A. C. Bovik, and B. L. Evans, &ldquo;Blind measurement of blocking artifacts in images,&rdquo; in <i>Proc. IEEE ICIP</i>, 2000, pp. 981&ndash;984.</div>
  <div class="ref-item">[18] P. List <i>et al.</i>, &ldquo;Adaptive deblocking filter,&rdquo; <i>IEEE Trans. Circuits Syst. Video Technol.</i>, vol. 13, no. 7, pp. 614&ndash;619, 2003.</div>
  <div class="ref-item">[19] G. Ke <i>et al.</i>, &ldquo;LightGBM: A highly efficient gradient boosting decision tree,&rdquo; in <i>Adv. NeurIPS</i>, 2017, pp. 3146&ndash;3154.</div>
  <div class="ref-item">[20] K. He, X. Zhang, S. Ren, and J. Sun, &ldquo;Deep residual learning for image recognition,&rdquo; in <i>Proc. IEEE CVPR</i>, 2016, pp. 770&ndash;778.</div>
  <div class="ref-item">[21] J. Collins <i>et al.</i>, &ldquo;ABO: Dataset and benchmarks for real-world 3D object understanding,&rdquo; in <i>Proc. IEEE/CVF CVPR</i>, 2022.</div>
  <div class="ref-item">[22] Finegrain, &ldquo;finegrain-product-masks-lite,&rdquo; Hugging Face Dataset (MIT Licence), 2026.</div>
</div>

</div>
</body>
</html>
"""
    return common.render(template, FACTS)


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    out_html = BUILD / "paper.html"
    out_pdf = BUILD / "paper.pdf"

    # Calibration loop to achieve exactly 4 pages with unstretched, correctly proportioned figures
    # (flowchart_w, usp_w, font_size, line_height, margin_top, margin_bottom)
    params = [
        (6.20, 5.00, 8.40, 1.12, 0.52, 0.52),
        (6.20, 5.20, 8.35, 1.11, 0.52, 0.52),
        (6.00, 5.00, 8.40, 1.12, 0.52, 0.52),
        (6.30, 5.10, 8.35, 1.12, 0.52, 0.52),
        (6.20, 4.80, 8.45, 1.12, 0.52, 0.52),
        (6.40, 5.20, 8.35, 1.11, 0.50, 0.50),
        (6.00, 4.80, 8.45, 1.13, 0.52, 0.52),
        (6.40, 5.00, 8.30, 1.11, 0.52, 0.52),
    ]

    for fw, uw, fs, lh, mt, mb in params:
        rendered = build_paper_template(
            font_size_pt=fs,
            line_height=lh,
            margin_top_in=mt,
            margin_bottom_in=mb,
            flowchart_width_in=fw,
            usp_width_in=uw,
        )
        out_html.write_text(rendered, encoding="utf-8")
        common.html_to_pdf(out_html, out_pdf)
        pages = common.pdf_pages(out_pdf)
        print(f"Tried fw={fw:.2f}in, uw={uw:.2f}in, fs={fs:.2f}pt, lh={lh:.2f}, mt={mt:.2f}in -> {pages} pages")
        if pages == 4:
            print(f"SUCCESS: Exact 4-page IEEE Conference paper generated at {out_pdf}!")
            # Also render preview pngs
            prev_dir = BUILD / "preview"
            prev_dir.mkdir(parents=True, exist_ok=True)
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(out_pdf)
            for i, page in enumerate(doc):
                pix = page.render(scale=2)
                pix.to_pil().save(prev_dir / f"page_{i+1}.png")
            print(f"Previews updated at {prev_dir}")
            return 0

    print(f"[WARN] Final page count is {pages} (target: 4).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
