# ShelfReady — final report outline

Every figure and table slot below points at a file that a script in this repository regenerates. Numbers come from the matching file in `results/` (copy them from the generated **Results snapshot** in `docs/GUIDE.md` §6, never retype them from memory).

## 1. Introduction (≈ 0.75 page)
- The problem statement. Use the README paragraph verbatim.
- Why manual review doesn't scale, and why rules must be explainable for sellers.
- Contributions: the four USPs (product-aware measurement · evidence · inspect → fix → re-verify · policy-as-config).
- Disclaimer: the company is an industry reference only; the profiles are illustrative.

## 2. Data (≈ 1 page)
- **Sources and licences:** ABO (CC BY 4.0), finegrain-product-masks-lite (MIT), procedural backgrounds and text. → `docs/DATASET.md` §1.
- **Curation pipeline and counts.** → Table: `docs/DATASET.md` §7 "Curation" (from `results/dataset_stats.json`). Figures: `reports/figures/curation_kept.png`, `curation_rejected.png`, `gt_mask_spotcheck.png`.
- **Clean-reference normalisation** (pure white, 1024² canvas, 90% fill) and why it's needed.
- **Synthetic defects D01–D10 × 3 severities.** → Figure: `reports/figures/defect_examples.png`. Table: `docs/DATASET.md` §3.
- **Group split by source** (leakage) and the defect × severity × split counts. → `docs/DATASET.md` §7.
- **Real holdout** (finegrain photos, hand labels): status and labelling tool.

## 3. Method (≈ 3 pages)
- **Block diagram.** → `docs/figures/pipeline.png`.
- **3.1 Preprocessing:** working copy (area interpolation) and colour spaces (Lab, HSV, grey).
- **3.2 Segmentation:**
  - S1 classical (ΔE from the border colour → threshold → opening/closing → components → hole filling → Canny), S2 GrabCut, S3 U²-Net (our ONNX inference).
  - The hybrid and the mask confidence.
  - Figure: `reports/figures/seg_steps.png`.
- **3.3 Product-aware measurements:** a table of the 10 checks with the DIP concept, global vs product-aware region and evidence map (reuse `docs/GUIDE.md` §4.10). → Figure: `reports/figures/evidence_grid.png`.
- **3.4 Decision layer:**
  - Verdict policy (profile `checks`).
  - Rules with clean-quantile thresholds (B0/B1), GBM (M1), CNN embeddings (M2), fusion (M3).
  - Calibration on val with the false-reject budget.
- **3.5 Auto-fix and re-verify:** the fix order table with justifications (`docs/GUIDE.md` §4.13), the confidence gate, and why watermarks are never removed.
- **3.5b D11 JPEG:** the DCT quantisation-step estimate → estimated quality; grid search; the clipping and DC pitfalls (`docs/GUIDE.md` §4.16).
- **3.6 Report card and interfaces:** → example `out/demo/<image>/panel.png` (generate with the CLI command in the README). Interfaces: CLI, Streamlit demo, HTTP API (`python -m shelfready serve`).

## 4. Experiments and results (≈ 3 pages)
- **4.1 C2 Segmentation:**
  - Table: IoU/Dice/ms per method × set (`results/segmentation.json` → snapshot).
  - Figures: `seg_by_style.png`, `seg_comparison.png`, `seg_ablation_se.png`, `seg_confidence.png`.
  - Discussion: where each method fails; the hybrid.
- **4.2 Measurement validation (incl. C5):** table of ρ/AUC global vs product-aware (`results/measure_validation.json`). Figure: `measure_validation.png`.
- **4.3 C1 + C3 Decision:**
  - Main table: macro-F1, defect recall, false-reject rate, macro-AUC, verdict accuracy, ms (`results/decision.json`).
  - Figures: `decision_curves.png`, `decision_c1_per_defect.png`, `decision_methods.png`, `decision_m1_importance.png`, `decision_verdict_confusion.png`, `severity_curves.png`.
- **4.4 C4 + C6 Restoration:**
  - Table: PSNR/SSIM per fix alternative (`results/restoration.json`).
  - Figures: `restoration_c4.png`, `restoration_order.png`, `restoration_before_after.png`, `restoration_fix_success.png`.
  - End-to-end fix success rate.
- **4.5 D11 JPEG artefacts (COULD):**
  - Table: the two detectors (blockiness vs DCT quality estimate), with val F1, test AUC/F1/false-flag rate and real-image flag rates (`results/jpeg_check.json`).
  - Table: deblocking PSNR by severity.
  - Figures: `jpeg_detectors.png`, `jpeg_deblock.png`, `jpeg_example.png`.
  - Discussion: spatial vs frequency-domain evidence; why heavy compression is rejected, not fixed.
- **4.5b Runtime and memory:** `results/runtime.json` (stage times, images/minute, peak RSS).
- **4.6 Real holdout and the synthetic-vs-real gap:** `results/gap.json` (+ real-holdout rows in `decision.json` once labelled).

## 5. Failure analysis (≈ 1 page)
- Figure: `reports/figures/failure_gallery.png`. The 8 cases are rule-selected; their selection rule, values, cause and remedy are in `results/failure_gallery.json`.
- Discussion grouped by root cause: missing reference (exposure), ambiguous content (packaging vs overlay text), segmentation limits (white-on-white, clutter), conservative confidence, compliance ≠ fidelity.

## 6. Conclusion and future work (≈ 0.5 page)
- What product-aware DIP delivers, and where it doesn't.
- Next steps:
  - a learned text detector (C7);
  - per-defect thresholds;
  - an exposure reference;
  - a confidence signal independent of S1;
  - more real labelled data.

## Appendix
- Reproducibility: `python scripts/run_all.py` (and `--quick`); seeds; pinned versions (every `results/*.json` carries `meta.versions`).
- Decisions log (`docs/GUIDE.md` §7).
- Dataset card (`docs/DATASET.md`).
