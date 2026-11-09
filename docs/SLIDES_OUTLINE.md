# ShelfReady — slide outline (12 slides, about 10 minutes)

Numbers on the slides must be copied from the generated Results snapshot (`docs/GUIDE.md` §6). Each slide names its figure.

1. **Title.** ShelfReady: automated product-photo quality & compliance inspector. HSR-AIML-056, individual project. One-line disclaimer (industry reference only, illustrative profiles).
2. **The problem.** A marketplace's image rules, and how phone photos break them. Show 3 inputs from `data/samples/` (`coloured_bg.jpg`, `small_product.jpg`, `text.jpg`).
3. **Idea and the four USPs.** Segment first, then measure; evidence for every flag; fix and *re-verify*; policy as YAML. → `docs/figures/pipeline.png`.
4. **Data.** ABO (CC BY 4.0) → curation → 400 clean references → 10 defects × 3 severities; finegrain real photos (MIT); group split. → `reports/figures/defect_examples.png`.
5. **Segmentation (C2).** Classical vs GrabCut vs U²-Net; the hybrid. → `seg_steps.png` (left), `seg_by_style.png` (right). Message: no single method wins, and agreement is the confidence signal.
6. **Product-aware measurement (USP 1).** → `measure_validation.png`. Message: contrast, colour cast and background measures gain the most from the right region.
7. **Decision (C1 + C3).** → `decision_curves.png` plus the main-table row for each method. Message: B1 > B0, the GBM on DIP features beats the rules and the CNN embeddings, and fusion adds nothing.
8. **Evidence (USP 2).** → `evidence_grid.png` and one `panel.png` from the CLI demo.
9. **Fix + re-verify (USP 3, C4/C6).** → `restoration_c4.png` (white balance, denoise rows), `restoration_order.png`, `restoration_before_after.png`. Fix success rate from the snapshot.
9b. **(optional) JPEG artefacts, a frequency-domain check.** → `jpeg_detectors.png` + `jpeg_example.png`. Message: DCT coefficients remember the quantisation step → estimated JPEG quality. It beats the blockiness baseline; reject, don't deblock (`jpeg_deblock.png`).
10. **Policy-as-config (USP 4).** The same image under three profiles: live demo "Compare profiles" page (backup screenshot).
11. **Failures and limits.** → `failure_gallery.png` (pick 3: text absorbed into the mask, exposure without a reference, cluttered real photo). Synthetic-vs-real gap.
12. **Conclusion and next steps.** What works, what doesn't, next steps; runtime (images/minute on CPU) and reproducibility (`run_all.py`).

**Live demo (2 min, offline, CPU):** `streamlit run app/streamlit_app.py` → Inspect `data/samples/offwhite_bg.jpg` (tabs 1 → 5) → Compare profiles → Batch on `data/samples/`.
