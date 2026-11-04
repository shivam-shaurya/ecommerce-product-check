# ShelfReady dataset card

## Disclaimer
Course project HSR-AIML-056 names a company only as an industry reference. There is no sponsorship and no company data. The marketplace profiles in `configs/profiles/` are illustrative, modelled on publicly available seller guidelines, and are not official rules of any marketplace.

## 1. Sources, licences, access dates

| Source | What we use | Licence | URL | Accessed |
|---|---|---|---|---|
| **Amazon Berkeley Objects (ABO)** | Main catalogue images (originals) of listings in `listings_0.json.gz`. Only individual images are fetched; no archive is downloaded. | CC BY 4.0: credit required, link to the licence, indicate changes | https://amazon-berkeley-objects.s3.amazonaws.com/index.html | 2026-11-05 |
| **finegrain-product-masks-lite** | 103 real product photos (50 user-generated, 28 studio lifestyle, 25 packshot) with 120 pixel-accurate product masks | MIT | https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite | 2026-11-05 |
| **Procedural** (our code) | Backgrounds for D06, and text and logos for D09 (OpenCV Hershey fonts) | n/a (generated) | `src/shelfready/data/synth_defects.py` | n/a |

**ABO attribution:** "Amazon Berkeley Objects" by Collins et al., CC BY 4.0. **Changes made:** the images are resized; the background is set to exactly (255, 255, 255); the product is re-centred on a square 1024 px canvas; and synthetic defects are added (Section 3).

**finegrain:** used unchanged as a real-world holdout and as a segmentation test set with human-made masks. It is never used for training.

Raw files stay on the local disk only, in `data/raw/`, which is gitignored. Only the manifests (CSV) are committed. Each image's source URL is in `data/manifests/abo_candidates.csv`.

## 2. Curation rules (`src/shelfready/data/curate.py`, thresholds in `configs/default.yaml`)
1. **Sampling:** a seeded, category-balanced sample of 900 ABO main images whose longest side is at least 1000 px. It takes at most 12 per product type, so phone cases (the most common type in ABO) don't dominate.
2. **White border:** at least 97% of a 2%-wide border strip must be within ΔE76 < 6 of pure white. A failure means the background is coloured, or the product reaches the frame edge.
3. **Resolution:** the longest side must be at least 1000 px.
4. **One dominant product:** the GT mask must cover 3–92% of the image, touch the outer edge on at most 1% of edge pixels, have at most 3 kept components, and its largest component must hold at least 60% of the mask area.
5. **Category balance:** up to 400 passing images are kept, picked round-robin over product types. The rest are marked `over_target`.
6. **Human spot-check:** `reports/figures/curation_kept.png`, `curation_rejected.png` and `gt_mask_spotcheck.png`.

**GT masks** (`gt_masks.py`): threshold on ΔE76 from white (above 5 counts as product), then opening (3 px ellipse), closing (9 px ellipse), then keep components at least 5% of the largest, then hole filling.

**Clean references:**
- The product is cropped to its bounding box and scaled so its longest side is 90% of a 1024×1024 canvas, then centred.
- The background is set to exactly (255, 255, 255), with a 1 px feathered edge.
- These images are compliant with every profile by construction.

## 3. Synthetic defect generator
- **Code and parameters:** code in `src/shelfready/data/synth_defects.py`; every parameter in `configs/defects.yaml`.
- **Variants per source:** 6, each starting from a compliant **base render**: random flip, fill ratio 0.87–0.95, centre shift of at most 2%.
- **Mix:** 28% clean, 50% one defect, 22% two defects.
- **Excluded pairs** (ambiguous labels): BLUR+LOW_RES, EXPOSURE+LOW_CONTRAST, COLOR_CAST+NON_WHITE_BG.
- **Application order:** framing → background → exposure → contrast → colour cast → blur → noise → text → border → low resolution.

| ID | Defect | How it is made | Severity 1 / 2 / 3 |
|---|---|---|---|
| D01 | BLUR | Gaussian blur or motion blur (line kernel at a random angle) | σ 1.5/3/5 · kernel 7/15/25 px |
| D02 | NOISE | Additive Gaussian noise or salt-and-pepper | σ 8/15/25 · 1/3/6% of pixels |
| D03 | EXPOSURE | under: out = in^γ (γ > 1); over: γ < 1 × gain (clipping) | γ 1.5/2.0/2.8 · γ 0.7/0.5/0.35 with gain 1.0/1.1/1.25 |
| D04 | LOW_CONTRAST | Product only: out = mean + f·(in − mean) | f 0.6/0.4/0.25 |
| D05 | COLOR_CAST | Per-channel gains (warm/cool/green) on the whole image | see YAML |
| D06 | NON_WHITE_BG | Composite with the GT mask onto off-white, solid, gradient, smooth noise, stripes or clutter | grey 245/235/220 · blend 0.25/0.6/1.0 |
| D07 | FRAMING | Product re-scaled and shifted; 20% of cases are cut off at an edge (15–35% outside) | fill 0.6/0.45/0.3 |
| D08 | LOW_RES | Area down-sampling relative to the profile minimum (1000 px) | 800/500/300 px |
| D09 | TEXT_WATERMARK | Promo text, a diagonal watermark, or a corner logo badge, alpha-blended; boxes recorded | opacity 0.3/0.6/1.0 |
| D10 | BORDER | Coloured or black frame | 5/15/30 px |

D11 (JPEG) is a COULD item and is not generated.

**The clean reference for any variant** is its base render, rebuilt exactly from `base_params` with `base_render()`. Geometric defects (D07, D08, D10) transform the GT mask together with the image.

## 4. Splits
- A group split by `source_id`, 70/15/15, seeded (`src/shelfready/data/split.py`).
- All variants of one product are in the same split, so the model never sees a test product during training (no leakage).

## 5. Label schema
`data/manifests/synthetic.csv`, one row per image:
- **Identity and files:** `image_id`, `source_id`, `variant`, `split`, `image_path`, `gt_mask_path`, `clean_ref_path`, `clean_ref_mask_path`, `base_params` (JSON).
- **Labels:**
  - `D01`…`D10`: the severity of each defect, from 0 (absent) to 3.
  - `defects`: a compact form of the same, e.g. `D06:2|D07:1`.
  - `n_defects` and `is_clean`.
  - `cutoff`: True if the product is cut at the edge, which makes it unfixable.
- **Generation details:** `text_boxes` (D09 boxes as xywh), `params` (JSON of every value used, per defect), `seed`.

The real holdout, `data/manifests/real_holdout.csv`, uses the same `D01`…`D10` severity columns, plus `cutoff`, `labelled`, `labeller`, `labelled_date` and `notes`. `border_white_hint` is a measured hint only, never a label.

## 6. Real-world holdout
- **Images:** the 103 finegrain photos. They are hand-labelled by the student with `python scripts/label_holdout.py`. A finegrain image counts as part of the holdout only once its `labelled` flag is True.
- **Status:** labelling not done yet.
- **Masks:** the 120 finegrain masks are used in Phase 2 to evaluate segmentation on real photos.

## 7. Counts
<!-- DATASET_COUNTS_START -->
_Generated from `results/dataset_stats.json` (2026-11-04T19:52:01+00:00)._

**Curation**

| outcome | images |
|---|---|
| kept | 400 |
| border_not_white | 266 |
| over_target | 129 |
| no_dominant_product | 85 |
| too_many_components | 39 |
| touches_edge | 19 |
| mask_too_small | 2 |

Candidates checked: 900 · kept: 400 · product types kept: 262 · light products kept (mean L* > 75): 139

**Splits** (group split by source)

| | train | val | test |
|---|---|---|---|
| clean sources | 280 | 60 | 60 |
| synthetic images | 1680 | 360 | 360 |
| of which clean (no defect) | 472 | 89 | 104 |

**Defect × severity × split** (an image with two defects counts once for each)

| defect | train s1/s2/s3 | val s1/s2/s3 | test s1/s2/s3 |
|---|---|---|---|
| D01_BLUR | 50/51/48 | 13/13/7 | 23/15/9 |
| D02_NOISE | 54/61/46 | 10/5/10 | 15/11/9 |
| D03_EXPOSURE | 54/43/43 | 16/15/11 | 8/11/16 |
| D04_LOW_CONTRAST | 60/61/44 | 14/15/7 | 14/14/8 |
| D05_COLOR_CAST | 65/49/47 | 11/12/12 | 10/10/12 |
| D06_NON_WHITE_BG | 45/56/47 | 11/13/9 | 11/12/11 |
| D07_FRAMING | 47/63/61 | 12/13/16 | 8/10/15 |
| D08_LOW_RES | 47/51/59 | 12/12/6 | 11/12/10 |
| D09_TEXT_WATERMARK | 54/49/71 | 13/8/14 | 9/10/10 |
| D10_BORDER | 58/48/56 | 11/15/15 | 10/13/12 |

Defects per image: 0 → 665, 1 → 1182, 2 → 553 · cut-off framing variants: 51
finegrain: 103 images, 120 masks.
<!-- DATASET_COUNTS_END -->

## 8. Known biases and limitations
- **Category mix:** set by ABO's catalogue (mostly Amazon-brand home, grocery, fashion and electronics items) and capped per product type. It is not representative of any one marketplace.
- **White and light products:** curation drops products whose white-distance mask is unreliable. Very light products are therefore under-represented among the clean sources, which flatters segmentation on synthetic data. The finegrain masks and the failure gallery (Phase 7) check this honestly.
- **Synthetic vs real:** synthetic defects are cleaner and more uniform than real ones (for example, real colour casts also change shadows, and real blur varies with depth). The synthetic-vs-real gap is reported in Phase 7.
- **Clean definition:** "clean" means compliant with our illustrative profiles after normalisation. It does not mean professionally photographed.
- **Drop shadows:** ABO shadows that are darker than ΔE 5 become part of the GT mask.
