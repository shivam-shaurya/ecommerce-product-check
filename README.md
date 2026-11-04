# ShelfReady
**Automated e-commerce image quality & compliance inspector.** DIP course project HSR-AIML-056 (solo).

> Status: Phase 0 (setup) complete. Results: not run yet.

## Problem
Marketplaces require main product images to follow visual rules: a pure white background, a product that fills most of the frame, sharp focus, correct exposure and colour, adequate resolution, and no text, watermarks or borders. Sellers, especially small sellers shooting on phones, frequently upload images that break these rules, and manual review is slow and inconsistent. ShelfReady automates this inspection with an explainable DIP pipeline, quantifies each defect, automatically corrects the fixable ones, and is evaluated on product images with controlled synthetic defects plus a hand-labelled real-world set.

## What makes it different
1. **Product-aware measurement.** It segments the product first, then measures. Global metrics are diluted by the large white background, so measuring on the product mask and on the background region separately is the core DIP idea. A baseline-vs-improved comparison (C1) tests it.
2. **Evidence for every verdict.** Each violation reports a rule ID, the measured value, the threshold, a seller message and an evidence image.
3. **Inspect → Fix → Re-verify.** Fixable defects are repaired with classical DIP and the result is inspected again. Text and watermarks are flagged, never auto-removed.
4. **Policy-as-config.** Marketplace rules live in YAML profiles, and the operating point trades defect recall against the false reject rate.

## Quick start
```powershell
uv venv --python 3.12 .venv; .venv\Scripts\activate
pip install -r requirements-torch-cpu.txt   # CPU-only torch
pip install -r requirements.txt
pytest -q
python -m shelfready --help
```

## Docs
- `docs/GUIDE.md`: the living implementation guide (start here)
- `docs/DATASET.md`: the dataset card
- `PROJECT_BRIEF.md`: the full specification

## Disclaimer
HSR-AIML-056 names a company only as an industry reference. There is no sponsorship and no company data. The marketplace profiles are illustrative, modelled on publicly available seller guidelines, and are not official rules of any marketplace.
