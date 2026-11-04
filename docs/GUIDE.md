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

_Modules added in later phases: data (Phase 1), segment (2), measure + evidence (3), decide (4), fix (5), report + app (6)._

## 5. Data
Not collected yet (Phase 1). The plan: about 400 clean product images on white backgrounds from public, licence-checked sources, plus synthetic defects with known severity, a group split by source image (70/15/15), and about 100 hand-labelled real photos. Full details will go in `docs/DATASET.md`.

## 6. Results snapshot
<!-- RESULTS_SNAPSHOT_START -->
_No results yet — not run yet. This section is regenerated by `scripts/update_results_snapshot.py`._
<!-- RESULTS_SNAPSHOT_END -->

## 7. Decisions log
| Date | Decision | Reason |
|---|---|---|
| 2026-11-04 | Solo project, CPU-only, deadline under 3 weeks → MUST tier first, ~400 clean images, ~100 real holdout | Fits the timeline; the brief allows 400–600 images |
| 2026-11-04 | Python 3.12 (via uv) in `.venv` | The system Python was a 3.10 release candidate (pre-release); 3.12 is stable and in the brief's range |
| 2026-11-04 | torch/torchvision CPU-only build | No GPU; the CPU build is much smaller |
| 2026-11-04 | `rembg` (U²-Net) deferred to Phase 2 | It is a heavy dependency; the brief says to ask first |
| 2026-11-04 | Package installed in editable mode (`-e .` in requirements) | `python -m shelfready` works from anywhere and the tests import the real code |
| 2026-11-05 | Torch pinned in its own file, `requirements-torch-cpu.txt`, installed first | With one file and two indexes, `uv` took `tqdm` from the PyTorch index (wrong version) and a fresh install failed. Separate files keep each index for its own packages |

## 8. Current status & phase checklist
- [x] **Phase 0 — Setup:** scaffold, venv, pinned requirements, config loader, CLI, guide skeleton, tests, first commit
- [ ] Phase 1 — Data
- [ ] Phase 2 — Segmentation
- [ ] Phase 3 — Measurements + evidence maps
- [ ] Phase 4 — Decision layer
- [ ] Phase 5 — Auto-fix + re-verify
- [ ] Phase 6 — Report card + CLI + demo
- [ ] Phase 7 — Evaluation & failure analysis
- [ ] Phase 8 — Submission packaging

**Waiting on you:** copy the two course PDFs into `docs/course/`.

## 9. Viva prep
1. **Q: What problem does ShelfReady solve?** A: It automatically checks whether product photos follow marketplace image rules (white background, framing, sharpness, exposure, no text). It explains each failure with evidence, and fixes what can be fixed.
2. **Q: Why convert to Lab instead of measuring in RGB?** A: Lab separates lightness from colour, and Euclidean distance in Lab (ΔE) roughly matches perceived colour difference. "How far from white" is therefore meaningful, and the colour cast shows up directly as non-zero a*, b*.
3. **Q: Why work on a resized copy?** A: Measurements like sharpness depend on image size. A fixed working size makes images comparable and keeps runtime predictable. The original is still used for the resolution rule.
4. **Q: How do you make results reproducible?** A: One seed in the config seeds Python, NumPy and PyTorch. Library versions are pinned in `requirements.txt` and written into every results file. One script, `run_all.py`, regenerates everything.
5. **Q: Why are thresholds in YAML profiles and not in the code?** A: Different marketplaces, and different image slots, have different rules. With policy-as-config, one engine serves all of them, and the same image can get different verdicts under different profiles.
6. **Q: Why is text/watermark never auto-removed?** A: A watermark can mean the image was copied from someone else. Erasing it would hide a possible copyright problem, so the right action is to reject it with the text boxes as evidence.

## 10. Change log
### 2026-11-05 — Fix: fresh install failed with uv
- **What changed:** moved torch/torchvision out of `requirements.txt` into the new `requirements-torch-cpu.txt`. The install is now two commands (see How to run).
- **Why:** `.venv` had been emptied, and rebuilding it from scratch exposed the problem. `uv` only looks for a package on the first index that has it, and the PyTorch index carries an old `tqdm`.
- **Files touched:** `requirements.txt`, `requirements-torch-cpu.txt`, `README.md`, `docs/GUIDE.md`.
- **How to verify:** delete `.venv`, run the two install commands, then `pytest -q` → 17 passed.

### 2026-11-04 — Phase 0: project scaffold
- **What changed:** created the repo layout, `.venv` (Python 3.12), pinned `requirements.txt` + `pyproject.toml`, config files (`default.yaml`, `defects.yaml`, 3 illustrative profiles), `config.py`, `io.py`, `versions.py`, `cli.py`, `scripts/update_results_snapshot.py`, `scripts/run_all.py` (stub), tests, `CLAUDE.md`, this guide, `README.md`, `docs/DATASET.md`, and `docs/figures/pipeline.mmd`.
- **Why:** Phase 0 of PROJECT_BRIEF.md.
- **How to verify:** `pytest -q` passes; `python -m shelfready --help` prints the commands.
