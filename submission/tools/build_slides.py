"""Build the presentation deck: submission/build/slides.pptx (16:9, python-pptx).

Every result number comes from submission/build/facts.json through F(key, spec); identity through facts['id.*'].
Run:  python submission/tools/build_slides.py
Then: powershell -NoProfile -ExecutionPolicy Bypass -File submission/tools/pptx_to_pdf.ps1 <abs pptx> <abs pdf>
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT, SUB, BUILD = common.ROOT, common.SUB, common.BUILD
ASSETS = BUILD / "slide_assets"
FIG = ROOT / "reports" / "figures"
FACTS = common.load_facts()

FONT = "Calibri"
ACCENT = RGBColor(0x2A, 0x78, 0xD6)
INK = RGBColor(0x0B, 0x0B, 0x0B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xEE, 0xF4, 0xFC)   # light tint of the accent, for tiles and table bands
LINE = RGBColor(0xD9, 0xD8, 0xD3)
SW, SH = 13.333, 7.5
MX = 0.6                            # side margin (in)


def F(key: str, spec: str | None = None) -> str:
    """A fact, formatted. Raises KeyError on an unknown key."""
    return common.fmt(FACTS[key], spec)


# ------------------------------------------------------------------ drawing helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
BLANK = prs.slide_layouts[6]
FOOTER = f"ShelfReady · {FACTS['id.name']} · {FACTS['id.roll']}"


def text(slide, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullet=False, space=6):
    """paras: str or list of str / (str, dict) with per-paragraph overrides (size, color, bold)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        s, o = (p, {}) if isinstance(p, str) else p
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.space_after = Pt(o.get("space", space))
        run = par.add_run()
        run.text = ("•  " + s) if (bullet and o.get("bullet", True)) else s
        f = run.font
        f.name, f.size, f.bold = FONT, Pt(o.get("size", size)), o.get("bold", bold)
        f.color.rgb = o.get("color", color)
    return tb


def rect(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def picture(slide, path: Path, x, y, w, h, align="center"):
    """Fit the image inside the box (x, y, w, h) keeping its aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def table(slide, x, y, col_w, rows, size=15, row_h=0.42):
    """rows[0] is the header. Real pptx table, restyled (accent header, light bands)."""
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    t = shape.table
    for j, w in enumerate(col_w):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = ACCENT if i == 0 else (TINT if i % 2 == 0 else WHITE)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            tf = c.text_frame
            tf.word_wrap = True
            par = tf.paragraphs[0]
            par.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = par.add_run()
            run.text = str(val)
            f = run.font
            f.name, f.size = FONT, Pt(size)
            f.bold = i == 0
            f.color.rgb = WHITE if i == 0 else INK
    return shape


def new_slide(title: str, notes: str):
    s = prs.slides.add_slide(BLANK)
    n = len(prs.slides)
    rect(s, 0, 0, SW, 0.12, fill=ACCENT)                                   # thin accent bar
    text(s, MX, 0.32, SW - 2 * MX, 0.8, title, size=30, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, MX, 6.98, SW - 2 * MX, 0.012, fill=LINE)
    text(s, MX, 7.02, 8, 0.36, FOOTER, size=12, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
    text(s, SW - MX - 1.5, 7.02, 1.5, 0.36, str(n), size=12, color=INK2, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(slide, s: str, y=6.3, x=MX, w=SW - 2 * MX, size=18):
    rect(slide, x, y + 0.06, 0.07, 0.5, fill=ACCENT)
    text(slide, x + 0.2, y, w - 0.2, 0.62, s, size=size, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def crop(src: Path, box, name: str) -> Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / name
    with Image.open(src) as im:
        im.convert("RGB").crop(box).save(out)
    return out


def stack(paths, name: str, gap=14) -> Path:
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    h = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.height + gap
    ASSETS.mkdir(parents=True, exist_ok=True)
    out.save(ASSETS / name)
    return ASSETS / name


# ------------------------------------------------------------------ numbers used more than once
m = "decision.methods."
E2E = "restoration.end_to_end."
cells = [v for k, v in FACTS.items()
         if k.startswith("dataset_stats.per_defect_severity_split.") and ".test.sev" in k]
CELL_MIN, CELL_MAX = min(cells), max(cells)
N_SYN = F("derived.synthetic_total")
N_SRC = F("derived.sources_total")
N_REAL = F("dataset_stats.finegrain.unique_images")
IOU_SYN = F("gap.segmentation_iou_hybrid.synthetic_composites", ".2f")
IOU_REAL = F("gap.segmentation_iou_hybrid.real_finegrain", ".2f")
FIX_RATE = F(E2E + "fix_success_rate", "pct1")
FIX_N = f"{F('derived.fix_passed')} of {F('derived.fix_attempted')}"
PSNR_B, PSNR_A = F(E2E + "psnr_degraded_mean", ".1f"), F(E2E + "psnr_fixed_mean", ".1f")
DISCLAIMER = (f"The company named in {FACTS['id.project_code']} is an industry reference only: no sponsorship, "
              "no company data. Marketplace profiles are illustrative, modelled on public seller guidelines, "
              "not official rules. Individual project with AI pair-programming assistance (Claude Code); "
              "all results are produced by the repository's scripts.")

# ================================================================== 1 Title
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, 0.12, fill=ACCENT)
rect(s, MX, 1.55, 0.09, 1.75, fill=ACCENT)
text(s, MX + 0.3, 1.4, 11.5, 1.0, "ShelfReady", size=54, bold=True, anchor=MSO_ANCHOR.MIDDLE)
text(s, MX + 0.3, 2.4, 11.5, 1.0,
     "An automated e-commerce product-photo quality and compliance inspector", size=28, color=INK2)
text(s, MX + 0.3, 3.85, 11.5, 1.7, [
    (FACTS["id.name"], {"size": 24, "bold": True}),
    (f"Roll No {FACTS['id.roll']}", {"size": 20}),
    (f"{FACTS['id.institute']}, {FACTS['id.location']}", {"size": 20}),
    (f"{FACTS['id.course']} · Project code {FACTS['id.project_code']}", {"size": 18, "color": INK2}),
], space=4)
text(s, MX + 0.3, 5.85, 11.6, 0.95, DISCLAIMER, size=14, color=INK2)
rect(s, MX, 6.98, SW - 2 * MX, 0.012, fill=LINE)
text(s, MX, 7.02, 8, 0.36, FOOTER, size=12, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
text(s, SW - MX - 1.5, 7.02, 1.5, 0.36, "1", size=12, color=INK2, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    f"Good morning. I am {FACTS['id.name']}, roll number {FACTS['id.roll']}. My project is ShelfReady, an automated "
    "inspector for e-commerce product photos. It checks a photo against a marketplace's image rules, explains every "
    "problem it finds, repairs what can be repaired and then checks the result again. One note before I start: the "
    "company named in the project code is an industry reference only, with no sponsorship and no company data. "
    "The marketplace profiles are illustrative. This is an individual project, built with AI pair-programming "
    "assistance, and every number I show is produced by the scripts in the repository.")

# ================================================================== 2 Problem
s = new_slide("Problem: seller photos break listing rules", (
    "Marketplaces publish rules for the main product photo: a white background, the product filling most of the "
    "frame, no added text, no border, and enough sharpness and resolution. Sellers often upload phone photos that "
    "break these rules. Here are three inputs from my sample set: a coloured background, a product that is too "
    "small in the frame, and a promotional text overlay. Checking each upload by hand is slow and inconsistent. "
    "A useful automatic checker must say which rule is broken, where in the image, and whether the photo can be "
    "repaired or must be taken again."))
names = [("coloured_bg.jpg", "Coloured background"), ("small_product.jpg", "Product too small in the frame"),
         ("text.jpg", "Promotional text overlay")]
iw, gap, x0 = 3.0, 0.3, MX
for i, (fn, cap) in enumerate(names):
    x = x0 + i * (iw + gap)
    rect(s, x - 0.02, 1.43, iw + 0.04, iw + 0.04, fill=WHITE, line=LINE)
    picture(s, ROOT / "data" / "samples" / fn, x, 1.45, iw, iw)
    text(s, x, 4.52, iw, 0.4, cap, size=16, color=INK2, align=PP_ALIGN.CENTER)
text(s, 10.75, 1.4, 2.1, 3.6, [
    ("A checker must answer", {"bold": True, "size": 19, "bullet": False}),
    "Which rule is broken?", "Where in the image?", "Fix it, or reject it?"], size=18, bullet=True, space=10)
text(s, MX, 5.1, SW - 2 * MX, 1.1, [
    "Main-image rules: white background, product fills the frame, no text, no border, sharp, large enough.",
    "Manual review is slow and inconsistent; a rejection without a reason does not help the seller."],
    size=18, bullet=True)
takeaway(s, "Goal: an inspector that decides PASS, AUTO_FIX or REJECT and shows the reason.")

# ================================================================== 3 State of the art and gap
s = new_slide("State of the art and the gap", (
    "Existing image quality assessment, for example BRISQUE, gives one score for the whole image. That has two "
    "problems here. First, a score cannot say which listing rule is broken or where. Second, whole-image statistics "
    "mix the product with the background: a white product on a white background looks low in contrast, and a "
    "dark product looks under-exposed. My idea is simple: segment the product first, then measure each property on "
    "the region where it matters. The figure shows one sample: the input, the product mask, the three regions "
    "(product, edge band and background) and the evidence map for the background rule."))
text(s, MX, 1.3, SW - 2 * MX, 1.75, [
    "Whole-image quality scores (no-reference IQA such as BRISQUE) give one number per image.",
    "One number cannot say which rule is broken, or where.",
    "Global statistics mix product and background, so the product's own colour biases them.",
    ("Idea: segment first, then measure on product, edge band and background.", {"bold": True, "color": ACCENT}),
], size=19, bullet=True, space=5)
picture(s, BUILD / "fig_regions.png", MX, 3.2, SW - 2 * MX, 3.05)
takeaway(s, "The gap: quality scores are not rule-level, located, or product-aware.")

# ================================================================== 4 USPs
s = new_slide("The four USPs", (
    "These are the four unique selling points, and I use the same names throughout the report. One, product-aware "
    "measurement: every check is measured on the product, the background or the edge band, not on the whole image. "
    "Two, evidence for every flag: each violation comes with a map that shows where it is. Three, inspect, fix, "
    "re-verify: a repaired image is accepted only if it passes a full second inspection. Four, policy as config: "
    "the marketplace rules live in a YAML profile, so the same image can get different verdicts under different "
    "profiles without changing code."))
usps = [("1", "Product-aware measurement",
         "Each check is measured on the region where it matters: product, edge band or background."),
        ("2", "Evidence for every flag",
         "Every violation has a rule ID, a measured value and an evidence map that shows where."),
        ("3", "Inspect → fix → re-verify",
         "Classical DIP fixes in a fixed order; AUTO_FIXED only if the full re-inspection passes."),
        ("4", "Policy as config",
         "Marketplace rules are a YAML profile: thresholds and fixable severities change without code.")]
cw, ch = 5.9, 2.25
for i, (num, name, desc) in enumerate(usps):
    x = MX + (i % 2) * (cw + 0.33)
    y = 1.4 + (i // 2) * (ch + 0.3)
    rect(s, x, y, cw, ch, fill=TINT)
    rect(s, x, y, 0.09, ch, fill=ACCENT)
    text(s, x + 0.3, y + 0.2, 0.8, 0.9, num, size=44, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.1, y + 0.22, cw - 1.3, 0.6, name, size=24, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.1, y + 0.92, cw - 1.35, 1.2, desc, size=18, color=INK2)
takeaway(s, "Together: a verdict the seller can understand, check and act on.", y=6.32)

# ================================================================== 5 Pipeline
s = new_slide("Pipeline: segment, measure, decide, fix, re-verify", (
    "This is the full pipeline. The image is resized to a working size of at most 1024 pixels and converted to "
    "Lab, HSV and grey. Stage two segments the product. Stage three measures 75 features on the product, the "
    "background and the edge band, covering eleven checks, D01 to D11. Stage four decides a severity for each "
    "defect and the profile turns that into PASS, AUTO_FIX or REJECT. An AUTO_FIX image goes through classical "
    "fixes in a fixed order and then returns to stage two for a complete re-inspection. Only if it passes is it "
    "marked AUTO_FIXED; otherwise it is rejected. Every path ends in a report card."))
picture(s, BUILD / "fig_flowchart.png", MX, 1.35, SW - 2 * MX, 4.8)
takeaway(s, "A fixed image is never trusted: it must pass the same inspection again.")

# ================================================================== 6 Dataset
defect_crop = crop(FIG / "defect_examples.png", (0, 928, 880, 1608), "defects_d05_d07.png")
s = new_slide("Dataset: clean references and controlled defects", (
    f"The clean images come from the Amazon Berkeley Objects dataset, licence CC BY 4.0. From "
    f"{F('dataset_stats.curation.candidates_checked')} candidates, curation kept {N_SRC} clean product images. "
    f"Each one gives six variants, so there are {N_SYN} synthetic images with ten defect types at three "
    "severities. The split is by source product, so no product appears in two splits. The figure shows three of "
    f"the defects at severity one to three. For real photos I use {N_REAL} images from the finegrain dataset, "
    "licence MIT, with human-made masks. They are used for segmentation tests only, because their defect labels "
    "are not done yet. JPEG artefacts, D11, are generated and evaluated separately."))
table(s, MX, 1.45, [2.6, 1.25, 1.25, 1.25], [
    ["Split (by source product)", "Train", "Val", "Test"],
    ["Source products"] + [F(f"dataset_stats.sources_per_split.{k}") for k in ("train", "val", "test")],
    ["Synthetic images"] + [F(f"dataset_stats.synthetic_images_per_split.{k}") for k in ("train", "val", "test")],
    ["of which clean"] + [F(f"dataset_stats.clean_variants_per_split.{k}") for k in ("train", "val", "test")],
], size=16, row_h=0.45)
text(s, MX, 3.5, 6.4, 2.7, [
    f"{N_SRC} clean references curated from Amazon Berkeley Objects (CC BY 4.0).",
    f"{N_SYN} synthetic images: 10 defects × 3 severities, known labels.",
    f"Real photos: {N_REAL} finegrain images (MIT) with {F('dataset_stats.finegrain.masks')} human masks.",
    "Real photos have masks but no defect labels yet.",
], size=18, bullet=True, space=8)
picture(s, defect_crop, 7.35, 1.35, 5.4, 4.85)
takeaway(s, "Synthetic defects give exact labels and a clean reference for every image.")

# ================================================================== 7 Segmentation
seg = "segmentation.test."
hyb = "segmentation.hybrid.test."
s = new_slide("Segmentation (C2): classical, GrabCut, U²-Net, hybrid", (
    "I compare three segmenters. S1 is classical: the Delta-E colour distance from the border colour with a "
    "threshold of 5, then morphology and Canny edge refinement. S2 is GrabCut. S3 is the small U-squared-Net "
    "saliency network. The hybrid uses the S1 mask when S1 and S3 agree with an IoU of at least "
    f"{F('segmenter_choice.tau')}, and otherwise the S3 mask. That agreement is also the mask confidence. "
    f"On synthetic composite backgrounds the hybrid reaches an IoU of {IOU_SYN}. On the real finegrain photos it "
    f"drops to {IOU_REAL}, because cluttered scenes contain several salient objects. I report this drop openly; "
    "it is the main limitation of the system."))
picture(s, FIG / "seg_steps.png", MX, 1.3, 8.9, 3.35, align="left")
text(s, 9.75, 1.4, 3.0, 3.2, [
    "S1: ΔE from border colour > 5, morphology, Canny refinement.",
    "S2: GrabCut.",
    "S3: U²-Net (small model).",
    f"Hybrid: S1 if IoU(S1, S3) ≥ {F('segmenter_choice.tau')}, else S3.",
], size=16, bullet=True, space=7)
rows = [["Method (test, mean IoU)", "Synthetic composites", "Real photos"]]
for lab, k in (("S1 classical", "S1"), ("S2 GrabCut", "S2"), ("S3 U²-Net", "S3")):
    rows.append([lab, F(f"{seg}composites.{k}.iou_mean", ".3f"), F(f"{seg}finegrain.{k}.iou_mean", ".3f")])
rows.append(["Hybrid (deployed)", F(hyb + "composites.iou_mean", ".3f"), F(hyb + "finegrain.iou_mean", ".3f")])
table(s, MX, 4.8, [3.0, 2.3, 1.9], rows, size=15, row_h=0.4)
takeaway(s, f"Hybrid IoU: {IOU_SYN} on composites, {IOU_REAL} on real photos. Agreement is the confidence.",
         y=5.35, x=8.1, w=4.65, size=17)

# ================================================================== 8 Product-aware measurement
s = new_slide("Product-aware measurement (C1)", (
    "This slide tests the first USP. The figure compares each measurement taken on the whole image with the same "
    "measurement taken on the right region. Contrast, colour cast and background whiteness gain the most. The "
    "effect carries through to the decision. With hand-set rules, macro-F1 rises from "
    f"{F(m + 'B0.macro_f1', '.3f')} with global features to {F(m + 'B1.macro_f1', '.3f')} with product-aware "
    f"features. With the gradient-boosted model it rises from {F(m + 'M1g.macro_f1', '.3f')} to "
    f"{F(m + 'M1a.macro_f1', '.3f')}. Not every check improves: exposure and text stay close to chance in both "
    "versions, and I come back to that under limitations."))
picture(s, FIG / "measure_validation.png", MX, 1.3, 7.6, 4.9, align="left")
table(s, 8.45, 1.45, [2.3, 1.0, 1.0], [
    ["Macro-F1 (test)", "Global", "Aware"],
    ["Rules (B0 → B1)", F(m + "B0.macro_f1", ".3f"), F(m + "B1.macro_f1", ".3f")],
    ["GBM (M1g → M1a)", F(m + "M1g.macro_f1", ".3f"), F(m + "M1a.macro_f1", ".3f")],
], size=16, row_h=0.48)
text(s, 8.45, 3.15, 4.3, 3.0, [
    f"Rules gain {F('derived.c1_rules_f1_gain', '+.3f')} macro-F1; GBM gains {F('derived.c1_gbm_f1_gain', '+.3f')}.",
    "Largest gains: contrast, colour cast, background.",
    "Noise and colour cast are read on the background; blur on the edge band.",
    "Exposure and text gain little.",
], size=17, bullet=True, space=8)
takeaway(s, "Measuring on the right region improves both the rules and the learned model.")

# ================================================================== 9 Decision
s = new_slide("Decision (C3): rules vs learned models", (
    "Five methods are compared on the 360 synthetic test images. B0 and B1 are hand-set rules. M1 is a LightGBM "
    f"model on the DIP features; it reaches a macro-F1 of {F(m + 'M1.macro_f1', '.3f')}, a defect recall of "
    f"{F(m + 'M1.defect_recall', 'pct1')} and a false-reject rate of {F(m + 'M1.false_reject_rate', 'pct1')}. "
    "M2 uses frozen CNN embeddings; its scores are poorly calibrated, so at an operating point that keeps false "
    "rejects low it flags nothing, although its AUC shows it ranks defects better than chance. M3 is the fusion "
    f"of both and scores {F(m + 'M3.macro_f1', '.3f')}. M3 is deployed because the selection rule, best "
    "validation macro-F1, was fixed before looking at the test set. On test, M1 and M3 are practically tied."))
rows = [["Method", "Macro-F1", "Defect recall", "False reject", "Macro-AUC"]]
for lab, k in (("B0 rules, global", "B0"), ("B1 rules, product-aware", "B1"), ("M1 GBM on DIP features", "M1"),
               ("M2 CNN embeddings", "M2"), ("M3 fusion (deployed)", "M3")):
    rows.append([lab, F(f"{m}{k}.macro_f1", ".3f"), F(f"{m}{k}.defect_recall", "pct1"),
                 F(f"{m}{k}.false_reject_rate", "pct1"), F(f"{m}{k}.macro_auc", ".3f")])
table(s, MX, 1.5, [2.75, 1.05, 1.1, 1.05, 1.1], rows, size=14, row_h=0.47)
text(s, MX, 4.55, 7.05, 1.7, [
    f"Synthetic test set, n = {F('decision.n.test')}; thresholds chosen on validation.",
    "M2 flags nothing at its operating point (poorly calibrated scores).",
    "M3 deployed: best validation macro-F1, a rule fixed before test.",
], size=17, bullet=True, space=6)
picture(s, FIG / "decision_curves.png", 7.95, 1.4, 4.8, 4.75)
takeaway(s, "DIP features carry the decision; M1 and M3 are practically tied on test.")

# ================================================================== 10 Evidence
s = new_slide("Evidence and DIP visualisation: the four USPs on real outputs", (
    "This figure is made from actual outputs of the inspector. Top left, USP one: the region map with product, "
    "edge band and background. Top right, USP two: four inputs and their evidence maps, for the background rule, "
    "the framing rule, the border rule and the noise rule. Bottom left, USP three: three images before and after "
    "the fix, each one accepted only after re-inspection. Bottom right, USP four: the same image under three "
    "profiles. The coloured background is rejected by two profiles and passes the lifestyle profile; the off-white "
    "background is auto-fixed under the strict profile and passes the other two."))
picture(s, BUILD / "fig_usp.png", MX, 1.2, SW - 2 * MX, 5.1)
takeaway(s, "Every flag has a rule ID, a measured value and a map that shows where.", y=6.33)

# ================================================================== 11 Fix and re-verify
c4_crop = crop(FIG / "restoration_c4.png", (0, 40, 1680, 712), "restoration_c4_top.png")
oe = "restoration.order_experiment."
s = new_slide("Fix and re-verify (C4, C6)", (
    "Fixes are classical DIP operations, applied in a fixed order: border removal, white balance, background "
    "whitening, exposure and contrast, denoising, sharpening, reframing. The chart compares alternatives for each "
    "fix against the exact clean reference. The order matters: denoising before sharpening gives "
    f"{F(oe + 'denoise_sharpen.psnr', '.1f')} dB, the reverse order {F(oe + 'sharpen_denoise.psnr', '.1f')} dB. "
    f"End to end, {FIX_N} auto-fix attempts passed the full re-inspection, a fix success rate of {FIX_RATE}. "
    f"Mean PSNR against the clean reference rose from {PSNR_B} to {PSNR_A} dB. Text and JPEG artefacts are never "
    f"auto-fixed, and about {F(E2E + 'share_fixes_lowering_psnr', 'pct0')} of fixes lowered PSNR, which is why "
    "re-verification is needed."))
picture(s, c4_crop, MX, 1.35, 7.9, 3.3, align="left")
text(s, MX, 4.75, 7.9, 1.5, [
    "Fixed order: border → white balance → background whitening → exposure / contrast → denoise → sharpen → reframe.",
    f"Order experiment (PSNR): denoise → sharpen {F(oe + 'denoise_sharpen.psnr', '.1f')} dB; "
    f"sharpen → denoise {F(oe + 'sharpen_denoise.psnr', '.1f')} dB.",
], size=16, bullet=True, space=6)
tiles = [(FIX_RATE, f"fix success rate ({FIX_N} pass re-inspection)"),
         (f"{PSNR_B} → {PSNR_A} dB", "mean PSNR vs clean reference, before → after fix"),
         (F(E2E + "share_fixes_lowering_psnr", "pct1"), "of fixes lower PSNR: re-verification is needed")]
for i, (big, small) in enumerate(tiles):
    y = 1.4 + i * 1.62
    rect(s, 8.85, y, 3.9, 1.47, fill=TINT)
    rect(s, 8.85, y, 0.08, 1.47, fill=ACCENT)
    text(s, 9.05, y + 0.08, 3.6, 0.7, big, size=30, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.05, y + 0.78, 3.6, 0.65, small, size=14, color=INK2)
takeaway(s, "AUTO_FIXED is granted only when the second full inspection returns PASS.")

# ================================================================== 12 Dashboard
s = new_slide("Results at a glance", (
    f"Six numbers summarise the results, all on the synthetic test set of {F('decision.n.test')} images. The "
    f"macro-F1 of M1, the model on DIP features, is {F(m + 'M1.macro_f1', '.3f')}; the deployed fusion M3 has "
    f"{F(m + 'M3.macro_f1', '.3f')}. The deployed model finds {F(m + 'M3.defect_recall', 'pct1')} of defective "
    f"images and wrongly flags {F(m + 'M3.false_reject_rate', 'pct1')} of clean ones. {FIX_RATE} of auto-fix "
    f"attempts pass re-inspection, with a mean PSNR gain of {F('derived.psnr_gain_db', '.1f')} dB. The system "
    f"handles about {F('runtime.images_per_minute', '.0f')} images per minute on a laptop CPU, in a single "
    "process. Decision metrics on real photos are pending, because the holdout is not labelled yet."))
dash = [(F(m + "M1.macro_f1", ".3f"), "Macro-F1, M1 (GBM on DIP features)",
         f"deployed fusion M3: {F(m + 'M3.macro_f1', '.3f')}"),
        (F(m + "M3.defect_recall", "pct1"), "Defect recall",
         f"deployed M3; M1: {F(m + 'M1.defect_recall', 'pct1')}"),
        (F(m + "M3.false_reject_rate", "pct1"), "False-reject rate",
         f"deployed M3; M1: {F(m + 'M1.false_reject_rate', 'pct1')}"),
        (FIX_RATE, "Fix success rate", f"{FIX_N} auto-fixes pass re-inspection"),
        (f"+{F('derived.psnr_gain_db', '.1f')} dB", "PSNR gain after fix", f"{PSNR_B} → {PSNR_A} dB vs clean reference"),
        (F("runtime.images_per_minute", ".0f"), "Images per minute",
         f"CPU only, single process; {F('derived.seconds_per_image', '.1f')} s per image")]
tw, th = 3.85, 2.2
for i, (big, lab, sub) in enumerate(dash):
    x = MX + (i % 3) * (tw + 0.29)
    y = 1.4 + (i // 3) * (th + 0.25)
    rect(s, x, y, tw, th, fill=TINT)
    rect(s, x, y, tw, 0.08, fill=ACCENT)
    text(s, x + 0.2, y + 0.2, tw - 0.4, 0.95, big, size=46, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, y + 1.17, tw - 0.4, 0.45, lab, size=18, bold=True)
    text(s, x + 0.2, y + 1.6, tw - 0.4, 0.5, sub, size=14, color=INK2)
takeaway(s, f"Synthetic test set, n = {F('decision.n.test')}. Real-photo decision metrics: pending "
            "(holdout not labelled).", y=6.3)

# ================================================================== 13 Limitations
fg = FIG / "failure_gallery.png"
fails = stack([crop(fg, (0, 14, 885, 326), "fail_text.png"), crop(fg, (0, 342, 885, 654), "fail_exposure.png"),
               crop(fg, (0, 1326, 885, 1640), "fail_clutter.png")], "failures_3.png")
s = new_slide("Limitations and failure cases", (
    "These are three failure cases from the gallery. First, a text overlay that is missed, because the overlay is "
    "absorbed into the product mask; text and watermark detection is the weakest check. Second, an exposure "
    "defect that is missed: without a reference, an under-exposed light product looks like a correctly exposed "
    f"dark one. Third, a cluttered real photo, where the product is ambiguous. The hybrid IoU falls from {IOU_SYN} "
    f"on synthetic composites to {IOU_REAL} on real photos. The test cells are also small, about {CELL_MIN} to "
    f"{CELL_MAX} images per defect and severity, so per-defect numbers are uncertain. Finally, the {N_REAL} real "
    "photos have no defect labels yet, so real-photo decision metrics are pending and I do not report any."))
picture(s, fails, MX, 1.3, 5.2, 5.55, align="left")
text(s, 5.75, 1.25, 0.9, 5.6, [("1", {"space": 0})], size=20, bold=True, color=ACCENT)
text(s, 6.1, 1.3, 6.65, 4.9, [
    ("Text / watermark missed (top). ", {"bold": True, "bullet": False, "space": 1}),
    ("The weakest check: the overlay is absorbed into the product mask.", {"bullet": False}),
    ("Exposure defect missed (middle). ", {"bold": True, "bullet": False, "space": 1}),
    ("Exposure cannot be judged reliably without a reference.", {"bullet": False}),
    ("Cluttered real photo (bottom). ", {"bold": True, "bullet": False, "space": 1}),
    (f"Hybrid IoU: {IOU_SYN} synthetic → {IOU_REAL} real.", {"bullet": False}),
    ("Small test cells. ", {"bold": True, "bullet": False, "space": 1}),
    (f"About {CELL_MIN}–{CELL_MAX} test images per defect × severity.", {"bullet": False}),
    ("Real holdout not labelled. ", {"bold": True, "bullet": False, "space": 1}),
    (f"Decision metrics on the {N_REAL} real photos: pending.", {"bullet": False}),
], size=17, space=9)
s.shapes._spTree.remove(s.shapes[-2]._element)  # drop the placeholder index box
takeaway(s, "Results hold for synthetic defects on clean backgrounds; real photos are harder.",
         y=6.3, x=6.1, w=6.65, size=17)

# ================================================================== 14 Conclusion
s = new_slide("Conclusion and future work", (
    "To conclude: segmenting first and then measuring makes classical DIP measurements more useful, for the rules "
    "and for the learned model. Each flag comes with evidence, and a fix is accepted only after re-verification: "
    f"{FIX_RATE} of fixes pass. The marketplace policy is a YAML file. The whole pipeline runs on a CPU at about "
    f"{F('runtime.images_per_minute', '.0f')} images per minute. For future work, the first step is to label the "
    "real holdout and report decision metrics on it. Next are a learned text detector, a reference-based exposure "
    "check, and a promptable segmenter for cluttered photos. I can now show the live demo with the Streamlit app."))
text(s, MX, 1.35, 6.0, 0.5, "What works", size=22, bold=True, color=ACCENT)
text(s, MX, 1.9, 6.0, 3.3, [
    f"Product-aware features help: rules {F('derived.c1_rules_f1_gain', '+.3f')}, "
    f"GBM {F('derived.c1_gbm_f1_gain', '+.3f')} macro-F1.",
    "Every flag carries a rule ID, a value and an evidence map.",
    f"{FIX_RATE} of auto-fixes pass full re-inspection.",
    "Policy is a YAML profile: three profiles, no code change.",
    f"CPU only: about {F('runtime.images_per_minute', '.0f')} images per minute.",
], size=18, bullet=True, space=8)
text(s, 6.95, 1.35, 5.8, 0.5, "Future work", size=22, bold=True, color=ACCENT)
text(s, 6.95, 1.9, 5.8, 3.3, [
    f"Label the {N_REAL} real photos; report real decision metrics.",
    "Learned text detector for the text / watermark check.",
    "Exposure check with a background or grey-card reference.",
    "Promptable segmenter for cluttered real photos.",
    "Mask confidence that does not depend on S1 agreement.",
], size=18, bullet=True, space=8)
rect(s, MX, 5.3, SW - 2 * MX, 0.85, fill=TINT)
rect(s, MX, 5.3, 0.09, 0.85, fill=ACCENT)
text(s, MX + 0.3, 5.3, SW - 2 * MX - 0.4, 0.85,
     "Demo:  streamlit run app/streamlit_app.py   (offline, CPU; inspect → compare profiles → batch)",
     size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE)
text(s, MX, 6.2, SW - 2 * MX, 0.72, DISCLAIMER, size=14, color=INK2)

# ================================================================== 15 Backup: D11 JPEG
jq = "jpeg_check.detectors.dct_quality.test."
jb = "jpeg_check.detectors.blockiness.test."
s = new_slide("Backup: D11 JPEG artefacts, a frequency-domain check", (
    "This backup slide covers the eleventh check, JPEG artefacts. JPEG quantises the DCT coefficients of each 8 by "
    "8 block, and the quantisation step stays visible in the coefficient histogram. The detector estimates that "
    f"step and turns it into an estimated JPEG quality. On the test set it reaches a recall of {F(jq + 'recall', 'pct1')} "
    f"with a false-flag rate of {F(jq + 'false_flag_rate', 'pct1')}; the blockiness baseline reaches a recall of "
    f"{F(jb + 'recall', 'pct1')}. D11 is a calibrated rule outside the trained model and is measured on the original "
    "upload. Deblocking is implemented and evaluated, but the profiles never auto-fix JPEG artefacts: such an "
    "image is rejected, because the lost detail cannot be restored."))
picture(s, FIG / "jpeg_detectors.png", MX, 1.3, SW - 2 * MX, 3.6)
text(s, MX, 5.0, SW - 2 * MX, 1.3, [
    f"DCT quality estimate (8 × 8 blocks): recall {F(jq + 'recall', 'pct1')}, false-flag rate "
    f"{F(jq + 'false_flag_rate', 'pct1')} (test, n = {F(jq + 'n')}).",
    f"Blockiness baseline: recall {F(jb + 'recall', 'pct1')}.",
    "Deblocking is implemented and evaluated, but the profiles never auto-fix JPEG artefacts.",
], size=17, bullet=True, space=5)
takeaway(s, "The DCT coefficients remember the quantisation step: reject, do not deblock.")

out = BUILD / "slides.pptx"
prs.save(out)
print(f"{len(prs.slides)} slides -> {out}")
