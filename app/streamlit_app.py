"""ShelfReady demo — run with:  streamlit run app/streamlit_app.py

Thin wrapper: every computation calls code in src/shelfready.
Pages:
  Seller upload         the real-world use case: a seller uploads photos before listing
  Pipeline walkthrough  one image through all 8 DIP stages, every intermediate image visible
  Compare profiles      the same image under the three marketplace profiles (policy as config)
  Results dashboard     headline numbers and figures from results/*.json
  Label real holdout    hand-labelling tool for the real photos
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shelfready.colorspace import rgb_to_lab  # noqa: E402
from shelfready.config import list_profiles, load_profile  # noqa: E402
from shelfready.decide.verdict import CODES, NAMES  # noqa: E402
from shelfready.evidence.maps import all_evidence  # noqa: E402
from shelfready.fix.pipeline import inspect_fix_verify  # noqa: E402
from shelfready.inspect import RULE_INFO, jpeg_rule, load_bundle  # noqa: E402
from shelfready.measure.noise import IMMERKAER  # noqa: E402
from shelfready.measure.regions import make_regions  # noqa: E402
from shelfready.report.report_card import build_card  # noqa: E402
from shelfready.segment.classical import segment_classical  # noqa: E402
from shelfready.segment.learned import saliency, segment_learned  # noqa: E402
from shelfready.segment.postprocess import iou  # noqa: E402
from shelfready.segment.select import hybrid_settings  # noqa: E402

st.set_page_config(page_title="ShelfReady", layout="wide")
COLOUR = {"PASS": "green", "AUTO_FIXED": "blue", "AUTO_FIX": "blue", "REJECT": "red"}
PLAIN = {"PASS": "Ready to list", "AUTO_FIXED": "Fixed automatically — ready to list", "REJECT": "Needs a new photo",
         "AUTO_FIX": "Fixable"}
SAMPLES = sorted((ROOT / "data" / "samples").glob("*.jpg"))
ALL_CODES = CODES + ["D11"]
# Product-aware measure ↔ its whole-image counterpart (the C1 comparison), where one exists
GLOBAL_TWIN = {"sharp_lapvar_edge": "sharp_lapvar_global", "noise_sigma_bg": "noise_sigma_global",
               "exp_meanL_product": "exp_meanL_global", "con_p5_95_product": "con_p5_95_global",
               "cast_chroma_bg": "cast_chroma_global", "bg_white_frac_bg": "bg_white_frac_global",
               "frame_fill_product": "frame_fill_global", "text_stroke_bg": "text_stroke_global"}
REGION_OF = {"D01": "edge band", "D02": "background", "D03": "product", "D04": "product", "D05": "background",
             "D06": "background", "D07": "mask (bounding box)", "D08": "original image", "D09": "background + product",
             "D10": "image edges", "D11": "original image (8×8 grid)"}
FIX_CONCEPT = {
    "deblock": "smoothing across 8×8 JPEG block edges",
    "border_removal": "paint the detected border band white",
    "white_balance": "white balance: per-channel gains so the background becomes neutral white",
    "background_whitening": "erode the mask, feather it (Gaussian), composite the product onto pure white",
    "gamma_exposure": "gamma (power-law) correction on the product towards the clean-catalogue tone targets",
    "contrast_stretch": "linear contrast stretch of the product's L* around its mean",
    "denoise_median": "median filter: removes salt-and-pepper impulses",
    "denoise_nlm": "non-local means: averages similar patches, keeps edges",
    "unsharp_mask": "unsharp masking: image + amount × (image − blurred image)",
    "reframe": "crop to the product box, rescale to 90% fill, centre on a white square",
    "upscale": "Lanczos interpolation to the minimum resolution",
}


def decode(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def png_bytes(rgb: np.ndarray) -> bytes:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    return cv2.imencode(".png", img)[1].tobytes()


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min()) / max(float(np.ptp(x)), 1e-6)


@st.cache_data(show_spinner="Inspecting…")
def run(data: bytes, profile_name: str, fix: bool, name: str = "upload") -> dict:
    """Cached inspection so switching pages and tabs does not recompute."""
    import time
    rgb = decode(data)
    prof = load_profile(profile_name)
    t0 = time.perf_counter()
    res = inspect_fix_verify(rgb, prof, do_fix=fix, trace=True)
    ms = (time.perf_counter() - t0) * 1e3
    f, s = res["first"], res["second"]
    ev = all_evidence(f.wi, f.mask, f.features, f.artefacts, prof["background"].get("white_delta_e_max") or 3.0)
    return {"rgb": f.wi.rgb, "orig_shape": f.wi.original.shape, "mask": f.mask, "evidence": ev,
            "verdict": f.verdict, "violations": f.violations, "scores": f.scores, "severities": f.severities,
            "flags": f.flags, "features": f.features, "timings": f.artefacts["timings_ms"], "ms": ms,
            "final": res["final_verdict"], "fixed": res["fixed_rgb"], "fixes": res["fixes_applied"],
            "trace": res["fix_trace"], "second_violations": s.violations if s else None,
            "second_features": s.features if s else None, "card": build_card(res, name, prof, ms)}


def verdict_badge(v: str, plain: bool = False) -> None:
    st.markdown(f"### :{COLOUR.get(v, 'gray')}[{PLAIN[v] if plain else v}]")


def pick_image(key: str, default: str | None = None) -> tuple[bytes | None, str]:
    """Upload or choose a demo sample. Returns (bytes, name)."""
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"], key=f"{key}_up")
    names = [p.name for p in SAMPLES]
    idx = names.index(default) + 1 if default in names else 0
    pick = c2.selectbox("…or use a demo photo", ["—"] + names, index=idx, key=f"{key}_pick")
    if up:
        return up.getvalue(), Path(up.name).stem
    if pick != "—":
        return (ROOT / "data" / "samples" / pick).read_bytes(), Path(pick).stem
    return None, ""


def region_overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    reg = make_regions(mask)
    base = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
    out = base.copy()
    for region, colour in ((reg.background, (27, 175, 122)), (reg.product, (42, 120, 214)), (reg.edge_band, (235, 104, 52))):
        out[region] = 0.45 * base[region] + 0.55 * np.array(colour, np.float32)
    return out.clip(0, 255).astype(np.uint8)


page = st.sidebar.radio("Page", ["Seller upload", "Pipeline walkthrough", "Compare profiles", "Results dashboard",
                                 "Label real holdout"])
st.sidebar.caption("Profiles are illustrative, modelled on publicly available seller guidelines — "
                   "not official rules of any marketplace. Company names in HSR-AIML-056 are industry references only.")

# ------------------------------------------------------------------ Seller upload (real-world use case)
if page == "Seller upload":
    st.title("ShelfReady — check my product photos before listing")
    st.write("**The situation:** a seller is about to list products on a marketplace. The marketplace requires a pure "
             "white background, the product filling the frame, sharp focus, correct colour and no text or borders. "
             "ShelfReady checks every photo, repairs what it safely can, proves the repair by inspecting again, and "
             "tells the seller in plain words what to re-shoot.")
    c1, c2 = st.columns([3, 1])
    ups = c1.file_uploader("Upload your product photos (or a .zip)", type=["jpg", "jpeg", "png", "webp", "zip"],
                           accept_multiple_files=True)
    profile_name = c2.selectbox("Marketplace profile", list_profiles(), index=list_profiles().index("strict_white_bg"))
    use_demo = c2.toggle(f"Use the {len(SAMPLES)} demo photos", value=not ups)
    files: list[tuple[str, bytes]] = []
    for u in ups or []:
        if u.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(u.getvalue())) as z:
                files += [(Path(n).name, z.read(n)) for n in z.namelist()
                          if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        else:
            files.append((u.name, u.getvalue()))
    if not files and use_demo:
        files = [(p.name, p.read_bytes()) for p in SAMPLES]
    if not files:
        st.info("Upload photos, or switch on the demo photos.")
        st.stop()

    results, bar = [], st.progress(0.0, text="Inspecting…")
    for i, (n, data) in enumerate(files):
        results.append((n, data, run(data, profile_name, True, Path(n).stem)))
        bar.progress((i + 1) / len(files), text=f"Inspected {i + 1} of {len(files)}")
    bar.empty()

    finals = [r["final"] for _, _, r in results]
    m = st.columns(4)
    m[0].metric("Photos checked", len(results))
    m[1].metric("Ready to list as uploaded", finals.count("PASS"))
    m[2].metric("Fixed automatically", finals.count("AUTO_FIXED"))
    m[3].metric("Need a new photo", finals.count("REJECT"))
    secs = sum(r["ms"] for _, _, r in results) / 1000
    st.caption(f"Inspection, fixing and re-inspection took {secs:.0f} s in total on this CPU "
               f"({secs / len(results):.1f} s per photo).")

    # downloads: listing-ready images + summary
    rows, zbuf = [], io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data, r in results:
            rows.append({"image": n, "result": PLAIN[r["final"]], "verdict": r["final"],
                         "problems found": "; ".join(v["defect"] for v in r["violations"]) or "none",
                         "rule ids": "|".join(v["rule_id"] for v in r["violations"]),
                         "fixes applied": "|".join(r["fixes"]),
                         "what to do": " ".join(v["seller_message"] for v in (
                             r["second_violations"] if r["final"] == "REJECT" and r["second_violations"]
                             else r["violations"] if r["final"] == "REJECT" else []))})
            if r["final"] == "PASS":
                z.writestr(f"listing_ready/{n}", data)
            elif r["final"] == "AUTO_FIXED":
                z.writestr(f"listing_ready/{Path(n).stem}_fixed.png", png_bytes(r["fixed"]))
        summary = pd.DataFrame(rows)
        z.writestr("summary.csv", summary.to_csv(index=False))
    d1, d2 = st.columns(2)
    d1.download_button("Download listing-ready images (.zip)", zbuf.getvalue(), "shelfready_listing_ready.zip",
                       "application/zip")
    d2.download_button("Download summary.csv", summary.to_csv(index=False).encode(), "summary.csv", "text/csv")

    st.divider()
    order = {"REJECT": 0, "AUTO_FIXED": 1, "PASS": 2}
    for n, data, r in sorted(results, key=lambda t: order[t[2]["final"]]):
        a, b, c = st.columns([1, 1, 2])
        a.image(r["rgb"], caption=f"uploaded: {n}")
        if r["fixed"] is not None:
            b.image(r["fixed"], caption="after auto-fix" + ("" if r["final"] == "AUTO_FIXED" else " (did not pass re-inspection)"))
        elif r["violations"]:
            key = r["violations"][0]["evidence"].split("/")[-1].removesuffix(".png")
            b.image(r["evidence"][key], caption=f"evidence: {r['violations'][0]['rule_id']}")
        with c:
            verdict_badge(r["final"], plain=True)
            if not r["violations"]:
                st.write("No rule is broken under this profile.")
            for v in r["violations"]:
                st.write(f"**{v['rule_id']} · {v['defect'].replace('_', ' ').title()}** (severity {v['severity']}): "
                         f"{v['seller_message']}")
            if r["fixes"]:
                st.write("Fixes applied: " + ", ".join(x.replace("_", " ") for x in r["fixes"]))
            if r["final"] == "AUTO_FIXED":
                st.write("Re-inspection of the fixed image: **passes**.")
            elif r["second_violations"]:
                st.write("Re-inspection of the fixed image still finds: "
                         + ", ".join(v["rule_id"] for v in r["second_violations"]) + ", so it is not shipped.")
            with st.expander("Evidence images"):
                ev_cols = st.columns(4)
                shown = [v["evidence"].split("/")[-1].removesuffix(".png") for v in r["violations"]] or ["framing", "background"]
                for k, e in enumerate(dict.fromkeys(shown)):
                    ev_cols[k % 4].image(r["evidence"][e], caption=e)
        st.divider()

# ------------------------------------------------------------------ Pipeline walkthrough
elif page == "Pipeline walkthrough":
    st.title("ShelfReady — one image through the whole DIP pipeline")
    data, name = pick_image("walk", default="offwhite_bg.jpg")
    c1, c2 = st.columns(2)
    profile_name = c1.selectbox("Marketplace profile", list_profiles(), index=list_profiles().index("strict_white_bg"))
    fix = c2.checkbox("Auto-fix and re-verify", value=True)
    if data is None:
        st.info("Upload an image or choose a demo photo.")
        st.stop()
    r = run(data, profile_name, fix, name)
    rgb, mask, F = r["rgb"], r["mask"], r["features"]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab = rgb_to_lab(rgb)
    bundle = load_bundle()
    prof = load_profile(profile_name)

    t = r["timings"]
    st.caption(f"Stage times on this CPU: segment {t['segment']:.0f} ms · measure {t['measure']:.0f} ms · "
               f"decide {t['decide']:.0f} ms · whole inspect → fix → re-verify {r['ms']:.0f} ms")
    tabs = st.tabs(["1 · Preprocess", "2 · Segment", "3 · Regions", "4 · Measure", "5 · Decide", "6 · Fix",
                    "7 · Re-verify", "8 · Report card"])

    with tabs[0]:
        st.subheader("Stage 1 — Preprocess: working copy and colour spaces")
        st.write("**DIP concepts:** *area interpolation* for downscaling (averages source pixels, so no aliasing); "
                 "*colour-space conversion*. Lab separates lightness (L\\*) from colour (a\\*, b\\*), and Euclidean "
                 "distance in Lab (ΔE) matches perceived colour difference. HSV gives saturation; grayscale is used for "
                 "sharpness, noise and text.")
        cols = st.columns(6)
        cols[0].image(rgb, caption=f"working copy {rgb.shape[1]}×{rgb.shape[0]} px "
                                   f"(original {r['orig_shape'][1]}×{r['orig_shape'][0]})")
        cols[1].image(norm(lab[..., 0]), caption="L* lightness", clamp=True)
        cols[2].image(norm(lab[..., 1]), caption="a* green ↔ red", clamp=True)
        cols[3].image(norm(lab[..., 2]), caption="b* blue ↔ yellow", clamp=True)
        cols[4].image(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], caption="HSV saturation")
        cols[5].image(gray, caption="grayscale")
        hist = np.histogram(lab[..., 0], bins=50, range=(0, 100))[0]
        st.write("**Histogram of L\\*** (whole image). The tall bar at the right is the white canvas: this is why "
                 "whole-image statistics say little about the product.")
        st.bar_chart(pd.DataFrame({"pixels": hist}, index=np.arange(1, 100, 2)), height=180)

    with tabs[1]:
        st.subheader("Stage 2 — Segment: which pixels are the product?")
        s = hybrid_settings()
        m1, steps = segment_classical(rgb, s["s1"], return_steps=True)
        sal = saliency(rgb, s["s3"]["model"], s["s3"]["input_size"])
        m3 = segment_learned(rgb, s["s3"])
        st.write("**S1 — classical DIP:** colour distance ΔE from the background colour (estimated from the image "
                 "border) → *threshold* → *morphological opening* (removes specks) and *closing* (fills gaps), plus "
                 "*Canny edges* for light products → keep the *largest connected components* → *fill holes*.")
        cols = st.columns(5)
        cols[0].image(norm(steps["delta_e"]), caption="ΔE from the background colour", clamp=True)
        cols[1].image(steps["binary"], caption=f"threshold ΔE > {steps['threshold']:.1f}")
        cols[2].image(steps["open_close"], caption="opening → closing (+ Canny edges)")
        cols[3].image(steps["components"], caption="largest connected components")
        cols[4].image(m1, caption="holes filled = S1 mask")
        st.write("**S3 — learned saliency (U²-Net, small):** run with our own resizing, normalisation, thresholding "
                 "and clean-up. **Hybrid:** if S1 and S3 agree, use S1 (sharper on plain backgrounds); otherwise use "
                 "S3 (robust on textured ones). The agreement doubles as a confidence signal.")
        cols = st.columns(5)
        cols[0].image(sal, caption="U²-Net saliency map", clamp=True)
        cols[1].image(m3, caption="S3 mask")
        outline = rgb.copy()
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outline, cnts, -1, (235, 104, 52), max(2, rgb.shape[1] // 300))
        cols[2].image(outline, caption="final mask outline")
        cols[3].metric("S1 ∩ S3 agreement (IoU)", f"{iou(m1, m3):.2f}", f"τ = {s['tau']:.2f} (chosen on val)",
                       delta_color="off")
        cols[4].metric("Mask used", "S1 classical" if F["seg_used_s1"] else "S3 learned",
                       f"confidence {F['seg_confidence']:.2f}", delta_color="off")

    with tabs[2]:
        st.subheader("Stage 3 — Regions: measure each property where it makes sense")
        st.write("**DIP concept:** *erosion* shrinks the mask, *dilation* grows it; the difference is a thin ring "
                 "around the product outline. This is USP 1, product-aware measurement.")
        a, b = st.columns([1, 1])
        a.image(region_overlay(rgb, mask), caption="blue = product · orange = edge band · green = background")
        b.dataframe(pd.DataFrame([{"check": f"{c} {NAMES[c].replace('_', ' ').title()}", "measured on": REGION_OF[c],
                                   "measure": RULE_INFO[c][2]} for c in ALL_CODES]), hide_index=True, width="stretch")

    with tabs[3]:
        st.subheader("Stage 4 — Measure: classical DIP measurements and their evidence")
        cq = bundle["clean_quantiles"]
        rows = []
        for c in ALL_CODES:
            key = jpeg_rule()["feature"] if c == "D11" and jpeg_rule() else RULE_INFO[c][1]
            lo, _, hi = cq.get(key, [np.nan] * 3)
            twin = GLOBAL_TWIN.get(key)
            rows.append({"check": f"{c} {NAMES[c].replace('_', ' ').title()}", "measure": RULE_INFO[c][2],
                         "product-aware value": F.get(key), "whole-image value": F.get(twin) if twin else None,
                         "clean catalogue 1–99%": f"{lo:.3g} – {hi:.3g}" if lo == lo else "—",
                         "flagged": "yes" if r["flags"].get(c) else ""})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.write("**What the operators see**")
        lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3))
        spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))))
        resid = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, IMMERKAER))
        cols = st.columns(4)
        cols[0].image(norm(np.sqrt(lap)), caption="|Laplacian| (2nd derivative): bright = sharp edges", clamp=True)
        cols[1].image(norm(spec), caption="FFT log-magnitude: energy away from the centre = fine detail", clamp=True)
        cols[2].image(norm(np.sqrt(resid)), caption="Immerkær residual: smooth structure cancelled, noise remains",
                      clamp=True)
        de_white = np.sqrt((lab[..., 0] - 100.0) ** 2 + lab[..., 1] ** 2 + lab[..., 2] ** 2)
        cols[3].image(norm(np.minimum(de_white, 30)), caption="ΔE from pure white (clipped at 30)", clamp=True)
        st.write("**Evidence maps** (USP 2: every flag can be checked by a person)")
        cols = st.columns(4)
        for i, (k, img) in enumerate(r["evidence"].items()):
            cols[i % 4].image(img, caption=k)

    with tabs[4]:
        st.subheader("Stage 5 — Decide: scores, the marketplace profile, the verdict")
        st.write(f"The deployed model gives one score per defect (0–1). A defect is flagged when its score reaches the "
                 f"threshold **{bundle['threshold']:.2f}**, chosen on validation data (best macro-F1 with at most 5% of "
                 f"clean images flagged). The profile `{profile_name}` then says which defects count and which may be "
                 f"fixed (USP 4, policy as config).")
        rows = []
        for c in CODES:
            ck = prof["checks"][c]
            rows.append({"defect": f"{c} {NAMES[c].replace('_', ' ').title()}", "model score": r["scores"][c],
                         "flagged": "yes" if r["flags"][c] else "", "severity": str(r["severities"][c] or ""),
                         "counts in this profile": "yes" if ck["enforce"] else "no",
                         "from severity": str(ck["min_sev"]), "auto-fix up to severity": str(ck["fix_max_sev"] or "never")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"model score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                                   format="%.2f")})
        if "jpeg_quality_est" in F:
            q = F["jpeg_quality_est"]
            st.caption(f"D11 JPEG (a calibrated rule next to the model): estimated JPEG quality "
                       f"{'unknown (no usable blocks)' if q != q else f'{q:.0f}'}; flagged at or below "
                       f"{jpeg_rule()['threshold']:.1f}." if jpeg_rule() else "D11 rule not calibrated.")
        verdict_badge(r["verdict"])
        if r["violations"]:
            st.dataframe(pd.DataFrame(r["violations"])[["rule_id", "defect", "severity", "measured", "unit",
                                                        "clean_reference_range_1_99pct", "model_score", "threshold",
                                                        "fixable", "seller_message"]], hide_index=True, width="stretch")
        else:
            st.success("No violations under this profile.")

    with tabs[5]:
        st.subheader("Stage 6 — Fix: classical DIP repairs, one step at a time")
        if not r["trace"]:
            st.info("No auto-fix ran: the first verdict was " + r["verdict"] + (
                " (nothing to fix)." if r["verdict"] == "PASS" else
                " (at least one violation may not be auto-fixed under this profile)." if r["verdict"] == "REJECT"
                else " (fixing is switched off)."))
        else:
            st.write("Order matters: border first, white balance before whitening (it needs the original background "
                     "as its white reference), denoise before sharpen (sharpening amplifies noise), geometry last.")
            seq = [("input", rgb)] + r["trace"]
            cols = st.columns(min(len(seq), 4))
            for i, (step, img) in enumerate(seq):
                concept = next((v for k, v in FIX_CONCEPT.items() if step.startswith(k)), "")
                cols[i % len(cols)].image(img, caption=f"{i}. {step.replace('_', ' ')}" + (f" — {concept}" if concept else ""))

    with tabs[6]:
        st.subheader("Stage 7 — Re-verify: the fixed image goes through the full inspection again")
        verdict_badge(r["final"])
        if r["fixed"] is not None:
            a, b = st.columns(2)
            a.image(rgb, caption="before")
            b.image(r["fixed"], caption="after: " + ", ".join(x.replace("_", " ") for x in r["fixes"]))
            rem = r["second_violations"]
            st.write("**Re-inspection:** " + ("passes, so the image counts as AUTO_FIXED." if not rem else
                     "still violates " + ", ".join(v["rule_id"] for v in rem) + ", so it is REJECTED instead of shipped."))
            F2 = r["second_features"]
            rows = [{"rule": v["rule_id"], "measure": v["unit"], "before": v["measured"],
                     "after": F2.get(RULE_INFO[v["code"]][1] if v["code"] != "D11" else jpeg_rule()["feature"]),
                     "clean catalogue 1–99%": " – ".join(f"{x:.3g}" for x in v["clean_reference_range_1_99pct"])}
                    for v in r["violations"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.download_button("Download the fixed image (PNG)", png_bytes(r["fixed"]), f"{name}_fixed.png", "image/png")
        else:
            st.write("No auto-fix was attempted, so there is nothing to re-verify.")

    with tabs[7]:
        st.subheader("Stage 8 — Report card")
        st.write("The same JSON is written by the command line (`python -m shelfready inspect …`) and returned by the "
                 "HTTP API (`POST /inspect`).")
        st.download_button("Download report.json", json.dumps(r["card"], indent=2).encode(), f"{name}_report.json",
                           "application/json")
        st.json(r["card"], expanded=2)
        with st.expander("All measurements (features)"):
            st.dataframe(pd.Series(F, name="value").to_frame(), width="stretch")

# ------------------------------------------------------------------ Compare profiles
elif page == "Compare profiles":
    st.title("Same image, different marketplace profiles")
    st.write("USP 4, policy as config: the rules live in YAML files (`configs/profiles/`), not in the code.")
    data, name = pick_image("cmp", default="offwhite_bg.jpg")
    if data is None:
        st.info("Upload an image or choose a demo photo.")
        st.stop()
    left, right = st.columns([1, 3])
    left.image(decode(data), caption=name)
    cols = right.columns(len(list_profiles()))
    for col, pname in zip(cols, list_profiles()):
        r = run(data, pname, True, name)
        with col:
            st.markdown(f"**{pname}**")
            verdict_badge(r["final"])
            st.caption(load_profile(pname).get("note", ""))
            if r["violations"]:
                for v in r["violations"]:
                    st.write(f"{v['rule_id']} (severity {v['severity']})" + ("" if v["fixable"] else " · not fixable"))
            else:
                st.write("no violations")
            if r["fixes"]:
                st.write("fixes: " + ", ".join(x.replace("_", " ") for x in r["fixes"]))
            if r["fixed"] is not None:
                st.image(r["fixed"], caption="after auto-fix")

# ------------------------------------------------------------------ Results dashboard
elif page == "Results dashboard":
    st.title("ShelfReady — results dashboard")
    st.caption("Every number on this page is read from results/*.json (written by the evaluation scripts). "
               "Test split of the synthetic set unless stated.")

    def load(n: str) -> dict:
        return json.loads((ROOT / "results" / f"{n}.json").read_text(encoding="utf-8"))

    dec, rest, seg, rt, gap = load("decision"), load("restoration"), load("segmentation"), load("runtime"), load("gap")
    M = dec["methods"]
    m1 = next(v for k, v in M.items() if k.startswith("M1 "))
    e = rest["end_to_end"]
    t = st.columns(6)
    t[0].metric("Macro-F1 (GBM on DIP features)", f"{m1['macro_f1']:.3f}")
    t[1].metric("Defects caught", f"{m1['defect_recall']:.1%}")
    t[2].metric("Clean images wrongly flagged", f"{m1['false_reject_rate']:.1%}")
    t[3].metric("Auto-fixes passing re-inspection", f"{e['fix_success_rate']:.1%}")
    t[4].metric("PSNR before → after fix", f"{e['psnr_degraded_mean']:.1f} → {e['psnr_fixed_mean']:.1f} dB")
    t[5].metric("Speed on CPU", f"{rt['images_per_minute']:.0f} images/min")

    a, b = st.columns(2)
    with a:
        st.subheader("Decision methods (C1 + C3)")
        st.dataframe(pd.DataFrame([{"method": k, "macro-F1": v["macro_f1"], "defect recall": v["defect_recall"],
                                    "false-reject rate": v["false_reject_rate"], "macro-AUC": v["macro_auc"]}
                                   for k, v in M.items()]).round(3), hide_index=True, width="stretch")
        st.caption(f"Deployed (chosen on validation): {dec['deployment_model']['method']}. "
                   f"Real holdout: {dec['real_holdout_status']}.")
        st.subheader("Verdict flow, inspect → fix → re-verify")
        st.dataframe(pd.DataFrame({"first inspection": e["first_verdicts"], "after fix + re-inspection": e["final_verdicts"]})
                     .fillna(0).astype(int), width="stretch")
    with b:
        st.subheader("Segmentation (C2), mean IoU")
        rows = [{"method": k, "synthetic composites": seg["test"]["composites"][k]["iou_mean"],
                 "real photos": seg["test"]["finegrain"][k]["iou_mean"],
                 "ms / image": seg["ms_per_image_sequential"][k]["mean"]} for k in ("S1", "S2", "S3")]
        rows.append({"method": "Hybrid (used)", "synthetic composites": gap["segmentation_iou_hybrid"]["synthetic_composites"],
                     "real photos": gap["segmentation_iou_hybrid"]["real_finegrain"], "ms / image": None})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.subheader("Best fix per defect (C4 / C6), PSNR in dB")
        rows = []
        for d, ms in rest["c4_components"].items():
            base = ms.get("(degraded, no fix)", {}).get("psnr")
            alts = {k: v["psnr"] for k, v in ms.items() if k != "(degraded, no fix)" and not k.startswith("auto")
                    and "upper bound" not in k}
            if alts:
                best = max(alts, key=alts.get)
                rows.append({"defect": d, "untreated": base, "best method": best, "PSNR": alts[best]})
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")

    st.subheader("Figures")
    figs = {"Operating curves": "decision_curves.png", "Segmentation by background": "seg_by_style.png",
            "Measurement validation": "measure_validation.png", "Fix alternatives": "restoration_c4.png",
            "Severity curves": "severity_curves.png", "JPEG detectors": "jpeg_detectors.png",
            "Failure gallery": "failure_gallery.png"}
    for tab, (title, fn) in zip(st.tabs(list(figs)), figs.items()):
        p = ROOT / "reports" / "figures" / fn
        if p.exists():
            tab.image(str(p))
    st.info("Limits: text/watermark detection is the weakest check; exposure cannot be judged reliably without a "
            "reference; segmentation drops on cluttered real photos; the real-photo decision evaluation is pending "
            "until the holdout is labelled.")

# ------------------------------------------------------------------ Label real holdout
else:
    st.title("Label the real-world holdout")
    path = ROOT / "data" / "manifests" / "real_holdout.csv"
    df = pd.read_csv(path, keep_default_na=False)
    done = df["labelled"].astype(str).str.lower() == "true"
    st.progress(done.mean(), text=f"{int(done.sum())} / {len(df)} labelled")
    todo = df[~done]
    if todo.empty:
        st.success("All images are labelled.")
        st.stop()
    i = todo.index[0]
    row = df.loc[i]
    st.image(str(ROOT / row["image_path"]), width=520, caption=row["image_id"])
    with st.form("label"):
        st.caption("Set a severity for every defect you see (0 = absent, 1 mild, 2 moderate, 3 severe). "
                   "All zeros = clean, compliant image.")
        cols = st.columns(5)
        sev = {c: cols[k % 5].select_slider(f"{c} {NAMES[c]}", [0, 1, 2, 3], value=0, key=f"{row['image_id']}{c}")
               for k, c in enumerate(CODES)}
        cut = st.checkbox("Product is cut off at the image edge", key=f"{row['image_id']}cut")
        notes = st.text_input("Notes (optional)", key=f"{row['image_id']}n")
        labeller = st.text_input("Labeller", value="student")
        if st.form_submit_button("Save and next"):
            for c in CODES:
                df.at[i, c] = sev[c]
            df.at[i, "cutoff"], df.at[i, "labelled"] = cut, True
            df.at[i, "labeller"], df.at[i, "labelled_date"], df.at[i, "notes"] = labeller, date.today().isoformat(), notes
            df.to_csv(path, index=False)
            st.rerun()
