"""ShelfReady demo — run with:  streamlit run app/streamlit_app.py

Thin wrapper: every computation calls code in src/shelfready.
Pages: Inspect (stage-by-stage) · Compare profiles · Batch · Label real holdout.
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
from shelfready.config import list_profiles, load_config, load_profile  # noqa: E402
from shelfready.decide.verdict import CODES, NAMES  # noqa: E402
from shelfready.evidence.maps import all_evidence  # noqa: E402
from shelfready.fix.pipeline import inspect_fix_verify  # noqa: E402
from shelfready.segment.classical import segment_classical  # noqa: E402
from shelfready.segment.learned import saliency  # noqa: E402
from shelfready.segment.select import hybrid_settings  # noqa: E402

st.set_page_config(page_title="ShelfReady", layout="wide")
COLOUR = {"PASS": "green", "AUTO_FIXED": "blue", "AUTO_FIX": "blue", "REJECT": "red"}


def decode(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min()) / max(float(np.ptp(x)), 1e-6)


@st.cache_data(show_spinner="Inspecting…")
def run(data: bytes, profile_name: str, fix: bool) -> dict:
    """Cached inspection so switching tabs does not recompute."""
    rgb = decode(data)
    prof = load_profile(profile_name)
    res = inspect_fix_verify(rgb, prof, do_fix=fix)
    f = res["first"]
    ev = all_evidence(f.wi, f.mask, f.features, f.artefacts, prof["background"].get("white_delta_e_max") or 3.0)
    return {"rgb": f.wi.rgb, "orig_shape": f.wi.original.shape, "mask": f.mask, "evidence": ev,
            "verdict": f.verdict, "violations": f.violations, "scores": f.scores, "features": f.features,
            "final": res["final_verdict"], "fixed": res["fixed_rgb"], "fixes": res["fixes_applied"],
            "second_violations": res["second"].violations if res["second"] else None}


def verdict_badge(v: str) -> None:
    st.markdown(f"### :{COLOUR.get(v, 'gray')}[{v}]")


page = st.sidebar.radio("Page", ["Inspect", "Compare profiles", "Batch", "Label real holdout"])
st.sidebar.caption("Profiles are illustrative, modelled on publicly available seller guidelines — "
                   "not official rules of any marketplace. Company names in HSR-AIML-056 are industry references only.")

# ------------------------------------------------------------------ Inspect
if page == "Inspect":
    st.title("ShelfReady — inspect one image")
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"])
    sample_dir = ROOT / "data" / "samples"
    samples = sorted(sample_dir.glob("*.*")) if sample_dir.exists() else []
    pick = c1.selectbox("…or a sample", ["—"] + [p.name for p in samples])
    profile_name = c2.selectbox("Marketplace profile", list_profiles(), index=list_profiles().index("strict_white_bg"))
    fix = c2.checkbox("Auto-fix and re-verify", value=True)
    data = up.getvalue() if up else (sample_dir / pick).read_bytes() if pick != "—" else None
    if data is None:
        st.info("Upload an image or choose a sample.")
        st.stop()
    r = run(data, profile_name, fix)
    rgb = r["rgb"]
    tabs = st.tabs(["1 · Original & colour spaces", "2 · Segmentation", "3 · Evidence", "4 · Verdict",
                    "5 · Fix & re-verify", "Features"])
    with tabs[0]:
        lab = rgb_to_lab(rgb)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cols = st.columns(5)
        cols[0].image(rgb, caption=f"working copy {rgb.shape[1]}×{rgb.shape[0]} (original {r['orig_shape'][1]}×{r['orig_shape'][0]})")
        cols[1].image(norm(lab[..., 0]), caption="L* lightness", clamp=True)
        cols[2].image(norm(lab[..., 1]), caption="a* green ↔ red", clamp=True)
        cols[3].image(norm(lab[..., 2]), caption="b* blue ↔ yellow", clamp=True)
        cols[4].image(hsv[..., 1], caption="HSV saturation")
    with tabs[1]:
        s = hybrid_settings()
        m1, steps = segment_classical(rgb, s["s1"], return_steps=True)
        sal = saliency(rgb, s["s3"]["model"], s["s3"]["input_size"])
        cols = st.columns(5)
        cols[0].image(norm(steps["delta_e"]), caption=f"S1: ΔE from background (t = {steps['threshold']:.1f})", clamp=True)
        cols[1].image(steps["binary"], caption="S1: threshold")
        cols[2].image(steps["open_close"], caption="S1: opening → closing")
        cols[3].image(sal, caption="S3: U²-Net saliency", clamp=True)
        cols[4].image(r["mask"], caption=f"hybrid mask (used S1: {bool(r['features']['seg_used_s1'])}, "
                                         f"confidence {r['features']['seg_confidence']:.2f})")
    with tabs[2]:
        ev = r["evidence"]
        cols = st.columns(4)
        for i, (k, img) in enumerate(ev.items()):
            cols[i % 4].image(img, caption=k)
    with tabs[3]:
        verdict_badge(r["verdict"])
        if r["violations"]:
            st.dataframe(pd.DataFrame(r["violations"])[["rule_id", "defect", "severity", "measured", "unit",
                                                        "clean_reference_range_1_99pct", "model_score", "threshold",
                                                        "fixable", "seller_message"]], width="stretch")
        else:
            st.success("No violations under this profile.")
        st.bar_chart(pd.Series({f"{c} {NAMES[c]}": v for c, v in r["scores"].items() if c in CODES},
                               name="model score"))
        if "jpeg_quality_est" in r["features"]:  # D11 is a calibrated rule, not a model probability
            q = r["features"]["jpeg_quality_est"]
            st.caption(f"D11 JPEG: estimated quality {'unknown (no usable blocks)' if q != q else f'{q:.0f}'}, "
                       f"blockiness {r['features']['jpeg_blockiness']:.2f}")
    with tabs[4]:
        verdict_badge(r["final"])
        if r["fixed"] is not None:
            a, b = st.columns(2)
            a.image(rgb, caption="before")
            b.image(r["fixed"], caption="after: " + ", ".join(r["fixes"]))
            rem = r["second_violations"]
            st.write("Re-inspection:", "passes ✔" if not rem else "still violates " + ", ".join(v["rule_id"] for v in rem))
        else:
            st.write("No auto-fix was attempted (verdict was not AUTO_FIX, or fixing is switched off).")
    with tabs[5]:
        st.dataframe(pd.Series(r["features"], name="value").to_frame(), width="stretch")

# ------------------------------------------------------------------ Compare profiles
elif page == "Compare profiles":
    st.title("Same image, different marketplace profiles")
    up = st.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"])
    if not up:
        st.stop()
    rows = []
    for name in list_profiles():
        r = run(up.getvalue(), name, True)
        rows.append({"profile": name, "first verdict": r["verdict"], "final verdict": r["final"],
                     "violations": ", ".join(v["rule_id"] for v in r["violations"]) or "—",
                     "fixes": ", ".join(r["fixes"]) or "—"})
    st.image(decode(up.getvalue()), width=320)
    st.table(pd.DataFrame(rows))

# ------------------------------------------------------------------ Batch
elif page == "Batch":
    st.title("Batch inspection")
    profile_name = st.selectbox("Profile", list_profiles())
    up = st.file_uploader("Images or a .zip", type=["jpg", "jpeg", "png", "zip"], accept_multiple_files=True)
    if not up:
        st.stop()
    files = []
    for u in up:
        if u.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(u.getvalue())) as z:
                files += [(n, z.read(n)) for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            files.append((u.name, u.getvalue()))
    rows, bar = [], st.progress(0.0)
    for i, (n, data) in enumerate(files):
        r = run(data, profile_name, True)
        rows.append({"image": n, "verdict": r["final"], "first verdict": r["verdict"],
                     "violations": "|".join(v["rule_id"] for v in r["violations"]), "fixes": "|".join(r["fixes"])})
        bar.progress((i + 1) / len(files))
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch")
    st.write(df["verdict"].value_counts())
    st.download_button("Download summary.csv", df.to_csv(index=False).encode(), "summary.csv", "text/csv")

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
