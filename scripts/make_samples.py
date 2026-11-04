"""Copy a few test images into data/samples/ (JPEG q95, committed) for the CLI and Streamlit demo."""

from __future__ import annotations

import cv2
import pandas as pd

from shelfready.config import PROJECT_ROOT as ROOT


def main() -> int:
    out = ROOT / "data" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ROOT / "data/manifests/synthetic.csv")
    t = s[(s["split"] == "test") & (s["n_defects"] <= 1)].sort_values("image_id")
    picks = {"clean": t[t["is_clean"]].iloc[0]}
    for code, sev, label in (("D06", 1, "offwhite_bg"), ("D06", 3, "coloured_bg"), ("D05", 3, "colour_cast"),
                             ("D02", 2, "noise"), ("D07", 2, "small_product"), ("D10", 2, "border"),
                             ("D09", 3, "text"), ("D04", 3, "low_contrast")):
        c = t[(t[code] == sev)]
        if len(c):
            picks[label] = c.iloc[0]
    for label, r in picks.items():
        img = cv2.imread(str(ROOT / r["image_path"]))
        cv2.imwrite(str(out / f"{label}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    fg = pd.read_csv(ROOT / "data/manifests/finegrain.csv").sort_values("border_white_fraction")
    real = cv2.imread(str(ROOT / fg.iloc[len(fg) // 2]["image_path"]))
    h, w = real.shape[:2]
    s_ = 1024 / max(h, w)
    real = cv2.resize(real, (round(w * s_), round(h * s_)), interpolation=cv2.INTER_AREA) if s_ < 1 else real
    cv2.imwrite(str(out / "real_photo_finegrain_MIT.jpg"), real, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "README.md").write_text(
        "Demo samples. Synthetic ones are derived from Amazon Berkeley Objects images (CC BY 4.0; resized, "
        "background normalised, synthetic defects added — see docs/DATASET.md). "
        "real_photo_finegrain_MIT.jpg is from finegrain-product-masks-lite (MIT licence), resized.\n",
        encoding="utf-8")
    print(sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
