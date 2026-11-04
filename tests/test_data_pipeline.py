"""Unit tests for GT masks, curation checks, the defect generator and the split.

All tests use tiny synthetic images whose correct answer is known.
"""

import cv2
import numpy as np
import pytest

from shelfready.colorspace import delta_e_from_white
from shelfready.config import load_config
from shelfready.data.curate import border_white_fraction
from shelfready.data.gt_masks import bbox, compute_gt_mask, make_clean_reference
from shelfready.data.split import assign_splits
from shelfready.data.synth_defects import (DEFECT_FUNCS, allowed_pairs, base_render, generate_variant,
                                           place_product, plan_variants)

CFG = load_config()
DCFG = CFG["defects"]
CTX = {"profile_min_longest_side": 1000}


def lap_var(rgb):
    """Variance of the Laplacian (sharpness proxy) used only to check the generator."""
    return cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()


@pytest.fixture(scope="module")
def product():
    """256×256 white canvas with a textured blue 'product' (checkerboard) in the middle."""
    img = np.full((256, 256, 3), 255, np.uint8)
    yy, xx = np.mgrid[0:120, 0:100]
    checker = ((yy // 8 + xx // 8) % 2).astype(np.uint8)
    patch = np.stack([30 + 60 * checker, 60 + 60 * checker, 160 + 40 * checker], -1).astype(np.uint8)
    img[68:188, 78:178] = patch
    mask = np.zeros((256, 256), np.uint8)
    mask[68:188, 78:178] = 255
    return img, mask


# ---------------------------------------------------------------- colour + masks
def test_pure_white_has_zero_delta_e():
    assert np.allclose(delta_e_from_white(np.full((5, 5, 3), 255, np.uint8)), 0, atol=0.1)


def test_border_white_fraction_white_vs_grey():
    assert border_white_fraction(np.full((50, 50, 3), 255, np.uint8), 0.05, 6.0) == 1.0
    assert border_white_fraction(np.full((50, 50, 3), 200, np.uint8), 0.05, 6.0) == 0.0


def test_gt_mask_recovers_rectangle(product):
    img, mask = product
    m = compute_gt_mask(img, CFG["gt_mask"])
    iou = ((m.mask > 0) & (mask > 0)).sum() / ((m.mask > 0) | (mask > 0)).sum()
    assert iou > 0.97 and m.reliable


def test_gt_mask_fills_white_hole():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), (0, 0, 0), 12)  # black frame with a white inside
    m = compute_gt_mask(img, CFG["gt_mask"])
    assert m.mask[100, 100] == 255  # hole filling claims the enclosed white area


def test_gt_mask_flags_edge_contact():
    img = np.full((200, 200, 3), 255, np.uint8)
    img[50:150, 0:100] = (0, 0, 0)  # product touching the left edge
    assert "touches_edge" in compute_gt_mask(img, CFG["gt_mask"]).reasons


def test_gt_mask_rejects_blank_image():
    assert "mask_too_small" in compute_gt_mask(np.full((100, 100, 3), 255, np.uint8), CFG["gt_mask"]).reasons


def test_clean_reference_is_square_white_and_filled(product):
    img, mask = product
    ref, mref = make_clean_reference(img, mask, {"canvas_size": 200, "fill_ratio": 0.9, "feather_sigma": 1.0})
    assert ref.shape == (200, 200, 3)
    x0, y0, x1, y1 = bbox(mref)
    assert max(x1 - x0, y1 - y0) == pytest.approx(180, abs=1)
    assert (ref[mref == 0] >= 254).all()  # background is pure white


# ---------------------------------------------------------------- defects
def _apply(code, sev, product, seed=0, **over):
    img, mask = product
    p = {**DCFG["defects"][code], **over}
    return DEFECT_FUNCS[code](img, mask, sev, np.random.default_rng(seed), p, CTX)


def test_blur_lowers_sharpness_monotonically(product):
    v = [lap_var(product[0])] + [lap_var(_apply("D01", s, product)[0]) for s in (1, 2, 3)]
    assert v[0] > v[1] > v[2] > v[3]


def test_gaussian_noise_has_requested_sigma():
    flat = np.full((200, 200, 3), 128, np.uint8)
    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, 50:150] = 255
    rng = np.random.default_rng(1)
    out, _, info = DEFECT_FUNCS["D02"](flat, mask, 2, rng, {**DCFG["defects"]["D02"]}, CTX)
    if info["kind"] == "gaussian":
        assert np.std(out.astype(float) - 128) == pytest.approx(15, rel=0.05)
    else:
        assert ((out == 0) | (out == 255)).all(-1).mean() == pytest.approx(0.03, abs=0.01)


def test_under_exposure_darkens_product_keeps_white(product):
    for seed in range(10):
        out, _, info = _apply("D03", 2, product, seed)
        if info["direction"] == "under":
            assert out[product[1] > 0].mean() < product[0][product[1] > 0].mean()
            assert (out[0, 0] == 255).all()
            return
    pytest.fail("no 'under' sample drawn")


def test_low_contrast_shrinks_product_spread_only(product):
    out, _, _ = _apply("D04", 3, product)
    m = product[1] > 0
    # spread per channel (not across channels, which would measure colour, not contrast)
    assert out[m].astype(float).std(axis=0).mean() < 0.4 * product[0][m].astype(float).std(axis=0).mean()
    assert (out[0:20, 0:20] == 255).all()  # background untouched


def test_colour_cast_tints_white_background(product):
    out, _, info = _apply("D05", 3, product)
    lab = cv2.cvtColor(out[:20, :20].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    assert np.hypot(lab[..., 1].mean(), lab[..., 2].mean()) > 5


def test_non_white_bg_changes_background_not_product(product):
    out, _, _ = _apply("D06", 3, product, styles=["solid"])
    img, mask = product
    assert delta_e_from_white(out)[:20, :20].mean() > 10
    inner = np.zeros_like(mask, bool)
    inner[80:176, 90:166] = True  # well inside the product (away from the feathered edge)
    assert np.array_equal(out[inner], img[inner])


def test_framing_shrinks_product_and_moves_mask(product):
    out, m2, info = _apply("D07", 3, product, cutoff_probability=0.0)
    x0, y0, x1, y1 = bbox(m2)
    assert max(x1 - x0, y1 - y0) == pytest.approx(0.3 * 256, abs=2)
    assert info["cutoff"] is False
    # mask and image move together: masked pixels are not white, the rest is white
    assert (delta_e_from_white(out)[m2 > 0] > 5).mean() > 0.95


def test_framing_cutoff_touches_edge(product):
    out, m2, info = _apply("D07", 1, product, cutoff_probability=1.0)
    edge = np.concatenate([m2[0], m2[-1], m2[:, 0], m2[:, -1]])
    assert info["cutoff"] and (edge > 0).any()


def test_low_res_hits_target_size(product):
    out, m2, info = _apply("D08", 2, product)
    assert max(out.shape[:2]) == 500 * 256 // 256 or max(out.shape[:2]) == info["longest_side"]
    assert m2.shape == out.shape[:2]


def test_text_overlay_records_boxes(product):
    out, _, info = _apply("D09", 3, product)
    assert info["boxes_xywh"] and not np.array_equal(out, product[0])


def test_border_has_requested_width(product):
    out, m2, info = _apply("D10", 2, product)
    w = info["width_px"]
    assert (out[:w] == out[0, 0]).all() and not (out[w + 1, 128] == out[0, 0]).all()
    assert (m2[:w] == 0).all()


# ---------------------------------------------------------------- planning
def test_excluded_pairs_never_planned():
    excl = {frozenset(p) for p in DCFG["exclude_pairs"]}
    assert not any(frozenset(p) in excl for p in allowed_pairs(DCFG))
    plan = plan_variants([f"s{i}" for i in range(200)], 6, DCFG, seed=0)
    assert not any(frozenset(v["defects"]) in excl for v in plan)


def test_plan_mix_close_to_config():
    plan = plan_variants([f"s{i}" for i in range(400)], 6, DCFG, seed=0)
    n = np.array([len(v["defects"]) for v in plan])
    assert (n == 0).mean() == pytest.approx(DCFG["mix"]["clean_fraction"], abs=0.03)
    assert (n == 2).mean() == pytest.approx(DCFG["mix"]["two_defect_fraction"], abs=0.03)


def test_plan_is_per_source_deterministic():
    a = plan_variants(["s1", "s2", "s3"], 4, DCFG, seed=5)
    b = plan_variants(["s2"], 4, DCFG, seed=5)
    assert [v for v in a if v["source_id"] == "s2"] == b


def test_generate_variant_is_deterministic(product):
    img, mask = product
    item = plan_variants(["s1"], 1, DCFG, seed=3)[0] | {"defects": {"D02": 2, "D07": 1}}
    o1, m1, _ = generate_variant(img, mask, item, DCFG, CTX)
    o2, m2, _ = generate_variant(img, mask, item, DCFG, CTX)
    assert np.array_equal(o1, o2) and np.array_equal(m1, m2)


def test_base_render_is_compliant(product):
    img, mask = product
    out, m = base_render(img, mask, {"flip": True, "fill": 0.9, "cx": 0.02, "cy": -0.02})
    x0, y0, x1, y1 = bbox(m)
    assert max(x1 - x0, y1 - y0) / 256 == pytest.approx(0.9, abs=0.01)
    assert out.shape == img.shape


def test_place_product_clips_outside_canvas(product):
    img, mask = product
    _, m = place_product(img, mask, 256, 0.6, cx=0.45)
    assert m[:, -1].any() and m.sum() < 255 * (0.6 * 256) ** 2


# ---------------------------------------------------------------- split
def test_group_split_no_leakage_and_ratios():
    ids = [f"src_{i}" for i in range(400)]
    s = assign_splits(ids, CFG["split"], seed=42)
    assert set(s) == set(ids)
    counts = {k: list(s.values()).count(k) for k in ("train", "val", "test")}
    assert counts == {"train": 280, "val": 60, "test": 60}
    variants = [(sid, k) for sid in ids for k in range(6)]
    by_source = {}
    for sid, _ in variants:
        by_source.setdefault(sid, set()).add(s[sid])
    assert all(len(v) == 1 for v in by_source.values())


def test_split_independent_of_input_order():
    ids = [f"src_{i}" for i in range(50)]
    assert assign_splits(ids, CFG["split"], 1) == assign_splits(ids[::-1], CFG["split"], 1)
