"""Measurement tests on tiny images where the correct answer is known (brief rule 8)."""

import cv2
import numpy as np
import pytest

from shelfready.colorspace import rgb_to_lab
from shelfready.io import make_working_copy
from shelfready.measure.background import measure_background
from shelfready.measure.border import measure_border
from shelfready.measure.color import measure_color
from shelfready.measure.exposure import measure_exposure
from shelfready.measure.framing import measure_framing
from shelfready.measure.noise import immerkaer_sigma, impulse_fraction
from shelfready.measure.pipeline import feature_sets, measure_all
from shelfready.measure.regions import make_regions
from shelfready.measure.sharpness import fft_highfreq_ratio, laplacian_variance, tenengrad
from shelfready.measure.text import text_candidates


@pytest.fixture(scope="module")
def scene():
    """256² white canvas with a textured product (checkerboard) in the middle."""
    img = np.full((256, 256, 3), 255, np.uint8)
    yy, xx = np.mgrid[0:128, 0:128]
    chk = ((yy // 6 + xx // 6) % 2).astype(np.uint8)
    img[64:192, 64:192] = np.stack([40 + 120 * chk, 60 + 100 * chk, 150 + 60 * chk], -1)
    mask = np.zeros((256, 256), np.uint8)
    mask[64:192, 64:192] = 255
    return img, mask


def de_white(rgb):
    lab = rgb_to_lab(rgb)
    return np.sqrt((lab[..., 0] - 100) ** 2 + lab[..., 1] ** 2 + lab[..., 2] ** 2)


def test_pure_white_has_zero_non_white_pixels():
    img = np.full((64, 64, 3), 255, np.uint8)
    reg = make_regions(np.zeros((64, 64), np.uint8))
    f = measure_background(de_white(img), rgb_to_lab(img), reg)
    assert f["bg_white_frac_bg"] == 1.0 and f["bg_white_frac_global"] == 1.0


def test_blur_lowers_all_sharpness_scores(scene):
    img, mask = scene
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gb = cv2.GaussianBlur(g, (0, 0), 3)
    reg = make_regions(mask).edge_band | make_regions(mask).product
    assert laplacian_variance(gb, reg) < laplacian_variance(g, reg)
    assert tenengrad(gb, reg) < tenengrad(g, reg)
    assert fft_highfreq_ratio(gb, reg) < fft_highfreq_ratio(g, reg)


def test_product_sharpness_not_diluted_by_background(scene):
    img, mask = scene
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    reg = make_regions(mask)
    # The white canvas contributes zeros → the global score is lower than the product score
    assert laplacian_variance(g, reg.whole) < laplacian_variance(g, reg.product)


def test_immerkaer_recovers_noise_sigma():
    rng = np.random.default_rng(0)
    flat = np.clip(128 + rng.normal(0, 10, (256, 256)), 0, 255).astype(np.uint8)
    assert immerkaer_sigma(flat, np.ones_like(flat, bool)) == pytest.approx(10, rel=0.1)


def test_impulse_fraction_detects_salt_and_pepper():
    rng = np.random.default_rng(0)
    g = np.full((200, 200), 128, np.uint8)
    hit = rng.random(g.shape) < 0.05
    g[hit] = 255
    assert impulse_fraction(g, np.ones_like(g, bool)) == pytest.approx(0.05, abs=0.01)


def test_white_balance_reads_background_cast_not_product_colour(scene):
    img, mask = scene
    reg = make_regions(mask)
    clean = measure_color(rgb_to_lab(img), reg)
    assert clean["cast_chroma_bg"] < 1.0  # pure white background → a*, b* ≈ 0
    assert clean["cast_chroma_global"] > clean["cast_chroma_bg"]  # blue product biases gray-world
    warm = np.clip(img.astype(float) * [1.0, 1.0, 0.85], 0, 255).astype(np.uint8)
    assert measure_color(rgb_to_lab(warm), reg)["cast_b_bg"] > 5  # yellow cast → b* > 0


def test_exposure_product_vs_global(scene):
    img, mask = scene
    reg = make_regions(mask)
    f = measure_exposure(rgb_to_lab(img), img, reg)
    assert f["exp_meanL_global"] > f["exp_meanL_product"]  # global is pulled up by the white canvas
    dark = (255 * (img / 255.0) ** 2.0).astype(np.uint8)
    assert measure_exposure(rgb_to_lab(dark), dark, reg)["exp_meanL_product"] < f["exp_meanL_product"]


def test_contrast_drops_when_squeezed(scene):
    img, mask = scene
    reg = make_regions(mask)
    m = img[mask > 0].mean(axis=0)
    low = img.copy()
    low[mask > 0] = (m + 0.3 * (img[mask > 0] - m)).astype(np.uint8)
    hi = measure_exposure(rgb_to_lab(img), img, reg)["con_rms_product"]
    lo = measure_exposure(rgb_to_lab(low), low, reg)["con_rms_product"]
    assert lo < 0.5 * hi


def test_framing_fill_offset_and_cutoff(scene):
    img, mask = scene
    f = measure_framing(mask, de_white(img))
    assert f["frame_fill_product"] == pytest.approx(0.5, abs=0.01)
    assert f["frame_offset_product"] < 0.01 and f["frame_edge_product"] == 0
    cut = np.zeros_like(mask)
    cut[50:150, 0:80] = 255
    assert measure_framing(cut, de_white(img))["frame_edge_product"] > 0


def test_framing_global_breaks_on_coloured_background(scene):
    img, mask = scene
    grey = img.copy()
    grey[mask == 0] = 200
    f = measure_framing(mask, de_white(grey))
    assert f["frame_fill_global"] == 1.0 and f["frame_fill_product"] == pytest.approx(0.5, abs=0.01)


def test_border_detected_with_width():
    img = np.full((200, 200, 3), 255, np.uint8)
    img[60:140, 60:140] = (30, 30, 30)
    framed = img.copy()
    framed[:12], framed[-12:], framed[:, :12], framed[:, -12:] = (200, 30, 30), (200, 30, 30), (200, 30, 30), (200, 30, 30)
    lab, gray = rgb_to_lab(framed), cv2.cvtColor(framed, cv2.COLOR_RGB2GRAY)
    f = measure_border(framed, lab, gray)
    assert f["border_sides"] == 4 and f["border_width_mean"] == pytest.approx(12, abs=1)
    g0 = measure_border(img, rgb_to_lab(img), cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    assert g0["border_sides"] == 0


def test_white_margin_is_not_a_border():
    img = np.full((200, 200, 3), 255, np.uint8)
    img[20:180, 20:180] = (30, 60, 120)  # product with a 20-px white margin all round
    f = measure_border(img, rgb_to_lab(img), cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    assert f["border_sides"] == 0


def test_diagonal_watermark_found():
    img = np.full((512, 512), 255, np.uint8)
    layer = np.zeros_like(img)
    cv2.putText(layer, "SAMPLE", (80, 290), cv2.FONT_HERSHEY_DUPLEX, 3.0, 255, 8, cv2.LINE_AA)
    layer = cv2.warpAffine(layer, cv2.getRotationMatrix2D((256, 256), 30, 1.0), (512, 512))
    img[layer > 127] = 120
    assert len(text_candidates(img)) >= 1


def test_text_candidates_find_overlaid_words():
    img = np.full((512, 512), 255, np.uint8)
    cv2.putText(img, "SALE 50% OFF", (60, 460), cv2.FONT_HERSHEY_DUPLEX, 1.6, 0, 3, cv2.LINE_AA)
    boxes = text_candidates(img)
    assert any(y > 400 for _, y, _, _ in boxes)
    assert text_candidates(np.full((512, 512), 255, np.uint8)) == []


def test_measure_all_and_feature_sets(scene):
    img, mask = scene
    f, art = measure_all(make_working_copy(img), mask)
    sets = feature_sets(list(f))
    assert "sharp_lapvar_global" in sets["global"] and "sharp_lapvar_edge" in sets["product_aware"]
    assert not set(sets["global"]) - set(f) and not set(sets["product_aware"]) - set(f)
    assert all(np.isfinite(v) for v in f.values())
