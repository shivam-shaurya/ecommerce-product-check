"""Segmentation tests on tiny synthetic images whose correct mask is known."""

import numpy as np
import pytest

from shelfready.config import PROJECT_ROOT, load_config
from shelfready.segment.classical import background_reference, distance_map, segment_classical
from shelfready.segment.confidence import mask_confidence, shape_features
from shelfready.segment.grabcut import init_rect, segment_grabcut
from shelfready.segment.postprocess import dice, fill_holes, iou, keep_large_components, open_close

SEG = load_config()["segmentation"]


def scene(bg=(255, 255, 255), fg=(40, 80, 160), size=200):
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = bg
    gt = np.zeros((size, size), np.uint8)
    gt[50:150, 60:140] = 255
    img[gt > 0] = fg
    return img, gt


# ---------------------------------------------------------------- metrics + postprocess
def test_iou_and_dice_known_values():
    a = np.zeros((10, 10), np.uint8)
    b = np.zeros((10, 10), np.uint8)
    a[:, :5] = 255
    b[:, :10] = 255
    assert iou(a, b) == pytest.approx(0.5)
    assert dice(a, b) == pytest.approx(2 * 50 / 150)
    assert iou(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_opening_removes_speck_closing_fills_gap():
    m = np.zeros((50, 50), np.uint8)
    m[10:40, 10:40] = 255
    m[24:26, 10:40] = 0      # 2-px gap
    m[2, 2] = 255            # 1-px speck
    out = open_close(m, 3, 5)
    assert out[2, 2] == 0 and out[25, 25] == 255


def test_keep_large_components_drops_small_blob():
    m = np.zeros((100, 100), np.uint8)
    m[10:60, 10:60] = 255
    m[80:83, 80:83] = 255
    out = keep_large_components(m, 0.05)
    assert out[81, 81] == 0 and out[30, 30] == 255


def test_fill_holes():
    m = np.zeros((30, 30), np.uint8)
    m[5:25, 5:25] = 255
    m[10:20, 10:20] = 0
    assert fill_holes(m)[15, 15] == 255


# ---------------------------------------------------------------- S1
def test_border_reference_matches_background_colour():
    img, _ = scene(bg=(200, 120, 90))
    from shelfready.colorspace import rgb_to_lab
    ref = background_reference(rgb_to_lab(img), "border", 0.02)
    assert np.allclose(ref, rgb_to_lab(img)[0, 0], atol=0.5)


def test_s1_white_background_high_iou():
    img, gt = scene()
    assert iou(segment_classical(img, SEG["s1"]), gt) > 0.97


def test_s1_dark_background_needs_border_reference():
    # Light product on a dark background: the BACKGROUND is further from white than the product,
    # so "distance from white" labels the background as product. Distance from the border colour does not.
    img, gt = scene(bg=(60, 60, 60), fg=(240, 230, 150))
    border = segment_classical(img, {**SEG["s1"], "reference": "border"})
    white = segment_classical(img, {**SEG["s1"], "reference": "white"})
    assert iou(border, gt) > 0.95
    assert iou(white, gt) < 0.5


def test_s1_pure_white_image_gives_empty_mask():
    img = np.full((100, 100, 3), 255, np.uint8)
    assert segment_classical(img, SEG["s1"]).sum() == 0


def test_s1_returns_intermediate_steps():
    img, _ = scene()
    _, steps = segment_classical(img, SEG["s1"], return_steps=True)
    assert {"delta_e", "binary", "open_close", "filled"} <= set(steps)
    assert steps["delta_e"].shape == img.shape[:2]


def test_distance_map_zero_on_white():
    assert np.allclose(distance_map(np.full((5, 5, 3), 255, np.uint8), "white"), 0, atol=0.1)


# ---------------------------------------------------------------- S2
def test_init_rect_never_full_image():
    x, y, w, h = init_rect(np.full((100, 100), 255, np.uint8), (100, 100), 0.05)
    assert x >= 2 and y >= 2 and x + w <= 97 and y + h <= 97


def test_grabcut_recovers_rectangle():
    img, gt = scene(bg=(230, 230, 210))
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    out = segment_grabcut(img, gt, SEG["s2"])
    assert iou(out, gt) > 0.9


# ---------------------------------------------------------------- S3
@pytest.mark.skipif(not (PROJECT_ROOT / SEG["s3"]["model"]).exists(), reason="U²-Net model not downloaded")
def test_u2netp_runs_and_finds_object():
    from shelfready.segment.learned import segment_learned
    img, gt = scene(size=320)
    out = segment_learned(img, SEG["s3"])
    assert out.shape == gt.shape and iou(out, gt) > 0.7


# ---------------------------------------------------------------- confidence
def test_solidity_of_rectangle_is_one():
    _, gt = scene()
    assert shape_features(gt)["solidity"] == pytest.approx(1.0, abs=0.02)


def test_confidence_high_when_methods_agree_low_when_not():
    _, gt = scene()
    other = np.zeros_like(gt)
    other[0:60, 0:60] = 255
    assert mask_confidence(gt, [gt, gt])["score"] > 0.95
    assert mask_confidence(gt, [other])["score"] < 0.2


def test_confidence_zero_for_empty_mask():
    assert mask_confidence(np.zeros((50, 50), np.uint8), [])["score"] == 0.0
