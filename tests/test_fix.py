"""Fix tests on tiny images with known answers (brief rule 8)."""

import cv2
import numpy as np
import pytest

from shelfready.colorspace import rgb_to_lab
from shelfready.fix.background import whiten_background
from shelfready.fix.denoise import median, nlm
from shelfready.fix.geometry import crop_border, reframe, upscale
from shelfready.fix.sharpen import amount_from_deficit, unsharp_mask
from shelfready.fix.tone import clahe, contrast_stretch, gamma_correct
from shelfready.fix.white_balance import gray_world, white_patch_background


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


@pytest.fixture(scope="module")
def scene():
    img = np.full((200, 200, 3), 255, np.uint8)
    yy, xx = np.mgrid[0:100, 0:100]
    img[50:150, 50:150] = np.stack([60 + xx, 90 + yy // 2, 150 + 0 * xx], -1).astype(np.uint8)
    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, 50:150] = 255
    return img, mask


def test_white_balance_on_tinted_white_patch_restores_neutral(scene):
    img, mask = scene
    tinted = np.clip(img * np.array([1.0, 1.0, 0.85]), 0, 255).astype(np.uint8)  # yellow cast
    out = white_patch_background(tinted, mask == 0)
    lab = rgb_to_lab(out)[mask == 0]
    assert abs(lab[:, 1].mean()) < 1 and abs(lab[:, 2].mean()) < 1  # a*, b* ≈ 0 on the background


def test_gray_world_is_fooled_by_a_coloured_product(scene):
    img, mask = scene  # bluish product on a clean white background (no cast at all)
    out = gray_world(img)
    lab = rgb_to_lab(out)[mask == 0]
    assert np.hypot(lab[:, 1].mean(), lab[:, 2].mean()) > 1  # gray-world invents a cast


def test_background_whitening_makes_background_white_keeps_product(scene):
    img, mask = scene
    grey = img.copy()
    grey[mask == 0] = (180, 200, 160)
    out = whiten_background(grey, mask)
    assert (out[:30, :30] == 255).all()
    assert np.array_equal(out[70:130, 70:130], img[70:130, 70:130])


def test_gamma_brightens_dark_product(scene):
    img, mask = scene
    dark = (255 * (img / 255.0) ** 2.0).astype(np.uint8)
    out = gamma_correct(dark, mask, target_p95=80, target_p5=30)
    assert out[mask > 0].mean() > dark[mask > 0].mean()
    assert (out[:20, :20] == 255).all()


def test_contrast_stretch_restores_spread(scene):
    img, mask = scene
    m = img[mask > 0].mean(axis=0)
    low = img.copy()
    low[mask > 0] = (m + 0.3 * (img[mask > 0] - m)).astype(np.uint8)
    out = contrast_stretch(low, mask, target_spread=float(np.ptp(rgb_to_lab(img)[mask > 0][:, 0])))
    assert out[mask > 0].astype(float).std(axis=0).mean() > 2 * low[mask > 0].astype(float).std(axis=0).mean()


def test_clahe_keeps_shape(scene):
    img, mask = scene
    assert clahe(img, mask).shape == img.shape


def test_median_removes_salt_and_pepper(scene):
    img, _ = scene
    rng = np.random.default_rng(0)
    noisy = img.copy()
    hit = rng.random(img.shape[:2]) < 0.03
    noisy[hit] = 0
    assert psnr(median(noisy), img) > psnr(noisy, img) + 5


def test_nlm_reduces_gaussian_noise(scene):
    img, _ = scene
    rng = np.random.default_rng(0)
    noisy = np.clip(img + rng.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    assert psnr(nlm(noisy, 15), img) > psnr(noisy, img) + 2


def test_unsharp_mask_increases_sharpness(scene):
    img, _ = scene
    blurred = cv2.GaussianBlur(img, (0, 0), 1.5)
    lv = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    assert lv(unsharp_mask(blurred, 1.5)) > lv(blurred)
    assert amount_from_deficit(100, 50) == 0.0 and amount_from_deficit(10, 100) > 0


def test_crop_border_removes_frame():
    img = np.full((100, 100, 3), 255, np.uint8)
    img[:8], img[-8:], img[:, :8], img[:, -8:] = 0, 0, 0, 0
    out, _ = crop_border(img, np.zeros((100, 100), np.uint8), 8)
    assert (out == 255).all()


def test_reframe_hits_target_fill(scene):
    img, mask = scene
    small = np.full((400, 400, 3), 255, np.uint8)
    small[10:110, 10:110] = img[50:150, 50:150]
    m = np.zeros((400, 400), np.uint8)
    m[10:110, 10:110] = 255
    out, mo = reframe(small, m, 400, 0.9)
    ys, xs = np.nonzero(mo)
    assert (xs.max() - xs.min() + 1) / 400 == pytest.approx(0.9, abs=0.01)
    assert abs(xs.mean() - 200) < 3 and abs(ys.mean() - 200) < 3


def test_upscale_never_shrinks():
    img = np.zeros((50, 80, 3), np.uint8)
    assert upscale(img, 160).shape[:2] == (100, 160)
    assert upscale(img, 40).shape == img.shape
