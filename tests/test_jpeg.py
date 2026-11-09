"""D11 JPEG artefacts: blockiness, DCT-domain quality estimate, severity rule, deblocking."""

import cv2
import numpy as np
import pytest

from shelfready.fix.deblock import METHODS, _grid_filter_axis, deblock
from shelfready.measure.jpeg import estimate_quality, is_worse, jpeg_severity, measure_jpeg


def _scene(seed: int = 0, size: int = 256) -> np.ndarray:
    """Smooth gradients + soft shapes + mild texture: a stand-in for a product photo (no clipped channels)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.stack([60 + 120 * xx, 70 + 100 * yy, 90 + 80 * (1 - xx) * yy], axis=2)
    for _ in range(6):
        cx, cy, r = rng.uniform(0.2, 0.8, 2).tolist() + [rng.uniform(0.05, 0.2)]
        img += 30 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))[..., None] * rng.uniform(-1, 1, 3)
    img += cv2.GaussianBlur(rng.normal(0, 6, img.shape), (0, 0), 1.0)
    return np.clip(img, 5, 250).astype(np.uint8)


def _jpeg(rgb: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("q", [90, 75, 50, 30, 15])
def test_quality_estimate_recovers_encoder_quality(q):
    est = estimate_quality(_jpeg(_scene(1), q))["jpeg_quality_est"]
    assert abs(est - q) <= 6


def test_quality_estimate_is_offset_invariant():
    img = _jpeg(_scene(2), 30)
    assert abs(estimate_quality(img[3:, 5:])["jpeg_quality_est"] - 30) <= 6


def test_uncompressed_image_shows_no_quantisation():
    assert estimate_quality(_scene(3))["jpeg_quality_est"] > 90


def test_flat_image_gives_no_evidence():
    est = estimate_quality(np.full((128, 128, 3), 255, np.uint8))
    assert np.isnan(est["jpeg_quality_est"])


def test_blockiness_grows_with_compression_and_ignores_upscaling():
    img = _scene(4)
    b = [measure_jpeg(_jpeg(img, q))[0]["jpeg_blockiness"] for q in (95, 30, 5)]
    assert b[0] < b[1] < b[2]
    up = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    assert measure_jpeg(up)[0]["jpeg_blockiness"] < 1.1


def test_blockiness_map_matches_image_size():
    f, art = measure_jpeg(_jpeg(_scene(5, 200), 10), with_map=True)
    assert art["jpeg_map"].shape == (200, 200)
    assert art["jpeg_map"].max() > 1.5


def test_severity_rule_both_directions_and_nan():
    low = {"feature": "jpeg_quality_est", "higher_is_worse": False, "threshold": 50.0, "severity_cuts": [22.0, 9.0]}
    assert [jpeg_severity({"jpeg_quality_est": v}, low) for v in (80, 30, 15, 5)] == [0, 1, 2, 3]
    assert jpeg_severity({"jpeg_quality_est": float("nan")}, low) == 0
    high = {"feature": "jpeg_blockiness", "higher_is_worse": True, "threshold": 1.3, "severity_cuts": [1.6, 2.2]}
    assert [jpeg_severity(v, high) for v in (1.0, 1.4, 1.8, 3.0)] == [0, 1, 2, 3]
    assert jpeg_severity({"jpeg_quality_est": 5}, None) == 0
    assert not is_worse(float("nan"), 1.0, True)


def test_grid_deblock_only_touches_grid_lines():
    img = _jpeg(_scene(6), 10).astype(np.float32)
    out = _grid_filter_axis(img, 7, 20.0, 6.0)  # vertical grid lines only
    changed = np.any(out != img, axis=2)
    assert changed.any()
    cols = np.nonzero(changed.any(axis=0))[0] % 8
    assert set(cols.tolist()) <= {6, 7, 0, 1}  # p1, p0 | q0, q1 around each grid line


def test_all_deblock_methods_keep_shape_and_dtype():
    img = _jpeg(_scene(7, 96), 20)
    for m in METHODS:
        out = deblock(img, m, 7, 7)
        assert out.shape == img.shape and out.dtype == np.uint8
    with pytest.raises(ValueError):
        deblock(img, "magic")
