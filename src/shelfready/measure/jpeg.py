"""D11 JPEG compression artefacts: blockiness on the 8×8 DCT grid.

DIP concept: JPEG quantises each 8×8 block's DCT coefficients independently, so at low quality the blocks
stop matching at their borders. That shows up as a jump in the luminance gradient every 8 pixels.

Measure (no reference needed): take the mean absolute horizontal difference |I(x+1) − I(x)| per column
and fold it by x mod 8 → 8 "phase" means (same vertically). On a JPEG grid one phase is much stronger
than the rest. Score per axis = strongest phase / second-strongest phase:
  * offset-invariant: a cropped JPEG has its grid at another phase, the max still finds it;
  * ≈ 1 for natural images (all phases alike);
  * ≈ 1 for 2×/4× nearest-neighbour upscales (their periodicity hits 2 or 4 phases equally, so the
    second-strongest is as strong as the strongest) — a plain max/median ratio would flag those.
Blockiness = mean of the horizontal and vertical scores. Measured on the ORIGINAL upload: resizing to the
working size would smear the grid.
"""

from __future__ import annotations

import cv2
import numpy as np

EPS = 0.05  # grey levels: keeps flat (all-white) images at ratio ≈ 1 instead of 0/0


def phase_profile(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean |gradient| folded by position mod 8: (8 column phases, 8 row phases).
    Phase p = difference between pixel p and p+1 inside each 8-pixel period (JPEG boundary: p = 7)."""
    g = gray.astype(np.float32)
    col = np.abs(np.diff(g, axis=1)).mean(axis=0)
    row = np.abs(np.diff(g, axis=0)).mean(axis=1)
    fold = lambda v: np.array([v[p::8].mean() if v[p::8].size else 0.0 for p in range(8)])  # noqa: E731
    return fold(col), fold(row)


def _ratio(ph: np.ndarray) -> float:
    s = np.sort(ph)[::-1]
    return float((s[0] + EPS) / (s[1] + EPS))


def blockiness_map(gray: np.ndarray, phase_x: int, phase_y: int) -> np.ndarray:
    """Evidence map, same size as `gray`: per 8×8 block on the detected grid, the mean jump across its
    right and bottom grid lines divided by the mean gradient inside it (≈ 1 = no visible block edge)."""
    g = gray.astype(np.float32)
    out = np.ones(g.shape, np.float32)
    ox, oy = (phase_x + 1) % 8, (phase_y + 1) % 8  # first pixel of a block on the detected grid
    gc = g[oy:, ox:]
    H, W = (gc.shape[0] - 1) // 8 * 8, (gc.shape[1] - 1) // 8 * 8
    if H < 8 or W < 8:
        return out
    dx = np.abs(np.diff(gc[:H, : W + 1], axis=1)).reshape(H // 8, 8, W // 8, 8)  # boundary at last column
    dy = np.abs(np.diff(gc[: H + 1, :W], axis=0)).reshape(H // 8, 8, W // 8, 8)  # boundary at last row
    edge = (dx[:, :, :, 7].mean(axis=1) + dy[:, 7, :, :].mean(axis=2)) / 2
    inner = (dx[:, :, :, :7].mean(axis=(1, 3)) + dy[:, :7, :, :].mean(axis=(1, 3))) / 2
    r = (edge + 1.0) / (inner + 1.0)
    out[oy: oy + H, ox: ox + W] = np.repeat(np.repeat(r, 8, axis=0), 8, axis=1)
    return out


# ---------------------------------------------------------------- DCT-domain quality estimate
# Second, content-independent measure. A decoded JPEG still remembers its quantisation: on the right 8×8
# grid, each DCT coefficient is (up to pixel rounding) an integer multiple of its quantisation step Q.
# Estimating Q for a few low-frequency coefficients and dividing by the standard IJG luminance table gives
# the libjpeg quality scale, i.e. an estimated JPEG quality 0–100 — a number a seller understands.
_N = np.arange(8)
DCT8 = np.sqrt(2 / 8) * np.cos((2 * _N[None, :] + 1) * _N[:, None] * np.pi / 16)  # orthonormal 8-pt DCT-II
DCT8[0] /= np.sqrt(2)                                                            # = the JPEG FDCT
LUMA_Q50 = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                     [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                     [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                     [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.float32)
COEFFS = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]  # DC matters: heavy JPEG keeps little else
Q_CANDIDATES = np.arange(1, 256)


def _blocks(y: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """8×8 blocks with top-left corners (ys[i], xs[i]) → (n, 8, 8)."""
    return y[ys[:, None, None] + _N[None, :, None], xs[:, None, None] + _N[None, None, :]]


def _dct(blocks: np.ndarray) -> np.ndarray:
    return np.einsum("ux,nxy,vy->nuv", DCT8, blocks - 128.0, DCT8, optimize=True)


def _step(c: np.ndarray, min_n: int = 15, agree: float = 0.7, q_max: int = 255) -> float:
    """Largest Q such that the coefficients with |c| ≥ Q/2 sit on multiples of Q (mean cos(2πc/Q) ≥ agree).
    NaN if fewer than `min_n` values are clearly non-zero (|c| ≥ 4, far above the ≈0.2 rounding noise):
    a coefficient the quantiser zeroed almost everywhere carries no evidence either way.
    Vectorised over all candidate Q at once (n × Q matrix)."""
    a = np.abs(c)
    if (a >= 4).sum() < min_n:
        return np.nan
    q = Q_CANDIDATES[1:q_max].astype(np.float32)
    use = a[:, None] >= q[None, :] / 2                        # which coefficients each Q is tested on
    n = use.sum(axis=0)
    e = (np.cos(2 * np.pi * c[:, None] / q[None, :]) * use).sum(axis=0) / np.maximum(n, 1)
    good = (n >= min_n) & (e >= agree)
    # stop at the first Q with too few coefficients (as the definition says), then take the largest good Q
    stop = np.argmax(n < min_n) if (n < min_n).any() else len(q)
    good[stop:] = False
    return float(q[good].max()) if good.any() else 1.0


def _valid(x: np.ndarray, y: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Blocks that can carry quantisation evidence: NO clipped channel — a clipped R, G or B value means the
    decoded Y is no longer the Y the encoder quantised. Flat blocks are kept: heavy JPEG flattens blocks to
    their DC term, so a texture requirement would discard exactly the worst images."""
    rgb = np.stack([_blocks(x[..., k], ys, xs) for k in range(3)]) if x.ndim == 3 else _blocks(x, ys, xs)[None]
    unclipped = (rgb.min(axis=(0, 2, 3)) > 0) & (rgb.max(axis=(0, 2, 3)) < 255)
    return unclipped


def estimate_quality(rgb: np.ndarray, max_blocks: int = 3000, seed: int = 0) -> dict:
    """Estimated JPEG quality (≈96 = no evidence of quantisation; NaN = not enough usable blocks to tell),
    quantisation scale, grid alignment strength and the number of blocks used."""
    x = rgb.astype(np.float32)
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2] if x.ndim == 3 else x  # JPEG's Y
    h, w = y.shape
    nan = {"jpeg_quality_est": np.nan, "jpeg_qscale": np.nan, "jpeg_grid_strength": np.nan, "jpeg_n_blocks": 0}
    if h < 24 or w < 24:
        return nan
    gy, gx = np.meshgrid(np.arange(0, h - 15, 8), np.arange(0, w - 15, 8), indexing="ij")
    ys, xs = gy.ravel(), gx.ravel()
    ok = _valid(x, y, ys, xs)
    ys, xs = ys[ok], xs[ok]
    if ys.size < 30:
        return {**nan, "jpeg_n_blocks": int(ys.size)}
    # identical blocks (a uniform background) count once: one repeated value would "agree" with any Q
    # that happens to divide it
    _, first = np.unique(np.round(_blocks(y, ys, xs).reshape(ys.size, -1), 1), axis=0, return_index=True)
    ys, xs = ys[np.sort(first)], xs[np.sort(first)]
    if ys.size < 30:
        return {**nan, "jpeg_n_blocks": int(ys.size)}
    rng = np.random.default_rng(seed)
    if ys.size > max_blocks:
        pick = rng.choice(ys.size, max_blocks, replace=False)
        ys, xs = ys[pick], xs[pick]
    # grid alignment: the quantiser rounds many AC coefficients to exactly 0, but only on the true grid.
    # Score each of the 64 offsets by the share of near-zero AC coefficients (|c| < 0.6, above the ≈0.2
    # rounding noise). A share (not the mean energy) is not dominated by a few strong edges.
    sub = rng.choice(ys.size, min(ys.size, 800), replace=False)
    zero = np.empty((8, 8))
    ac = np.ones((8, 8), bool)
    ac[0, 0] = False
    for oy in range(8):
        for ox in range(8):
            c = _dct(_blocks(y, ys[sub] + oy, xs[sub] + ox))[:, ac]
            zero[oy, ox] = (np.abs(c) < 0.6).mean()
    dy, dx = np.unravel_index(np.argmax(zero), zero.shape)
    # strength: how much more "quantised" the best offset looks than a typical one (≈1 = no grid)
    strength = float((1 - np.median(zero)) / max(1 - zero[dy, dx], 1e-6))
    ys, xs = ys + dy, xs + dx
    ys, xs = ys[_valid(x, y, ys, xs)], xs[_valid(x, y, ys, xs)]  # re-check clipping on the shifted blocks
    if ys.size < 30:
        return {**nan, "jpeg_grid_strength": strength, "jpeg_n_blocks": int(ys.size)}
    c = _dct(_blocks(y, ys, xs))
    scales = [_step(c[:, u, v]) / LUMA_Q50[u, v] for u, v in COEFFS]
    if not np.isfinite(scales).any():
        return {**nan, "jpeg_grid_strength": strength, "jpeg_n_blocks": int(ys.size)}
    s = float(np.nanmedian(scales))  # informative coefficients only (uninformative ones are NaN)
    q = 100 - 50 * s if s <= 1 else 50 / s  # inverse of the libjpeg quality → scale mapping
    return {"jpeg_quality_est": float(np.clip(q, 0, 100)), "jpeg_qscale": s, "jpeg_grid_strength": strength,
            "jpeg_n_blocks": int(ys.size), "jpeg_grid_phase_x": int((dx - 1) % 8), "jpeg_grid_phase_y": int((dy - 1) % 8)}


def measure_jpeg(original_rgb: np.ndarray, with_map: bool = False) -> tuple[dict, dict]:
    """Features: jpeg_blockiness (≥ 1; mean of both axes), per-axis scores, the detected grid phase and the
    DCT-domain quality estimate."""
    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY) if original_rgb.ndim == 3 else original_rgb
    px, py = phase_profile(gray)
    rx, ry = _ratio(px), _ratio(py)
    f = {"jpeg_blockiness": (rx + ry) / 2, "jpeg_block_x": rx, "jpeg_block_y": ry,
         "jpeg_phase_x": int(np.argmax(px)), "jpeg_phase_y": int(np.argmax(py))}
    q = estimate_quality(original_rgb)
    if "jpeg_grid_phase_x" in q and q["jpeg_grid_strength"] >= 2.0:  # a clear DCT grid is a more reliable phase than the gradient profile
        f["jpeg_phase_x"], f["jpeg_phase_y"] = q["jpeg_grid_phase_x"], q["jpeg_grid_phase_y"]
    f.update({k: v for k, v in q.items() if not k.startswith("jpeg_grid_phase")})
    art = {"jpeg_map": blockiness_map(gray, f["jpeg_phase_x"], f["jpeg_phase_y"])} if with_map else {}
    return f, art


def is_worse(value: float, limit: float, higher_is_worse: bool) -> bool:
    if value != value:  # NaN: no evidence either way → not flagged
        return False
    return value >= limit if higher_is_worse else value <= limit


def jpeg_severity(features_or_value, rule: dict | None) -> int:
    """0 = not flagged; else 1..3 from the calibrated cut points (rule from results/jpeg_check.json).
    Accepts the feature dict (uses rule['feature']) or the raw value of that feature."""
    if not rule:
        return 0
    v = features_or_value[rule["feature"]] if isinstance(features_or_value, dict) else float(features_or_value)
    hw = rule["higher_is_worse"]
    if not is_worse(v, rule["threshold"], hw):
        return 0
    return 1 + sum(is_worse(v, c, hw) for c in rule["severity_cuts"])
