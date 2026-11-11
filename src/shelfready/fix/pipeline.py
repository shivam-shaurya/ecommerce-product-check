"""Auto-fix + re-verify.

Order (and why):
  0. JPEG deblocking (mild only)                   (first: block edges fool every later estimate, and
                                                    sharpening would amplify them; needs the original 8×8 grid)
  1. border → paint the detected frame white      (a frame corrupts every later estimate)
  2. white balance from the background            (must run BEFORE background whitening: it needs the
                                                    original background as its white reference)
  3. background whitening                          (only with a confident mask)
  4. tone: exposure (gamma) / contrast (stretch)   (on the product; needs correct colours first)
  5. denoise                                       (before sharpening, otherwise sharpening amplifies noise)
  6. sharpen (mild blur only)
  7. reframe                                       (geometry last among same-size steps)
  8. upscale                                       (last: every other step works on fewer pixels)
then the fixed image is inspected again; the final verdict is AUTO_FIXED only if it now passes.
"""

from __future__ import annotations

import cv2
import numpy as np

from shelfready.config import load_config
from shelfready.fix.background import whiten_background
from shelfready.fix.deblock import deblock
from shelfready.fix.denoise import auto_denoise
from shelfready.fix.geometry import reframe, upscale
from shelfready.fix.sharpen import amount_from_deficit, unsharp_mask
from shelfready.fix.tone import contrast_stretch, gamma_correct
from shelfready.fix.white_balance import white_patch_background
from shelfready.inspect import Inspection, inspect, jpeg_rule, load_bundle


def apply_fixes(ins: Inspection, profile: dict, bundle: dict | None = None,
                trace: list | None = None) -> tuple[np.ndarray, list[str]]:
    """Apply the fixes for every fixable violation, in the order above. Returns (fixed RGB, fixes applied).
    If `trace` is a list, (step name, image after that step) is appended after every step (for the demo)."""
    cfg = load_config()["fix"]
    bundle = bundle or load_bundle()
    tg = bundle["targets"]
    f = ins.features
    todo = {v["code"] for v in ins.violations if v["fixable"]}
    rgb, mask = ins.wi.rgb.copy(), ins.mask.copy()
    bg = ins.artefacts["regions"].background
    applied = []

    def done(name: str) -> None:
        applied.append(name)
        if trace is not None:
            trace.append((name, rgb.copy()))

    if "D11" in todo:
        method = jpeg_rule()["deblock_method"]
        if ins.wi.scale < 1.0 and method.startswith("grid"):
            method = "bilateral"  # the working copy was resized: the 8×8 grid no longer lines up
        rgb = deblock(rgb, method, int(f["jpeg_phase_x"]), int(f["jpeg_phase_y"]))
        done(f"deblock_{method}")
    if "D10" in todo:
        w = int(round(f["border_width_mean"])) + 2
        rgb[:w], rgb[-w:], rgb[:, :w], rgb[:, -w:] = 255, 255, 255, 255
        mask[:w], mask[-w:], mask[:, :w], mask[:, -w:] = 0, 0, 0, 0
        bg = bg.copy()
        bg[:w], bg[-w:], bg[:, :w], bg[:, -w:] = True, True, True, True
        done("border_removal")
    if "D05" in todo:
        rgb = white_patch_background(rgb, bg)
        done("white_balance_background_reference")
    if "D06" in todo:
        rgb = whiten_background(rgb, mask, cfg["bg_erode_px"], cfg["bg_feather_sigma"])
        done("background_whitening")
    if "D03" in todo:
        rgb = gamma_correct(rgb, mask, tg["exp_p95_product"], tg["exp_p5_product"])
        done("gamma_exposure")
    if "D04" in todo:
        rgb = contrast_stretch(rgb, mask, tg["con_p5_95_product"])
        done("contrast_stretch")
    if "D02" in todo:
        rgb, kind = auto_denoise(rgb, f["noise_sigma_bg"], f["noise_impulse_bg"])
        done(f"denoise_{kind}")
    if "D01" in todo:
        amt = max(amount_from_deficit(f["sharp_lapvar_edge"], tg["sharp_lapvar_edge"]), 0.8)
        rgb = unsharp_mask(rgb, amt)
        done("unsharp_mask")
    if "D07" in todo:
        rgb, mask = reframe(rgb, mask, max(rgb.shape[:2]), cfg["reframe_fill"])
        done("reframe")
    if "D08" in todo:
        target = profile["resolution"]["min_longest_side"]
        target = max(target, 1024)
        rgb = upscale(rgb, target, cfg["upscale_method"])
        done(f"upscale_{cfg['upscale_method']} (upscaled — limited detail)")
    return rgb, applied


def inspect_fix_verify(rgb_original: np.ndarray, profile: dict, do_fix: bool = True, trace: bool = False) -> dict:
    """Inspect; if AUTO_FIX, fix and re-inspect. Final verdict: PASS, AUTO_FIXED or REJECT.
    trace=True also returns "fix_trace": [(step name, image after the step), ...] for the demo."""
    bundle = load_bundle()
    first = inspect(rgb_original, profile, bundle)
    out = {"first": first, "fixed_rgb": None, "fixes_applied": [], "second": None, "final_verdict": first.verdict,
           "fix_trace": []}
    if first.verdict != "AUTO_FIX" or not do_fix:
        return out
    steps: list | None = [] if trace else None
    fixed, applied = apply_fixes(first, profile, bundle, steps)
    second = inspect(fixed, profile, bundle)
    out.update(fixed_rgb=fixed, fixes_applied=applied, second=second, fix_trace=steps or [],
               final_verdict="AUTO_FIXED" if second.verdict == "PASS" else "REJECT")
    return out
