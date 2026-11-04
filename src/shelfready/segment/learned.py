"""S3 — U²-Net salient-object segmentation, run explicitly with onnxruntime.

Every step is visible (no black-box API): resize → normalise with ImageNet statistics →
network → min-max normalise the saliency map → resize back → threshold → clean up.
Weights: U²-Net (Qin et al., 2020, Apache-2.0); ONNX export distributed by the rembg project.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from shelfready.config import PROJECT_ROOT
from shelfready.segment.postprocess import fill_holes, keep_large_components

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics the network was trained with
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ensure_models(models: dict, model_dir: Path) -> None:
    """Download each ONNX model once (cached) and verify the start of its SHA-256 hash."""
    import hashlib
    import urllib.request

    model_dir.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        path = model_dir / f"{name}.onnx"
        if not path.exists():
            print(f"downloading {name}.onnx …")
            urllib.request.urlretrieve(m["url"], path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        if not digest.startswith(m["sha256_prefix"].upper()):
            raise ValueError(f"checksum mismatch for {path}")


@lru_cache(maxsize=4)
def _session(model_path: str):
    import onnxruntime as ort

    path = Path(model_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — call ensure_models() (scripts/eval_segmentation.py does)")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    threads = int(os.environ.get("SHELFREADY_ORT_THREADS", "0"))  # 0 = onnxruntime default (all cores)
    if threads:
        opts.intra_op_num_threads = threads  # 1 thread per worker when evaluating in parallel processes
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def saliency(rgb: np.ndarray, model_path: str, input_size: int = 320) -> np.ndarray:
    """Soft foreground map in [0, 1] at the image's own size."""
    h, w = rgb.shape[:2]
    # Interpolation: the network expects a fixed 320×320 input
    x = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA if max(h, w) > input_size
                   else cv2.INTER_LINEAR).astype(np.float32)
    x = x / max(float(x.max()), 1e-6)
    x = (x - MEAN) / STD  # per-channel standardisation
    x = x.transpose(2, 0, 1)[None]  # HWC → NCHW
    sess = _session(model_path)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)  # min-max normalisation
    # Bilinear interpolation back to the input size
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def segment_learned(rgb: np.ndarray, p: dict, return_steps: bool = False):
    """Threshold the U²-Net saliency map and clean it up like the other methods."""
    sal = saliency(rgb, p["model"], p["input_size"])
    # Thresholding the soft matte at 0.5 → binary mask
    binary = (sal > p["threshold"]).astype(np.uint8) * 255
    mask = fill_holes(keep_large_components(binary, 0.05, 0.002))
    if return_steps:
        return mask, {"saliency": sal, "binary": binary, "filled": mask}
    return mask
