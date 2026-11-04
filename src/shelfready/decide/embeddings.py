"""Frozen CNN embeddings (ResNet-18, ImageNet weights) for M2 / M3.

The network is used as a fixed feature extractor: the 512-number output of its global average
pool describes the whole image. No fine-tuning. Images are resized to 224×224 (whole image, no
crop, so framing and borders stay visible) and normalised with ImageNet statistics.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_backbone():
    import torch
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1  # downloads ~45 MB once to the torch cache
    net = torchvision.models.resnet18(weights=weights)
    net.fc = torch.nn.Identity()  # drop the ImageNet classifier → 512-d embedding
    net.eval()
    return net


_NET = None


def embed_arrays(images: list[np.ndarray], threads: int = 0) -> np.ndarray:
    """(N, 512) embeddings of in-memory RGB images (used at inspection time; network loaded once)."""
    import torch

    global _NET
    if threads:
        torch.set_num_threads(threads)
    if _NET is None:
        _NET = load_backbone()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    xs = [((cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - mean) / std)
          .transpose(2, 0, 1) for im in images]
    with torch.inference_mode():
        return _NET(torch.from_numpy(np.stack(xs))).numpy().astype(np.float32)


def embed_images(paths: list[Path], batch: int = 32, threads: int = 8) -> np.ndarray:
    """(N, 512) float32 embeddings."""
    import torch

    torch.set_num_threads(threads)
    net = load_backbone()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    with torch.inference_mode():
        for i in range(0, len(paths), batch):
            xs = []
            for p in paths[i:i + batch]:
                bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
                # Interpolation to the network's input size (area averaging when shrinking)
                rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                xs.append(((rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1))
            out.append(net(torch.from_numpy(np.stack(xs))).numpy())
    return np.concatenate(out).astype(np.float32)
