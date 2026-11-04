"""Record library versions so every results file says what produced it."""

from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

TRACKED = [
    "numpy", "opencv-python", "scikit-image", "scipy", "pandas", "scikit-learn",
    "lightgbm", "torch", "torchvision", "matplotlib", "pyyaml",
]


def library_versions() -> dict[str, str]:
    """Installed version of each tracked library ('not installed' if missing)."""
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in TRACKED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def run_metadata(seed: int | None = None) -> dict[str, object]:
    """Header block to embed in every results JSON."""
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "versions": library_versions(),
    }
