"""Configuration loading, profile merging and global seeding."""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
PROFILE_DIR = CONFIG_DIR / "profiles"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return it as a dict (empty dict for an empty file)."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `base` with `override` merged in recursively (override wins)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def list_profiles() -> list[str]:
    """Names of all marketplace profiles in configs/profiles/."""
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))


def load_profile(name: str) -> dict[str, Any]:
    """Load one marketplace profile by name (e.g. 'strict_white_bg')."""
    path = PROFILE_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown profile '{name}'. Available: {list_profiles()}")
    return load_yaml(path)


def load_config(
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load default.yaml + defects.yaml + the chosen profile into one dict.

    The result has keys from default.yaml plus `defects` and `profile`.
    `overrides` (e.g. from tests or CLI flags) are merged last.
    """
    cfg = load_yaml(config_path or CONFIG_DIR / "default.yaml")
    cfg["defects"] = load_yaml(CONFIG_DIR / "defects.yaml")
    cfg["profile"] = load_profile(profile or cfg.get("default_profile", "strict_white_bg"))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Absolute path for an entry in cfg['paths'] (relative to the project root)."""
    return PROJECT_ROOT / cfg["paths"][key]


def manifest(name: str, quick: bool = False) -> Path:
    """Path of a dataset manifest. --quick runs use the *_quick variants written by build_dataset.py --quick
    (clean, synthetic); finegrain and the real holdout are always complete."""
    if quick and name in ("clean", "synthetic", "curation"):
        name = f"{name}_quick"
    return PROJECT_ROOT / "data" / "manifests" / f"{name}.csv"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
