"""Tests for config loading, profile merging and seeding."""

import random

import numpy as np
import pytest

from shelfready.config import deep_merge, list_profiles, load_config, load_profile, set_seed


def test_default_config_loads():
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["profile"]["name"] == "strict_white_bg"
    assert set(cfg["defects"]["defects"]) >= {f"D{i:02d}" for i in range(1, 11)}


def test_split_ratios_sum_to_one():
    s = load_config()["split"]
    assert s["train"] + s["val"] + s["test"] == pytest.approx(1.0)


def test_defect_mix_sums_to_one():
    m = load_config()["defects"]["mix"]
    assert sum(m.values()) == pytest.approx(1.0)


def test_all_three_profiles_exist_and_are_labelled_illustrative():
    names = list_profiles()
    assert {"strict_white_bg", "fashion_catalog", "secondary_lifestyle"} <= set(names)
    for n in names:
        assert "Illustrative" in load_profile(n)["note"]


def test_text_is_never_auto_fixed_in_any_profile():
    for n in list_profiles():
        fp = load_profile(n)["fix_policy"]
        assert "TEXT_WATERMARK" in fp["never_fix"]
        assert "TEXT_WATERMARK" not in fp["auto_fix"]


def test_unknown_profile_raises():
    with pytest.raises(FileNotFoundError):
        load_profile("no_such_profile")


def test_deep_merge_overrides_nested_without_mutating():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_merge(base, {"a": {"b": 9}})
    assert out == {"a": {"b": 9, "c": 2}, "d": 3}
    assert base["a"]["b"] == 1


def test_overrides_applied():
    cfg = load_config(overrides={"seed": 7, "preprocess": {"working_longest_side": 256}})
    assert cfg["seed"] == 7 and cfg["preprocess"]["working_longest_side"] == 256


def test_set_seed_is_reproducible():
    set_seed(123)
    a = (random.random(), np.random.rand())
    set_seed(123)
    b = (random.random(), np.random.rand())
    assert a == b
