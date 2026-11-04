"""Tests for image I/O, the working copy and the CLI."""

import numpy as np

from shelfready.cli import main
from shelfready.io import make_working_copy, read_image, write_image


def test_write_read_roundtrip(tmp_path):
    img = np.zeros((10, 20, 3), np.uint8)
    img[..., 0] = 255  # pure red in RGB
    p = tmp_path / "red.png"
    write_image(p, img)
    back = read_image(p)
    assert back.shape == (10, 20, 3)
    assert np.array_equal(back, img)  # PNG is lossless and channel order is preserved


def test_working_copy_downscales_and_records_scale():
    img = np.full((500, 2048, 3), 255, np.uint8)
    w = make_working_copy(img, 1024)
    assert max(w.rgb.shape[:2]) == 1024
    assert w.scale == 0.5
    assert w.original.shape == img.shape


def test_working_copy_never_upscales():
    img = np.full((100, 200, 3), 255, np.uint8)
    w = make_working_copy(img, 1024)
    assert w.scale == 1.0 and w.rgb.shape == img.shape


def test_pure_white_is_L100_a0_b0():
    w = make_working_copy(np.full((4, 4, 3), 255, np.uint8))
    lab = w.lab
    assert np.allclose(lab[..., 0], 100, atol=0.5)
    assert np.allclose(lab[..., 1:], 0, atol=0.5)


def test_cli_help_and_profiles(capsys):
    assert main([]) == 0
    assert "ShelfReady" in capsys.readouterr().out
    assert main(["profiles"]) == 0
    assert "strict_white_bg" in capsys.readouterr().out
