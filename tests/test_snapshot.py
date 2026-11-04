"""Tests for scripts/update_results_snapshot.py."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("snap", ROOT / "scripts" / "update_results_snapshot.py")
snap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snap)


def _guide(tmp_path):
    g = tmp_path / "GUIDE.md"
    g.write_text(f"# G\n{snap.START}\nold\n{snap.END}\nafter\n", encoding="utf-8")
    return g


def test_empty_results_says_not_run_yet(tmp_path):
    g = _guide(tmp_path)
    snap.update_guide(g, snap.build_snapshot(tmp_path))
    text = g.read_text(encoding="utf-8")
    assert "not run yet" in text and "old" not in text and "after" in text


def test_numbers_come_from_results_files(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "x.json").write_text(json.dumps({"meta": {"seed": 1}, "iou": 0.8123456}), encoding="utf-8")
    out = snap.build_snapshot(res)
    assert "results/x.json" in out and "0.8123" in out and "seed" not in out


def test_real_guide_has_markers_and_ten_sections():
    text = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    assert snap.START in text and snap.END in text
    for n in range(1, 11):
        assert f"\n## {n}." in text
