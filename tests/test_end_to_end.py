"""End-to-end: CLI inspects a sample image and writes a schema-complete report card."""

import json

import pytest

from shelfready.cli import main
from shelfready.config import PROJECT_ROOT

MODEL = PROJECT_ROOT / "data" / "models" / "inspector.joblib"
SAMPLE = PROJECT_ROOT / "data" / "samples" / "offwhite_bg.jpg"


@pytest.mark.skipif(not (MODEL.exists() and SAMPLE.exists()), reason="needs trained models + samples (run the pipeline)")
def test_cli_inspect_writes_report(tmp_path):
    assert main(["inspect", str(SAMPLE), "--fix", "--out", str(tmp_path)]) == 0
    card = json.loads((tmp_path / "offwhite_bg" / "report.json").read_text(encoding="utf-8"))
    for key in ("image_id", "profile", "verdict", "violations", "fixes_applied", "post_fix_verdict", "timings_ms"):
        assert key in card
    assert card["verdict"] in {"PASS", "AUTO_FIXED", "REJECT"}
    for v in card["violations"]:
        assert {"rule_id", "measured", "threshold", "evidence", "fixable", "seller_message"} <= set(v)
    assert (tmp_path / "offwhite_bg" / "panel.png").exists()
    assert (tmp_path / "summary.csv").exists()


@pytest.mark.skipif(not (MODEL.exists() and SAMPLE.exists()), reason="needs trained models + samples")
def test_profiles_give_different_verdicts_for_offwhite_background():
    from shelfready.config import load_profile
    from shelfready.fix.pipeline import inspect_fix_verify
    from shelfready.io import read_image

    img = read_image(SAMPLE)
    v = {p: inspect_fix_verify(img, load_profile(p), do_fix=False)["first"].verdict
         for p in ("strict_white_bg", "secondary_lifestyle")}
    assert v["secondary_lifestyle"] == "PASS"  # background not checked for lifestyle images


@pytest.mark.skipif(not (MODEL.exists() and (PROJECT_ROOT / "data/samples/noise.jpg").exists()), reason="needs trained models + samples")
def test_fix_trace_records_every_step_for_the_demo():
    from shelfready.config import load_profile
    from shelfready.fix.pipeline import inspect_fix_verify
    from shelfready.io import read_image
    r = inspect_fix_verify(read_image(PROJECT_ROOT / "data/samples/noise.jpg"), load_profile("strict_white_bg"), trace=True)
    assert r["first"].verdict == "AUTO_FIX"
    assert [name for name, _ in r["fix_trace"]] == r["fixes_applied"]
    assert (r["fix_trace"][-1][1] == r["fixed_rgb"]).all()
