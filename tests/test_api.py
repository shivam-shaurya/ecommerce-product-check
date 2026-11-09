"""HTTP API: health, profiles, error handling, and one real inspection (skipped without trained models)."""

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from shelfready.api import app  # noqa: E402
from shelfready.config import PROJECT_ROOT  # noqa: E402

client = TestClient(app)
HAVE_MODELS = (PROJECT_ROOT / "data/models/inspector.joblib").exists() and \
    (PROJECT_ROOT / "data/models/u2netp.onnx").exists()


def _png(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_profiles_lists_all_with_checks():
    r = client.get("/profiles").json()
    assert {"strict_white_bg", "fashion_catalog", "secondary_lifestyle"} <= set(r)
    assert "D11" in r["strict_white_bg"]["checks"]


def test_unknown_profile_is_404():
    r = client.post("/inspect?profile=nope", files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 404


def test_undecodable_upload_is_400():
    r = client.post("/inspect", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400


@pytest.mark.skipif(not HAVE_MODELS, reason="trained models not present (run scripts/run_all.py --quick)")
def test_inspect_returns_report_card_with_images():
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (360, 360), (40, 90, 160), -1)
    r = client.post("/inspect?include_images=true", files={"file": ("box.png", _png(img), "image/png")})
    assert r.status_code == 200
    card = r.json()
    assert card["verdict"] in {"PASS", "AUTO_FIXED", "REJECT"}
    assert card["image_id"] == "box"
    assert "mask" in card["images_png_base64"]
    assert all(v["rule_id"] for v in card["violations"])
