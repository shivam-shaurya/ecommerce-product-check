"""Turn (true or predicted) defects + severities into a PASS / AUTO_FIX / REJECT verdict for a profile."""

from __future__ import annotations

CODES = [f"D{i:02d}" for i in range(1, 11)]
NAMES = {"D01": "BLUR", "D02": "NOISE", "D03": "EXPOSURE", "D04": "LOW_CONTRAST", "D05": "COLOR_CAST",
         "D06": "NON_WHITE_BG", "D07": "FRAMING", "D08": "LOW_RES", "D09": "TEXT_WATERMARK", "D10": "BORDER",
         "D11": "JPEG_ARTEFACTS"}  # D11: calibrated rule outside CODES (not in the trained model / synthetic set)
VERDICTS = ["PASS", "AUTO_FIX", "REJECT"]


def violations(severities: dict[str, int], profile: dict) -> dict[str, int]:
    """Defects that count as violations under this profile (enforced and at/above min severity)."""
    checks = profile["checks"]
    return {c: int(s) for c, s in severities.items()
            if c in checks and checks[c]["enforce"] and int(s) >= checks[c]["min_sev"]}


def verdict(severities: dict[str, int], profile: dict, cutoff: bool = False) -> str:
    """PASS if no violation; REJECT if any violation is beyond its fixable severity (or the product is cut off);
    otherwise AUTO_FIX."""
    v = violations(severities, profile)
    if not v:
        return "PASS"
    checks = profile["checks"]
    if cutoff and "D07" in v:
        return "REJECT"
    if any(s > checks[c]["fix_max_sev"] for c, s in v.items()):
        return "REJECT"
    return "AUTO_FIX"
