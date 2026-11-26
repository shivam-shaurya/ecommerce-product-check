"""Shared helpers for the submission builders: template rendering from facts.json, HTML → PDF, page count.

Template syntax (the ONLY way a number may enter a document):
    {{decision.methods.M1.macro_f1|.3f}}      Python format spec
    {{decision.methods.M1.defect_recall|pct1}} percentage with 1 decimal (0.875 → 87.5%)  (pct0, pct1, pct2)
    {{runtime.images_per_minute|.0f}}
    {{id.name}} {{id.roll}} {{id.institute}} {{id.prefix}}   identity (submission/identity.json)
    {{file:build/fig_flowchart.png}}           absolute file:// URL of a file under submission/ (for <img src>)
    {{rootfile:reports/figures/seg_steps.png}} absolute file:// URL of a file under the project root
A missing key raises KeyError: a document can never silently show a stale or invented number.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submission"
BUILD = SUB / "build"
CHROME_CANDIDATES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                     r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
TOKEN = re.compile(r"\{\{\s*([^{}|]+?)\s*(?:\|\s*([^{}]+?)\s*)?\}\}")


def load_facts() -> dict:
    facts = json.loads((BUILD / "facts.json").read_text(encoding="utf-8"))
    ident = json.loads((SUB / "identity.json").read_text(encoding="utf-8"))
    ident["prefix"] = f"{ident['name'].replace(' ', '')}_{ident['roll']}_"
    for k, v in ident.items():
        facts[f"id.{k}"] = v
    return facts


def fmt(value, spec: str | None) -> str:
    if spec is None:
        return str(value)
    if spec.startswith("pct"):
        return f"{float(value) * 100:.{int(spec[3:] or 0)}f}%"
    return format(value, spec)


def render(text: str, facts: dict | None = None) -> str:
    """Replace every {{key|spec}} token; raise on unknown keys."""
    facts = facts or load_facts()

    def sub(m: re.Match) -> str:
        key, spec = m.group(1), m.group(2)
        if key.startswith("file:"):
            return (SUB / key[5:]).resolve().as_uri()
        if key.startswith("rootfile:"):
            return (ROOT / key[9:]).resolve().as_uri()
        if key not in facts:
            raise KeyError(f"unknown fact '{key}' (run: python submission/tools/facts.py --grep <text>)")
        return fmt(facts[key], spec)

    return TOKEN.sub(sub, text)


def chrome() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).exists():
            return c
    raise FileNotFoundError("Chrome/Edge not found")


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    """Print with headless Chrome. Page size and margins come from the document's own @page CSS."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([chrome(), "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=8000", "--allow-file-access-from-files",
                    f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)


def pdf_pages(pdf_path: Path) -> int:
    from pypdf import PdfReader
    return len(PdfReader(str(pdf_path)).pages)


def pdf_text(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader
    return [p.extract_text() or "" for p in PdfReader(str(pdf_path)).pages]


def build_html(template: Path, out_html: Path) -> Path:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render(template.read_text(encoding="utf-8")), encoding="utf-8")
    return out_html


def pdf_to_pngs(pdf_path: Path, out_dir: Path, scale: float = 1.6) -> list[Path]:
    """Render every PDF page to PNG (for visual layout checks). Needs pypdfium2 (dev-only helper)."""
    import pypdfium2 as pdfium
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(str(pdf_path))
    paths = []
    for i in range(len(pdf)):
        p = out_dir / f"{pdf_path.stem}_p{i + 1}.png"
        pdf[i].render(scale=scale).to_pil().save(p)
        paths.append(p)
    return paths


if __name__ == "__main__":  # python submission/tools/common.py <pdf>  → page PNGs in submission/build/preview/
    import sys
    for p in pdf_to_pngs(Path(sys.argv[1]), BUILD / "preview"):
        print(p)
