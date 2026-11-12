"""Build the presenter's demo script PDF: submission/src/demo_script.html -> submission/build/demo_script.pdf.

Usage: python submission/tools/build_demo_script.py
"""

from __future__ import annotations

import shutil

from common import BUILD, ROOT, SUB, build_html, html_to_pdf, pdf_pages

html = build_html(SUB / "src" / "demo_script.html", BUILD / "demo_script.html")
pdf = BUILD / "demo_script.pdf"
html_to_pdf(html, pdf)
shutil.copy2(pdf, ROOT / "docs" / "DEMO_SCRIPT.pdf")
print(f"{pdf} ({pdf_pages(pdf)} pages) -> also docs/DEMO_SCRIPT.pdf")
