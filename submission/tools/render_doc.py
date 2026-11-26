"""High-quality Markdown to PDF generator for project documentation.

Usage: python submission/tools/render_doc.py <input.md> <output.pdf> --title "Title"
"""

from __future__ import annotations

import argparse
import html as html_lib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

ROOT, SUB, BUILD = common.ROOT, common.SUB, common.BUILD
FACTS = common.load_facts()


def inline_format(text: str) -> str:
    # Escape HTML special chars first, except if already tag
    # Inline code
    parts = []
    # Split by backticks to preserve code spans without markdown formatting
    chunks = text.split("`")
    for i, chunk in enumerate(chunks):
        if i % 2 == 1:
            # Code span
            esc = html_lib.escape(chunk)
            parts.append(f'<code class="inline-code">{esc}</code>')
        else:
            # Normal text
            t = html_lib.escape(chunk)
            # Bold
            t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
            # Italic
            t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
            # Links: [text](url)
            t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<span class="doc-link">\1</span>', t)
            parts.append(t)
    return "".join(parts)


def markdown_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    in_code = False
    code_lang = ""
    code_lines: list[str] = []
    in_table = False
    table_lines: list[str] = []
    in_list = False
    list_tag = ""
    in_blockquote = False
    quote_lines: list[str] = []

    def flush_blockquote():
        nonlocal in_blockquote, quote_lines
        if in_blockquote:
            content = " ".join(quote_lines)
            out.append(f'<blockquote>{inline_format(content)}</blockquote>')
            quote_lines = []
            in_blockquote = False

    def flush_list():
        nonlocal in_list, list_tag
        if in_list:
            out.append(f"</{list_tag}>")
            in_list = False
            list_tag = ""

    def flush_table():
        nonlocal in_table, table_lines
        if not table_lines:
            in_table = False
            return
        # Parse table
        rows = [r.strip() for r in table_lines if r.strip()]
        if len(rows) >= 2:
            headers = [c.strip() for c in rows[0].strip("|").split("|")]
            t_html = ['<div class="table-container"><table><thead><tr>']
            for h in headers:
                t_html.append(f'<th>{inline_format(h)}</th>')
            t_html.append("</tr></thead><tbody>")
            for row in rows[2:]:  # skip separator line
                cells = [c.strip() for c in row.strip("|").split("|")]
                t_html.append("<tr>")
                for c in cells:
                    align = ' class="num"' if re.match(r'^[+-]?\d+(\.\d+)?%?$', c.strip()) else ''
                    t_html.append(f'<td{align}>{inline_format(c)}</td>')
                t_html.append("</tr>")
            t_html.append("</tbody></table></div>")
            out.append("\n".join(t_html))
        table_lines = []
        in_table = False

    for line in lines:
        stripped = line.strip()

        # Code block
        if stripped.startswith("```"):
            flush_list()
            flush_table()
            flush_blockquote()
            if in_code:
                code_text = html_lib.escape("\n".join(code_lines))
                out.append(f'<pre class="code-block"><div class="code-header">{code_lang}</div><code>{code_text}</code></pre>')
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lang = stripped[3:].strip() or "text"
            continue

        if in_code:
            code_lines.append(line)
            continue

        # Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_list()
            flush_blockquote()
            in_table = True
            table_lines.append(stripped)
            continue
        elif in_table:
            flush_table()

        # Blockquote
        if stripped.startswith(">"):
            flush_list()
            in_blockquote = True
            quote_lines.append(stripped[1:].strip())
            continue
        elif in_blockquote:
            flush_blockquote()

        # Headings
        if stripped.startswith("# "):
            flush_list()
            out.append(f'<h1>{inline_format(stripped[2:])}</h1>')
        elif stripped.startswith("## "):
            flush_list()
            out.append(f'<h2>{inline_format(stripped[3:])}</h2>')
        elif stripped.startswith("### "):
            flush_list()
            out.append(f'<h3>{inline_format(stripped[4:])}</h3>')
        elif stripped.startswith("#### "):
            flush_list()
            out.append(f'<h4>{inline_format(stripped[5:])}</h4>')
        elif stripped == "---":
            flush_list()
            out.append('<hr class="divider">')
        # Lists
        elif stripped.startswith(("- ", "* ")):
            if not in_list or list_tag != "ul":
                flush_list()
                in_list = True
                list_tag = "ul"
                out.append("<ul>")
            out.append(f'<li>{inline_format(stripped[2:])}</li>')
        elif re.match(r"^\d+\.\s", stripped):
            if not in_list or list_tag != "ol":
                flush_list()
                in_list = True
                list_tag = "ol"
                out.append("<ol>")
            content = re.sub(r"^\d+\.\s", "", stripped)
            out.append(f'<li>{inline_format(content)}</li>')
        elif not stripped:
            flush_list()
        else:
            flush_list()
            # Check for image: ![alt](path)
            img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
            if img_m:
                alt, src = img_m.group(1), img_m.group(2)
                resolved_src = (ROOT / src).resolve().as_uri() if (ROOT / src).exists() else src
                out.append(f'<div class="doc-image-box"><img src="{resolved_src}" alt="{alt}" class="doc-image"><div class="doc-image-caption">{alt}</div></div>')
            else:
                out.append(f'<p>{inline_format(line)}</p>')

    flush_list()
    flush_table()
    flush_blockquote()
    return "\n".join(out)


def build_full_html(body_html: str, doc_title: str, subtitle: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{doc_title}</title>
<style>
  @page {{
    size: letter;
    margin: 0.75in 0.70in 0.80in 0.70in;
    @top-right {{
      content: "{doc_title}";
      font-size: 8pt;
      color: #888;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    @bottom-center {{
      content: counter(page);
      font-size: 9pt;
      color: #666;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.5;
    color: #1e293b;
    background: #fff;
  }}

  /* Executive Header Banner */
  .doc-header {{
    border-bottom: 2.5pt solid #2563eb;
    padding-bottom: 12pt;
    margin-bottom: 18pt;
  }}

  .institution-badge {{
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.8pt;
    color: #2563eb;
    font-weight: 700;
    margin-bottom: 4pt;
  }}

  .doc-main-title {{
    font-size: 20pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.2;
    margin-bottom: 6pt;
    letter-spacing: -0.3pt;
  }}

  .doc-subtitle {{
    font-size: 10.5pt;
    color: #475569;
    margin-bottom: 8pt;
  }}

  .meta-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 12pt;
    background: #f8fafc;
    border: 1pt solid #e2e8f0;
    border-radius: 6pt;
    padding: 6pt 10pt;
    font-size: 8.5pt;
    color: #334155;
  }}

  .meta-item strong {{
    color: #0f172a;
  }}

  /* Typography */
  h1 {{
    font-size: 15pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 18pt;
    margin-bottom: 8pt;
    padding-bottom: 4pt;
    border-bottom: 1pt solid #e2e8f0;
    break-after: avoid;
  }}

  h2 {{
    font-size: 12.5pt;
    font-weight: 700;
    color: #1e3a8a;
    margin-top: 14pt;
    margin-bottom: 6pt;
    break-after: avoid;
  }}

  h3 {{
    font-size: 10.5pt;
    font-weight: 600;
    color: #1e293b;
    margin-top: 11pt;
    margin-bottom: 4pt;
    break-after: avoid;
  }}

  h4 {{
    font-size: 9.8pt;
    font-weight: 600;
    color: #475569;
    margin-top: 8pt;
    margin-bottom: 3pt;
    break-after: avoid;
  }}

  p {{
    margin-bottom: 7pt;
    text-align: justify;
  }}

  strong {{
    font-weight: 600;
    color: #0f172a;
  }}

  em {{
    font-style: italic;
  }}

  /* Links & Inlines */
  .inline-code {{
    font-family: "JetBrains Mono", Consolas, Menlo, Monaco, "Courier New", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    border: 1pt solid #e2e8f0;
    border-radius: 3pt;
    padding: 1pt 3.5pt;
    color: #0f766e;
  }}

  .doc-link {{
    color: #2563eb;
    text-decoration: none;
    font-weight: 500;
  }}

  /* Lists */
  ul, ol {{
    margin-left: 18pt;
    margin-bottom: 8pt;
  }}

  li {{
    margin-bottom: 3pt;
    text-align: justify;
  }}

  /* Blockquote / Alert Box */
  blockquote {{
    background: #eff6ff;
    border-left: 3.5pt solid #3b82f6;
    padding: 7pt 11pt;
    margin: 9pt 0;
    border-radius: 0 4pt 4pt 0;
    font-size: 9.4pt;
    color: #1e40af;
    line-height: 1.45;
  }}

  /* Tables */
  .table-container {{
    margin: 10pt 0 12pt 0;
    overflow-x: auto;
    break-inside: avoid;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    margin: 0 auto;
    background: #fff;
    border: 1pt solid #cbd5e1;
    border-radius: 4pt;
  }}

  thead {{
    background: #f1f5f9;
  }}

  th {{
    font-weight: 600;
    color: #1e293b;
    border: 1pt solid #cbd5e1;
    padding: 5pt 7pt;
    text-align: left;
    white-space: nowrap;
  }}

  td {{
    border: 1pt solid #e2e8f0;
    padding: 4.5pt 7pt;
    vertical-align: middle;
  }}

  td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}

  tr:nth-child(even) {{
    background: #f8fafc;
  }}

  tr:hover {{
    background: #f1f5f9;
  }}

  /* Code Blocks */
  .code-block {{
    background: #0f172a;
    border-radius: 5pt;
    margin: 9pt 0;
    overflow: hidden;
    break-inside: avoid;
  }}

  .code-header {{
    background: #1e293b;
    color: #94a3b8;
    font-size: 7.6pt;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    padding: 3pt 8pt;
    font-family: Consolas, monospace;
    border-bottom: 1pt solid #334155;
  }}

  .code-block code {{
    display: block;
    padding: 8pt 10pt;
    color: #f8fafc;
    font-family: "JetBrains Mono", Consolas, "Fira Code", monospace;
    font-size: 8.4pt;
    line-height: 1.4;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-all;
  }}

  /* Images */
  .doc-image-box {{
    text-align: center;
    margin: 11pt 0;
    break-inside: avoid;
  }}

  .doc-image {{
    max-width: 96%;
    height: auto;
    border-radius: 4pt;
    border: 1pt solid #cbd5e1;
    box-shadow: 0 1pt 3pt rgba(0,0,0,0.06);
  }}

  .doc-image-caption {{
    font-size: 8.2pt;
    color: #64748b;
    margin-top: 4pt;
    font-style: italic;
  }}

  .divider {{
    border: none;
    border-top: 1pt solid #e2e8f0;
    margin: 14pt 0;
  }}
</style>
</head>
<body>

<div class="doc-header">
  <div class="institution-badge">{FACTS["id.institute"]} &bull; {FACTS["id.course"]}</div>
  <h1 class="doc-main-title">{doc_title}</h1>
  <div class="doc-subtitle">{subtitle}</div>
  <div class="meta-grid">
    <div class="meta-item"><strong>Author:</strong> {FACTS["id.name"]} ({FACTS["id.roll"]})</div>
    <div class="meta-item"><strong>Project Code:</strong> {FACTS["id.project_code"]}</div>
    <div class="meta-item"><strong>Date:</strong> November 2026</div>
    <div class="meta-item"><strong>Status:</strong> Completed & Verified</div>
  </div>
</div>

<div class="doc-content">
{body_html}
</div>

</body>
</html>
"""


def render_file(src_md: Path, dst_pdf: Path, title: str, subtitle: str) -> int:
    text = src_md.read_text(encoding="utf-8")
    body_html = markdown_to_html(text)
    full_html = build_full_html(body_html, title, subtitle)

    html_file = dst_pdf.with_suffix(".html")
    html_file.write_text(full_html, encoding="utf-8")
    print(f"Generated HTML at {html_file}")

    common.html_to_pdf(html_file, dst_pdf)
    pages = common.pdf_pages(dst_pdf)
    print(f"Rendered {dst_pdf.name}: {pages} pages ({dst_pdf.stat().st_size / 1024:.1f} KB)")
    return pages


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", action="store_true")
    ap.add_argument("--dataset", action="store_true")
    a = ap.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)

    # 1. Full Implementation Guide / Report
    render_file(
        ROOT / "docs" / "GUIDE.md",
        BUILD / "report.pdf",
        "ShelfReady — Complete Implementation Guide & Technical Reference",
        "Comprehensive architectural specification, mathematical formulations, decision analysis, and viva defense reference",
    )

    # 2. Dataset Documentation
    render_file(
        ROOT / "docs" / "DATASET.md",
        BUILD / "dataset.pdf",
        "ShelfReady — Dataset Card & Data Provenance Documentation",
        "Curated Amazon Berkeley Objects (ABO) packshots, procedural synthetic defect generator, and Finegrain real-world holdout",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
