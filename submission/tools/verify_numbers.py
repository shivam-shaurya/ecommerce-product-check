"""Check that every decimal number / percentage in the built documents matches a value in facts.json.

A number "matches" if some fact (or 100×fact for percentages, or a difference of two headline facts already in
facts.json as derived.*) rounds to it at the precision it is printed with. Unmatched numbers are listed for a human
to inspect (they may be method constants such as ΔE 5 or 1024 px, which are legitimate).
Usage: python submission/tools/verify_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import BUILD, pdf_text  # noqa: E402

NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(\s?%)?")


def texts() -> dict[str, str]:
    out = {}
    for name in ("paper.pdf", "report.pdf", "dashboard.pdf"):
        p = BUILD / name
        if p.exists():
            out[name] = "\n".join(pdf_text(p))
    p = BUILD / "slides.pptx"
    if p.exists():
        from pptx import Presentation
        parts = []
        for s in Presentation(str(p)).slides:
            for sh in s.shapes:
                if sh.has_text_frame:
                    parts.append(sh.text_frame.text)
                if getattr(sh, "has_table", False) and sh.has_table:
                    parts += [c.text for r in sh.table.rows for c in r.cells]
            if s.has_notes_slide:
                parts.append(s.notes_slide.notes_text_frame.text)
        out["slides.pptx"] = "\n".join(parts)
    return out


def main() -> int:
    facts = [v for v in json.loads((BUILD / "facts.json").read_text(encoding="utf-8")).values()
             if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v]
    total, bad = 0, []
    for doc, text in texts().items():
        for m in NUM.finditer(text):
            s, pct = m.group(1), bool(m.group(2))
            d = len(s.split(".")[1])
            val = float(s)
            cands = [f * 100 for f in facts] + facts if pct else facts + [f * 100 for f in facts]
            total += 1
            if not any(abs(round(c, d) - val) < 1e-9 for c in cands):
                ctx = text[max(0, m.start() - 50): m.end() + 30].replace("\n", " ")
                bad.append((doc, s + ("%" if pct else ""), ctx))
    for doc, s, ctx in bad:
        print(f"[unmatched] {doc}: {s}   …{ctx}…".encode("ascii", "replace").decode())
    print(f"{total} numbers checked, {len(bad)} unmatched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
