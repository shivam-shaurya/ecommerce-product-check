"""Build the upload folder: every original project file, flat, named <Name><Roll>_<path>.

Usage:  python submission/tools/make_submission.py [--name "Shivam Shaurya" --roll 23CS2039] [--build]
  --build   first re-run every document builder (facts, assets, paper, slides, dashboard, report)
Output: submission/out/<prefix>*.*  +  <prefix>UPLOAD_CHECKLIST.txt (upload order, mapped to the 8 components).
Files come from `git ls-files` (so nothing ignored — venv, raw data, models — is ever included) plus the built
deliverables in submission/build/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUB, BUILD, OUT = ROOT / "submission", ROOT / "submission" / "build", ROOT / "submission" / "out"
PY = sys.executable

# (component, path prefixes) — first match wins; order = upload order inside the checklist
COMPONENTS = [
    ("1 Problem statement", ["README.md", "PROJECT_BRIEF.md"]),
    ("2 State of the art", ["submission/src/references.json"]),
    ("3 Methodology (flowchart + pseudocode)", ["submission/src/pseudocode.json", "docs/figures/"]),
    ("4 Implementation / source code", ["src/", "app/", "scripts/", "tests/", "configs/", "pyproject.toml",
                                        "requirements", ".gitignore", "submission/tools/", "submission/src/"]),
    ("5 Dataset / data source", ["docs/DATASET.md", "data/"]),
    ("6 Novelty / USP with DIP visualisation", ["reports/figures/evidence_grid.png", "reports/figures/seg_steps.png",
                                                "reports/figures/restoration_before_after.png"]),
    ("7 Results / dashboards", ["results/", "reports/"]),
    ("8 References and documentation", ["docs/"]),
]
DELIVERABLES = [  # (built file, upload name, component)
    ("paper.pdf", "IEEE_Paper.pdf", "MANDATORY IEEE 4-page write-up"),
    ("report.pdf", "Full_Report.pdf", "Optional full report (all 8 components)"),
    ("slides.pptx", "Presentation.pptx", "Optional presentation"),
    ("dataset.pdf", "Dataset_Documentation.pdf", "5 Dataset / data source"),
    ("dashboard.pdf", "Results_Dashboard.pdf", "7 Results / dashboards"),
    ("fig_flowchart.png", "Fig_Flowchart.png", "3 Methodology (flowchart + pseudocode)"),
    ("fig_usp.png", "Fig_USP_DIP_Visualisation.png", "6 Novelty / USP with DIP visualisation"),
    ("fig_regions.png", "Fig_Regions.png", "6 Novelty / USP with DIP visualisation"),
]
SKIP = ("CLAUDE.md",)  # assistant session notes, not project files
BUILDERS = ["facts.py", "build_assets.py", "build_paper.py", "build_slides.py", "build_dashboard.py", "build_report.py"]


def component(path: str) -> str:
    for name, prefixes in COMPONENTS:
        if any(path == p or path.startswith(p) for p in prefixes):
            return name
    return "4 Implementation / source code"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--roll")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    ident_path = SUB / "identity.json"
    ident = json.loads(ident_path.read_text(encoding="utf-8"))
    if a.name or a.roll:
        ident.update({k: v for k, v in (("name", a.name), ("roll", a.roll)) if v})
        ident_path.write_text(json.dumps(ident, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    prefix = f"{ident['name'].replace(' ', '')}_{ident['roll']}_"

    if a.build:
        for b in BUILDERS:
            if (SUB / "tools" / b).exists():
                print(f"[build] {b}")
                subprocess.run([PY, str(SUB / "tools" / b)], cwd=ROOT, check=True)

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in tracked if not f.endswith(SKIP) and (ROOT / f).is_file()]
    for extra in ["submission/src/references.json", "submission/src/pseudocode.json"]:
        if (ROOT / extra).is_file() and extra not in files:
            files.append(extra)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rows, names = [], set()
    for src, dst, comp in DELIVERABLES:
        p = BUILD / src
        if p.exists():
            name = prefix + dst
            shutil.copy2(p, OUT / name)
            rows.append((comp, name, f"submission/build/{src}"))
            names.add(name)
        else:
            print(f"[warn] deliverable missing: submission/build/{src}")
    for f in sorted(files, key=lambda f: ([c for c, _ in COMPONENTS].index(component(f)), f)):
        name = prefix + f.replace("/", "_")
        if name in names:
            raise SystemExit(f"duplicate upload name {name}")
        shutil.copy2(ROOT / f, OUT / name)
        rows.append((component(f), name, f))
        names.add(name)

    lines = [f"ShelfReady — upload checklist for {ident['name']} ({ident['roll']})",
             "Upload every file below individually (no ZIP). Order: deliverables first, then by component.", ""]
    current = None
    for comp, name, src in rows:
        if comp != current:
            lines += ["", f"== {comp} =="]
            current = comp
        lines.append(f"[ ] {name}    <- {src}")
    lines += ["", f"Total: {len(rows) + 1} files (including this checklist)."]
    (OUT / f"{prefix}UPLOAD_CHECKLIST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = [p.name for p in OUT.iterdir() if not p.name.startswith(prefix) or p.suffix.lower() == ".zip"]
    if bad:
        raise SystemExit(f"bad names: {bad}")
    print(f"{len(rows) + 1} files -> {OUT}  (prefix {prefix})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
