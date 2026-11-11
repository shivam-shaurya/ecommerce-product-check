"""Command-line interface: `python -m shelfready ...`."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from shelfready import __version__
from shelfready.config import list_profiles, load_config, load_profile


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="shelfready",
        description="ShelfReady: inspect product photos for marketplace compliance, "
        "explain every flag with evidence, auto-fix what is fixable and re-verify.",
    )
    parser.add_argument("--version", action="version", version=f"shelfready {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_inspect = sub.add_parser("inspect", help="Inspect an image or a folder of images.")
    p_inspect.add_argument("path", help="Image file or folder.")
    p_inspect.add_argument("--profile", default="strict_white_bg", help="Marketplace profile name.")
    p_inspect.add_argument("--fix", action="store_true", help="Auto-fix fixable defects and re-verify.")
    p_inspect.add_argument("--out", default="out", help="Output folder for report cards.")

    sub.add_parser("profiles", help="List available marketplace profiles.")

    p_cfg = sub.add_parser("show-config", help="Print the merged configuration.")
    p_cfg.add_argument("--profile", default=None)

    p_srv = sub.add_parser("serve", help="Run the HTTP inspection API (FastAPI; docs at /docs).")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    return parser


def cmd_inspect(args) -> int:
    """Inspect one image or every image in a folder; write report cards and summary.csv."""
    from tqdm import tqdm

    from shelfready.io import list_images, read_image
    from shelfready.report.report_card import run_and_report

    src = Path(args.path)
    files = [src] if src.is_file() else list_images(src)
    if not files:
        print(f"No images found at {src}", file=sys.stderr)
        return 1
    profile = load_profile(args.profile)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in tqdm(files, desc="inspect"):
        try:
            card = run_and_report(read_image(f), f.stem, profile, out, fix=args.fix)
        except Exception as e:  # one bad file must not stop a catalogue run
            rows.append({"image": str(f), "verdict": "ERROR", "error": str(e)})
            continue
        rows.append({"image": str(f), "verdict": card["verdict"], "first_verdict": card["first_verdict"],
                     "violations": "|".join(v["rule_id"] for v in card["violations"]),
                     "fixes": "|".join(card["fixes_applied"]),
                     "ms": card["timings_ms"]["total_inspect_fix_verify"], "report": f"{f.stem}/report.json"})
    keys = sorted({k for r in rows for k in r}, key=lambda k: ["image", "verdict", "first_verdict", "violations",
                                                               "fixes", "ms", "report", "error"].index(k))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(f"{len(rows)} image(s) -> {out / 'summary.csv'}  {counts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profiles":
        for name in list_profiles():
            print(name)
        return 0
    if args.command == "show-config":
        print(json.dumps(load_config(args.profile), indent=2))
        return 0
    if args.command == "inspect":
        return cmd_inspect(args)
    if args.command == "serve":
        import uvicorn
        uvicorn.run("shelfready.api:app", host=args.host, port=args.port)
        return 0
    parser.print_help()
    return 0
