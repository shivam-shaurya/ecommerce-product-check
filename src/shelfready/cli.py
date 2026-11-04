"""Command-line interface: `python -m shelfready ...`."""

from __future__ import annotations

import argparse
import json
import sys

from shelfready import __version__
from shelfready.config import list_profiles, load_config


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
    return parser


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
        print("inspect: not implemented yet (Phase 6).", file=sys.stderr)
        return 2
    parser.print_help()
    return 0
