"""Allow `python -m shelfready ...`."""

from shelfready.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
