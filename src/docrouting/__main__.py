"""Allow running via `python -m docrouting`."""

from __future__ import annotations

import sys

from docrouting.cli import main

if __name__ == "__main__":
    sys.exit(main())
