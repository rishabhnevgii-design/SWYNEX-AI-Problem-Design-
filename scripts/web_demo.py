"""CLI wrapper launching the CloudDesk Final AI Application web interface."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.web_app import main, make_handler  # noqa: E402, F401

if __name__ == "__main__":
    sys.exit(main())
