"""Compatibility entry point for the bounded, read-only log collector."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whl_env.main import main  # pylint: disable=wrong-import-position


if __name__ == "__main__":
    print("Use 'whl_env logs' to collect logs and 'whl_env diagnose' to analyze them.",
          file=sys.stderr)
    sys.exit(main(["logs"] + sys.argv[1:]))
