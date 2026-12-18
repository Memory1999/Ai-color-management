"""Launch 墨衡.

``python src/moheng/__main__.py`` puts ``src/moheng`` on ``sys.path``, so the
``moheng`` package would not import. Add ``src`` before importing it. A frozen
.app already has the package bundled.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap() -> None:
    if getattr(sys, "frozen", False):
        return
    src = Path(__file__).resolve().parents[1]
    entry = str(src)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def main() -> None:
    _bootstrap()
    from moheng.app import run

    raise SystemExit(run())


if __name__ == "__main__":
    main()
