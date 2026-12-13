#!/usr/bin/env python3
"""Fail if the live Alpaca trading host appears anywhere in the repository.

The only allowed Alpaca hosts are the paper trading host and the market data
host. Run from the repository root: ``python tools/check_paper_only.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# The bare live trading host, i.e. not preceded by "paper-" or another host label.
LIVE_HOST = re.compile(r"(?<![\w.-])api\.alpaca\.markets")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".hypothesis", "node_modules"}
TEXT_SUFFIXES = {".py", ".toml", ".yml", ".yaml", ".json", ".md", ".txt", ".cfg", ".ini", ".env", ".example", ".sh", ".html", ".js"}


def scan(root: Path) -> list[str]:
    hits = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in {".env.example"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if LIVE_HOST.search(line):
                hits.append(f"{path.relative_to(root)}:{lineno}: {line.strip()}")
    return hits


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    hits = scan(root)
    if hits:
        print("Live Alpaca trading host found. This project is paper-only:")
        print("\n".join(hits))
        return 1
    print("paper-only check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
