#!/usr/bin/env python3
"""Search persistent evaluation files for source, artifact, or root-cause overlap."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

TEXT_SUFFIXES = {".md", ".json", ".jsonl", ".txt", ".yaml", ".yml"}


def matches(roots: list[Path], needle: str) -> Iterator[str]:
    for root in roots:
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
                continue
            try:
                with path.open(encoding="utf-8", errors="replace") as stream:
                    lines = chain.from_iterable(line.splitlines() for line in stream)
                    for number, line in enumerate(lines, 1):
                        if needle in line.casefold():
                            yield f"{path}:{number}:{line.strip()}"
            except OSError:
                continue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Case-insensitive overlap phrase")
    parser.add_argument(
        "roots", nargs="+", type=Path, help="Report or trajectory roots"
    )
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.limit == 0:
        return 1
    found = 0
    for found, match in enumerate(matches(args.roots, args.query.casefold()), 1):
        print(match)
        if found == args.limit:
            break
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
