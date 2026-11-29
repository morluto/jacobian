"""Repository-relative path decoding shared by CI planners.

The GitHub script adapters and importable planner modules use this package-owned
implementation so path normalization has one owner without importing from
``.github/scripts`` through ``sys.path`` mutation.
"""

from __future__ import annotations

import json
import shlex
from pathlib import PurePosixPath, PureWindowsPath

__all__ = ["normalize_paths", "path_values"]


def path_values(raw: str) -> list[str]:
    """Decode a PATHS input without making callers manufacture a Git diff."""

    raw = raw.strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, list):
        if not all(isinstance(path, str) for path in value):
            raise ValueError("PATHS JSON must be an array of strings")
        return list(value)
    if value is not None:
        raise ValueError("PATHS JSON must be an array of strings")
    return raw.splitlines() if "\n" in raw else shlex.split(raw)


def normalize_paths(paths: list[str]) -> list[str]:
    """Canonicalize repository-relative paths and retain their first occurrence."""

    normalized: list[str] = []
    seen: set[str] = set()
    for path in paths:
        path = path.replace("\\", "/")
        candidate = PurePosixPath(path)
        if (
            not candidate.parts
            or candidate.is_absolute()
            or PureWindowsPath(path).is_absolute()
            or ".." in candidate.parts
        ):
            raise ValueError(f"changed path must be repository-relative: {path!r}")
        path = candidate.as_posix()
        if path not in seen:
            normalized.append(path)
            seen.add(path)
    return normalized
