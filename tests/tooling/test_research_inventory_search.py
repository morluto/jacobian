"""The research inventory CLI bounds the selected prefix across all roots."""

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".agents/skills/recent-conjecture-evaluations/scripts/search_inventory.py"
)


@pytest.mark.parametrize("limit", [-1, 0, 1, 3, 4, 5, 10**30])
def test_cli_result_limit_across_files(tmp_path: Path, limit: int) -> None:
    root = tmp_path / "reports"
    root.mkdir()
    first = root / "a.md"
    second = root / "b.txt"
    last = tmp_path / "extra.txt"
    last.write_text("Alpha\n", encoding="utf-8")
    first.write_text("Alpha\nignored\nALPHA\u2028alpha again", encoding="utf-8")
    second.write_text("alpha\n", encoding="utf-8")
    (root / "ignored.bin").write_text("alpha\n", encoding="utf-8")
    expected = [
        f"{first}:1:Alpha",
        f"{first}:3:ALPHA",
        f"{first}:4:alpha again",
        f"{second}:1:alpha",
        f"{last}:1:Alpha",
    ][:limit]
    run = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "AlPhA",
            str(root),
            str(last),
            "--limit",
            str(limit),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if limit < 0:
        assert run.returncode == 2
        assert run.stdout == ""
        assert "--limit must be nonnegative" in run.stderr
        return
    assert run.stdout.splitlines() == expected
    assert run.returncode == (0 if expected else 1)
