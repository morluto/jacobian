"""The research inventory CLI bounds the selected prefix across all roots."""

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".agents/skills/recent-conjecture-evaluations/scripts/search_inventory.py"
)


@pytest.mark.parametrize("limit", [*range(-1, 6), 10**30])
def test_cli_result_limit_across_files(tmp_path: Path, limit: int) -> None:
    first = tmp_path / "a.md"
    second = tmp_path / "b.txt"
    first.write_text("Alpha\nignored\nALPHA\u2028alpha again", encoding="utf-8")
    second.write_text("alpha\n", encoding="utf-8")
    (tmp_path / "ignored.bin").write_text("alpha\n", encoding="utf-8")
    expected = [
        f"{first}:1:Alpha",
        f"{first}:3:ALPHA",
        f"{first}:4:alpha again",
        f"{second}:1:alpha",
    ][:limit]
    run = subprocess.run(
        [sys.executable, str(_SCRIPT), "alpha", str(tmp_path), "--limit", str(limit)],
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
