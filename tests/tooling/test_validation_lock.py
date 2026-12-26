from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import tools.with_validation_lock as validation_lock
from tools.with_validation_lock import main

ROOT = Path(__file__).parents[2]
LOCK = ROOT / "tools" / "with_validation_lock.py"


def _worktree(tmp_path: Path) -> Path:
    (tmp_path / "Makefile").write_text("# test worktree\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    return tmp_path


def _assert_free(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["status"]) == 0
    assert capsys.readouterr().out.strip() == "validation lease: free"


def test_second_broad_run_is_rejected_while_lock_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(_worktree(tmp_path))
    _assert_free(capsys)
    # Run the contender as the locked command so the processes always overlap.
    contender = [
        sys.executable,
        str(LOCK),
        "run",
        "--target",
        "test-exhaustive",
        "--",
        sys.executable,
        "-c",
        "pass",
    ]
    assert main(["run", "--target", "test-full", "--", *contender]) == 1
    assert (
        f"already running broad validation 'test-full' (pid {os.getpid()})"
        in capsys.readouterr().err
    )
    _assert_free(capsys)


def test_timed_out_command_releases_the_validation_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(_worktree(tmp_path))
    monkeypatch.setattr(validation_lock, "_VALIDATION_TIMEOUT_SECONDS", 0.2)
    result = main(
        [
            "run",
            "--target",
            "test-timeout",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ]
    )

    assert result == 124
    capsys.readouterr()
    _assert_free(capsys)


def test_run_forwards_validation_controls_to_the_locked_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    nested = _worktree(tmp_path) / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.setenv("PYTEST_ARGS", "--junitxml=pytest.xml")
    monkeypatch.setenv("MATH_WORKERS", "2")
    check = (
        "import os; print(os.getcwd()); "
        "print(os.environ['PYTEST_ARGS']); print(os.environ['MATH_WORKERS'])"
    )
    assert (
        main(["run", "--target", "test-scale", "--", sys.executable, "-c", check]) == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        str(tmp_path.resolve()),
        "--junitxml=pytest.xml",
        "2",
    ]
