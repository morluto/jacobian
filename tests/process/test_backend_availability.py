"""Bounded version diagnostics for optional native executables."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from jacobian.backends import BackendName, check_backend


@pytest.mark.parametrize(
    ("backend", "output", "expected"),
    [
        ("singular", "44100", "AVAILABLE"),
        ("singular", "43100", "UNSUPPORTED"),
        ("singular", "garbage", "CHECK_FAILED"),
        ("qepcad", "QEPCAD - Version B 1.74, build", "AVAILABLE"),
        ("qepcad", "QEPCAD - Version B 1.73, build", "UNSUPPORTED"),
        ("qepcad", "garbage", "CHECK_FAILED"),
    ],
)
@pytest.mark.skipif(os.name != "posix", reason="POSIX executable fixture")
def test_version_diagnostic_runs_bounded_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: BackendName,
    output: str,
    expected: str,
) -> None:
    executable = tmp_path / ("Singular" if backend == "singular" else "qepcad")
    executable.write_text(f"#!{sys.executable}\nprint({output!r})\n")
    executable.chmod(0o755)
    support = tmp_path / "support"
    support.mkdir()
    (support / "default.qepcadrc").write_text("")
    monkeypatch.setenv("QEPCAD_ROOT", str(support))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert check_backend(backend).status == expected
    executable.unlink()
    assert check_backend(backend).status == "MISSING"


@pytest.mark.parametrize("backend", ["singular", "qepcad"])
def test_installed_supported_backend_tracks_path(
    backend: BackendName, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if shutil.which("Singular" if backend == "singular" else "qepcad") is None:
        pytest.skip("optional native executable is not installed")
    result = check_backend(backend)
    assert result.status == "AVAILABLE", result
    monkeypatch.setenv("PATH", str(tmp_path))
    assert check_backend(backend).status == "MISSING"
