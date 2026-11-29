"""Tests for the release-surface consistency check (issue #1014)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from tests.process.tooling.ci import run_ci_script


def test_release_consistency_passes_on_clean_tree() -> None:
    """The checked-in tree must agree across all version-bearing surfaces."""

    result = run_ci_script("check-release-consistency", check=True)
    assert "All present release surfaces agree." in result.stdout


@pytest.mark.parametrize(
    "surface", ["npm/package-lock.json (top-level)", "pyproject.toml"]
)
def test_release_consistency_detects_version_drift(
    tmp_path: Path, surface: str
) -> None:
    """Version-bearing package surfaces cannot disagree with package.json."""
    npm_dir = tmp_path / "npm"
    npm_dir.mkdir()
    (npm_dir / "package.json").write_text(
        json.dumps({"name": "jacobian", "version": "0.11.0"}),
        encoding="utf-8",
    )
    lock_version = "0.10.0" if surface.startswith("npm/") else "0.11.0"
    (npm_dir / "package-lock.json").write_text(
        json.dumps(
            {
                "name": "jacobian",
                "version": lock_version,
                "lockfileVersion": 3,
                "packages": {"": {"name": "jacobian", "version": lock_version}},
            }
        ),
        encoding="utf-8",
    )
    if surface == "pyproject.toml":
        (tmp_path / "pyproject.toml").write_text(
            textwrap.dedent(
                """
                [project]
                name = "jacobian"
                version = "0.10.0"
                """
            ).strip(),
            encoding="utf-8",
        )

    result = run_ci_script("check-release-consistency", "--root", tmp_path, check=False)
    assert result.returncode == 1
    assert surface in result.stderr
    if surface.startswith("npm/"):
        assert "0.10.0 (expected 0.11.0)" in result.stderr


def test_release_consistency_accepts_explicit_expected(tmp_path: Path) -> None:
    """--expected overrides the npm/package.json derivation."""

    npm_dir = tmp_path / "npm"
    npm_dir.mkdir()
    (npm_dir / "package.json").write_text(
        json.dumps({"name": "jacobian", "version": "0.10.0"}), encoding="utf-8"
    )
    (npm_dir / "package-lock.json").write_text(
        json.dumps(
            {
                "name": "jacobian",
                "version": "0.10.0",
                "lockfileVersion": 3,
                "packages": {"": {"name": "jacobian", "version": "0.10.0"}},
            }
        ),
        encoding="utf-8",
    )

    result = run_ci_script(
        "check-release-consistency",
        "--root",
        tmp_path,
        "--expected",
        "0.10.0",
        check=True,
    )
    assert "All present release surfaces agree." in result.stdout


@pytest.mark.parametrize(
    ("suffix", "pep"),
    [("", ""), ("-alpha.1", "a1"), ("-beta.2", "b2"), ("-rc.3", "rc3")],
)
def test_release_reads_only_the_editable_project_and_its_declared_version(
    tmp_path: Path, suffix: str, pep: str
) -> None:
    npm = tmp_path / "npm"
    npm.mkdir()
    expected = "1.2.3" + suffix
    python = "1.2.3" + pep
    (npm / "package.json").write_text(json.dumps({"version": expected}))
    project = tmp_path / "pyproject.toml"
    project.write_text(
        f"[tool.build]\nversion = '9.9.9'\n[project]\nversion = '{python}'\n"
    )
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f"[[package]]\nname='jacobian'\nversion='0.1.0'\nsource={{registry='x'}}\n[[package]]\nversion='{python}'\nsource={{editable='.'}}\nname='jacobian'\n"
    )
    result = run_ci_script("check-release-consistency", "--root", tmp_path, check=True)
    assert "uv.lock" not in result.stderr
    for path in (project, lock):
        original = path.read_text()
        path.write_text(original.replace(python, "7.8.9"))
        failed = run_ci_script(
            "check-release-consistency", "--root", tmp_path, check=False
        )
        assert failed.returncode == 1
        assert path.name in failed.stderr
        path.write_text(original)


_EDITABLE = "[[package]]\nname='jacobian'\nsource={editable='.'}\nversion='0.11.0'\n"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("pyproject.toml", "[tool.other]\nversion='0.11.0'\n"),
        ("pyproject.toml", "[project]\nversion=11\n"),
        ("pyproject.toml", "[project"),
        ("server.json", "{"),
        ("uv.lock", _EDITABLE.replace("editable='.'", "registry='elsewhere'")),
        ("uv.lock", _EDITABLE * 2),
    ],
)
def test_invalid_release_manifest_fails_at_the_declaring_file(
    tmp_path: Path, filename: str, content: str
) -> None:
    (tmp_path / filename).write_text(content)
    result = run_ci_script(
        "check-release-consistency",
        "--root",
        tmp_path,
        "--expected",
        "0.11.0",
        check=False,
    )
    assert result.returncode == 1
    assert filename in result.stderr
