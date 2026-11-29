"""Selection, consistency and retry laws for Harbor verifier checksum updates."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import pytest
from benchmarks.tooling.errors import HarborSuiteError
from tools import sync_harbor_verifier_support as checksum_tool

from tests.tooling.harbor_suite_support import (
    _make_canonical_task,
    _make_suite_with_task,
    patch_harbor_root,
)


@pytest.fixture
def two_bundles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = patch_harbor_root(monkeypatch, tmp_path)
    suite, first = _make_suite_with_task(tmp_path)
    second = _make_canonical_task(tmp_path, task_id="test-v1-b")
    first_ref = suite.tasks[0]
    second_ref = replace(first_ref, name="jacobian/test-v1-b", path=second)
    suite = replace(suite, tasks=(first_ref, second_ref))
    monkeypatch.setattr(checksum_tool, "ROOT", root)
    monkeypatch.setattr(checksum_tool, "get_suite", lambda _dataset: suite)
    template = tmp_path / "template.py"
    template.write_bytes(b"# new template\n")
    monkeypatch.setattr(checksum_tool, "SUPPORT_TEMPLATE", template)
    return first / "tests", second / "tests"


@pytest.mark.parametrize("write_support", (False, True))
@pytest.mark.parametrize("existing_label", (False, True))
def test_refresh_binds_selected_bundle_bytes_and_is_idempotent(
    two_bundles: tuple[Path, Path], write_support: bool, existing_label: bool
) -> None:
    first, second = two_bundles
    other_before = {f.name: f.read_bytes() for f in second.iterdir()}
    docker = first / "Dockerfile"
    if not existing_label:
        docker.write_text(
            "  from python:3.12-slim\nCOPY test.sh verifier.py verifier_support.py /tests/\n"
        )
    for revision in (1, 2):
        verifier = f"print({revision})\n".encode()
        support = f"# local {revision}\n".encode()
        (first / "verifier.py").write_bytes(verifier)
        (first / "verifier_support.py").write_bytes(support)
        expected_support = b"# new template\n" if write_support else support
        digest = hashlib.sha256(
            b"verifier.py\x00"
            + verifier
            + b"\x00verifier_support.py\x00"
            + expected_support
            + b"\x00"
        ).hexdigest()

        checksum_tool.update("test-v1", ("test-v1-a",), write_support=write_support)
        refreshed = docker.read_text()
        assert re.findall(r'jacobian\.checksum="([^"]+)"', refreshed) == [digest]
        assert (first / "verifier_support.py").read_bytes() == expected_support
        checksum_tool.update("test-v1", ("test-v1-a",), write_support=write_support)
        assert docker.read_text() == refreshed
    assert {f.name: f.read_bytes() for f in second.iterdir()} == other_before


def test_invalid_selected_task_leaves_all_selected_files_untouched(
    two_bundles: tuple[Path, Path],
) -> None:
    _, second = two_bundles
    (second / "Dockerfile").write_text("# incomplete task\n")
    before = {f: f.read_bytes() for root in two_bundles for f in root.iterdir()}

    with pytest.raises(HarborSuiteError, match="no FROM line"):
        checksum_tool.update("test-v1", ("test-v1-a", "test-v1-b"), write_support=True)

    assert {f: f.read_bytes() for f in before} == before


def test_checksum_update_requires_a_nonempty_selection(
    two_bundles: tuple[Path, Path],
) -> None:
    with pytest.raises(HarborSuiteError, match="at least one task"):
        checksum_tool.update("test-v1", ())
