"""Focused Harbor leaf-selection contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.tooling.harbor_suite import (
    HarborSuiteError,
    check_selected_tasks,
    get_suite,
    select_task_refs,
)

from tests.tooling.harbor_suite_support import _make_task_suite


def test_selected_task_gate_accepts_multiple_explicit_leaf_tasks() -> None:
    suite = get_suite("mathematical-benchmarks-v1")

    selected = select_task_refs(
        suite,
        ("graph-counterexample", "finite-magma-countermodel"),
    )

    assert tuple(ref.path.name for ref in selected) == (
        "graph-counterexample",
        "finite-magma-countermodel",
    )


@pytest.mark.parametrize(
    ("dataset", "tasks", "reason"),
    [
        ("missing-dataset", ("graph-counterexample",), "unknown dataset"),
        ("mathematical-benchmarks-v1", ("missing-task",), "unknown task"),
        ("mathematical-benchmarks-v1", (), "at least one task"),
        ("mathematical-benchmarks-v1", ("graph-counterexample",) * 2, "duplicates"),
    ],
)
def test_selected_task_gate_rejects_invalid_selection(
    dataset: str,
    tasks: tuple[str, ...],
    reason: str,
) -> None:
    with pytest.raises(HarborSuiteError, match=reason):
        select_task_refs(get_suite(dataset), tasks)


@pytest.mark.usefixtures("synthetic_harbor_root")
def test_selected_task_gate_validates_only_selected_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = _make_task_suite(tmp_path, "test-v1-a", "test-v1-b")
    first, second = suite.tasks
    (second.path / "tests/verifier_support.py").write_text("def broken(:")
    (second.path / "README.md").unlink()

    # Only the digest needs the pinned Harbor runtime.
    def digest(path: Path) -> str:
        if path == second.path:
            raise ValueError("bad task digest")
        return "sha256:" + "0" * 64

    monkeypatch.setattr("benchmarks.tooling.harbor_suite.task_digest", digest)
    assert check_selected_tasks(suite, (first.path.name,)) == []
    failures = check_selected_tasks(suite, (second.path.name,))
    assert any("README.md" in message for message in failures)
    assert any("does not compile" in message for message in failures)
    assert any("bad task digest" in message for message in failures)
