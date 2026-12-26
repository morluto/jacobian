"""Tests for local execution of the checked-in pull-request test plan."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path

import pytest
from tools import affected_validation as runner
from tools.ci_test_plan import build_plan
from tools.command_runner import (
    ToolCommandResult,
    ToolCommandStatus,
    run_operator_command,
)

ROOT = Path(__file__).parents[2]


def _commands(paths: list[str]) -> tuple[tuple[str, ...], ...]:
    plan = build_plan(
        event="pull_request",
        base_revision="a" * 40,
        head_revision="b" * 40,
        changed_paths=paths,
        repository=ROOT,
    )
    return runner.commands_for_plan(plan, paths=iter(paths), repository=ROOT)


@pytest.mark.parametrize("stub", ["typings/z3/__init__.pyi", "typings/removed.pyi"])
@pytest.mark.parametrize(
    ("other_paths", "outside_package"),
    [
        ((), ()),
        (("src/jacobian/canonical.py",), ()),
        (
            (
                "src/jacobian/canonical.py",
                "tests/tooling/test_affected_validation.py",
                "benchmarks/tooling/benchmark_inventory.py",
            ),
            (
                "tests/tooling/test_affected_validation.py",
                "benchmarks/tooling/benchmark_inventory.py",
            ),
        ),
    ],
)
def test_stub_changes_typecheck_their_consumers(
    stub: str, other_paths: tuple[str, ...], outside_package: tuple[str, ...]
) -> None:
    paths = [stub, *other_paths]
    commands = _commands(paths)
    expected: list[tuple[str, ...]] = [("make", "typecheck")]
    if outside_package:
        expected.append(
            ("make", "typecheck-scoped", f"PATHS={' '.join(outside_package)}")
        )
    assert [cmd for cmd in commands if cmd[1].startswith("typecheck")] == expected


def test_public_math_contract_selects_scoped_static_and_dispatch_evidence() -> None:
    commands = _commands(["src/jacobian/math/combinatorics/codes/general/_models.py"])

    assert commands == (
        (
            "make",
            "lint-scoped",
            "PATHS=src/jacobian/math/combinatorics/codes/general/_models.py",
        ),
        (
            "make",
            "typecheck-scoped",
            "PATHS=src/jacobian/math/combinatorics/codes/general/_models.py",
        ),
        ("make", "test-math", "TESTS=tests/math/combinatorics/codes/general"),
        ("make", "test-catalog"),
        ("make", "test-integration", "TESTS=tests/integration/catalog/"),
        ("make", "test-dispatch"),
    )


@pytest.mark.parametrize(
    "path",
    [
        "src/jacobian/math/optimization/_general_models.py",
        "src/jacobian/math/optimization/_linear_admission.py",
        "src/jacobian/math/optimization/_tools.py",
    ],
)
def test_linear_owner_projects_to_non_catalog_integration_command(path: str) -> None:
    commands = _commands([path])

    assert ("make", "test-integration") in commands


def test_integration_command_excludes_catalog_examples() -> None:
    command = ("make", "test-integration")
    result = run_operator_command(
        command[0],
        (
            "--no-print-directory",
            "--dry-run",
            *command[1:],
            "TESTS=",
            "PYTEST_ARGS=",
        ),
        cwd=ROOT,
        timeout_seconds=10,
        stdout_limit_bytes=64 * 1024,
        stderr_limit_bytes=64 * 1024,
    )
    assert result.status is ToolCommandStatus.EXITED
    assert result.exit_code == 0, result.stderr
    pytest_command = shlex.split(result.stdout.decode().replace("\\\n", " "))
    assert pytest_command[:4] == ["uv", "run", "--locked", "pytest"]
    assert "tests/integration" in pytest_command
    assert [
        argument for argument in pytest_command if argument.startswith("--ignore")
    ] == ["--ignore=tests/integration/catalog"]
    assert (
        ROOT / "tests/integration/linear/test_general_rational_linear_program.py"
    ).is_file()


def test_runtime_boundary_selection_preserves_full_math_fallback() -> None:
    commands = _commands(["src/jacobian/mcp/tools.py"])

    assert ("make", "test-math") in commands
    assert ("make", "test-mcp") in commands
    assert ("make", "test-process") in commands


def test_deleted_python_path_is_not_offered_to_scoped_static_tools() -> None:
    commands = _commands(["tests/math/removed_test.py"])

    assert all(
        command[1] not in {"lint-scoped", "typecheck-scoped"} for command in commands
    )
    assert commands == (("make", "test-math"),)


def test_benchmark_static_selection_keeps_independent_verifiers_out_of_mypy() -> None:
    paths = [
        "benchmarks/datasets/public-reproductions-v1/smith-rectangular/tests/verifier_support.py",
        "benchmarks/datasets/public-reproductions-v1/smith-rank-deficient/tests/verifier_support.py",
        "benchmarks/validation/test_public_contract.py",
        "benchmarks/tooling/public_contract.py",
    ]
    commands = _commands(paths)
    assert commands[0] == ("make", "lint-scoped", "PATHS=" + " ".join(paths))
    assert commands[1] == (
        "make",
        "typecheck-scoped",
        "PATHS=benchmarks/tooling/public_contract.py",
    )


def test_qepcad_owner_selects_qepcad_without_singular_replay() -> None:
    path = "src/jacobian/math/polynomials/real_algebra/_plane_components.py"
    commands = _commands([path])

    assert ("make", "test-qepcad") in commands
    assert ("make", "test-singular") not in commands


def test_changed_paths_include_worktree_and_untracked_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    base_sha, head_sha = "a" * 40, "b" * 40
    outputs = {
        ("rev-parse", "--verify", "origin/main"): base_sha,
        ("rev-parse", "--verify", "HEAD"): head_sha,
        (
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--name-only",
            f"{base_sha}...{head_sha}",
        ): "src/jacobian/math/graphs/_operations.py",
        ("diff", "--name-only"): "tests/math/graphs/test_graph_coloring.py",
        ("diff", "--cached", "--name-only"): "src/jacobian/math/graphs/values.py",
        (
            "ls-files",
            "--others",
            "--exclude-standard",
        ): "src/jacobian/math/graphs/_new.py",
    }

    def git(
        command: str,
        arguments: tuple[str, ...],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_limit_bytes: int,
        stderr_limit_bytes: int,
        environment: dict[str, str],
    ) -> ToolCommandResult:
        assert command == "git" and cwd == ROOT
        assert environment["PATH"]
        assert timeout_seconds == 30
        assert stdout_limit_bytes == 4 * 1024 * 1024
        assert stderr_limit_bytes == 1024 * 1024
        return ToolCommandResult(
            status=ToolCommandStatus.EXITED,
            exit_code=0,
            stdout=(outputs[arguments] + "\n").encode(),
            stderr=b"",
        )

    monkeypatch.setattr(runner, "run_operator_command", git)

    base, head, paths = runner.changed_paths(base="origin/main", repository=ROOT)

    assert base == "a" * 40
    assert head == "b" * 40
    assert paths == (
        "src/jacobian/math/graphs/_new.py",
        "src/jacobian/math/graphs/_operations.py",
        "src/jacobian/math/graphs/values.py",
        "tests/math/graphs/test_graph_coloring.py",
    )


def test_selected_commands_use_the_bounded_operator_runner(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MATH_WORKERS", "2")
    monkeypatch.setenv("PRIVATE_TOKEN", "not-for-subprocess")
    observed: list[tuple[str, tuple[str, ...], Path, float]] = []

    def run_operator(
        command: str,
        arguments: tuple[str, ...],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_limit_bytes: int,
        stderr_limit_bytes: int,
        environment: dict[str, str],
        stdout_sink: Callable[[bytes], None],
        stderr_sink: Callable[[bytes], None],
    ) -> ToolCommandResult:
        assert environment["PATH"]
        assert "PRIVATE_TOKEN" not in environment
        assert environment["MATH_WORKERS"] == "2"
        assert stdout_limit_bytes == stderr_limit_bytes == 64 * 1024 * 1024
        observed.append((command, arguments, cwd, timeout_seconds))
        stdout_sink(b"selected output\n")
        stderr_sink(b"selected diagnostics\n")
        live = capsys.readouterr()
        assert f"[{len(observed)}/3] + make {arguments[0]}" in live.out
        assert "selected output" in live.out
        assert "selected diagnostics" in live.err
        return ToolCommandResult(
            status=ToolCommandStatus.EXITED,
            exit_code=0,
            stdout=b"selected output\n",
            stderr=b"selected diagnostics\n",
        )

    monkeypatch.setattr(runner, "run_operator_command", run_operator)

    runner._run(
        (("make", "test-math"), ("make", "test-mcp"), ("make", "test-process")),
        repository=ROOT,
    )

    assert observed == [
        ("make", ("test-math",), ROOT, 30 * 60),
        ("make", ("test-mcp",), ROOT, 80 * 60),
        ("make", ("test-process",), ROOT, 80 * 60),
    ]
    captured = capsys.readouterr()
    assert "selected output" not in captured.out
    assert "selected diagnostics" not in captured.err
    assert "[3/3] passed in" in captured.out
    assert "Validation complete: 3 commands passed" in captured.out


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [(ToolCommandStatus.EXITED, 2), (ToolCommandStatus.TIMED_OUT, None)],
)
def test_failed_command_stops_the_plan(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: ToolCommandStatus,
    exit_code: int | None,
) -> None:
    calls = []

    def run_operator(
        command: str, arguments: object, **kwargs: object
    ) -> ToolCommandResult:
        calls.append(command)
        return ToolCommandResult(
            status=status, exit_code=exit_code, stdout=b"", stderr=b""
        )

    monkeypatch.setattr(runner, "run_operator_command", run_operator)
    with pytest.raises(SystemExit, match="make test-math failed after"):
        runner._run((("make", "test-math"), ("make", "test-catalog")), repository=ROOT)
    assert calls == ["make"]
    assert "Validation complete" not in capsys.readouterr().out


def test_reproduction_preserves_quoted_selectors_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MATH_WORKERS", "1")
    monkeypatch.setenv("PYTEST_ARGS", "-k 'slow or exact'")
    monkeypatch.setenv("PRIVATE_TOKEN", "not-for-output")

    def fail(*args: object, **kwargs: object) -> ToolCommandResult:
        return ToolCommandResult(
            status=ToolCommandStatus.EXITED, exit_code=2, stdout=b"", stderr=b""
        )

    monkeypatch.setattr(runner, "run_operator_command", fail)
    repository = tmp_path / "checkout with spaces"
    command = ("make", "test-math", "TESTS=tests/math/a.py tests/math/b.py")
    with pytest.raises(SystemExit):
        runner._run((command,), repository=repository)
    diagnostic = capsys.readouterr().err
    reproduction = diagnostic.split("Reproduce: ", 1)[1].strip()
    tokens = shlex.split(reproduction)
    assert tokens[:4] == ["cd", str(repository), "&&", "env"]
    assert tokens[-3:] == list(command)
    assert "MATH_WORKERS=1" in tokens
    assert "PYTEST_ARGS=-k 'slow or exact'" in tokens
    assert "not-for-output" not in diagnostic
