"""Owner-local CI policy tests split from test_ci_execution_policy.py."""

from __future__ import annotations

from pathlib import Path

from pre_commit.clientlib import load_config  # type: ignore[import-untyped]
from pre_commit.lang_base import hook_cmd  # type: ignore[import-untyped]
from pre_commit.parse_shebang import normalize_cmd  # type: ignore[import-untyped]

ROOT = Path(__file__).parents[2]


def test_local_pre_push_runs_static_checks_without_filenames() -> None:
    config = load_config(str(ROOT / ".pre-commit-config.yaml"))
    hooks = [
        hook
        for repo in config["repos"]
        if repo["repo"] == "local"
        for hook in repo["hooks"]
    ]
    [hook] = hooks
    assert hook["id"] == "jacobian-pre-push"
    assert hook["stages"] == ["pre-push"]
    assert hook["pass_filenames"] is False
    command = hook_cmd(hook["entry"], hook["args"])
    normalize_cmd(command)
    assert command == ("make", "lint", "typecheck")
