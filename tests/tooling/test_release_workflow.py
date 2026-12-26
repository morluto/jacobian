import json
import os
import subprocess
from functools import cache
from pathlib import Path
from tomllib import loads
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RELEASE_PLEASE_CONFIG = ROOT / "release-please-config.json"
SERVER_METADATA = ROOT / "server.json"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
RELEASE_PLEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release-please.yml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@cache
def _workflow() -> dict[str, Any]:
    value = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(value, dict)
    return value


def _job(name: str) -> dict[str, Any]:
    job = _workflow()["jobs"][name]
    assert isinstance(job, dict)
    return job


def _named_step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def _step_names(job: dict[str, Any]) -> list[str]:
    return [step["name"] for step in job["steps"] if "name" in step]


def test_release_build_resolves_and_verifies_one_immutable_sha() -> None:
    triggers = _workflow()["on"]
    assert triggers["release"] == {"types": ["published"]}
    assert "workflow_dispatch" in triggers

    build = _job("build")
    sha = "${{ steps.release.outputs.sha }}"
    assert build["outputs"]["release_sha"] == sha
    checkout = next(
        step
        for step in build["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["ref"] == sha

    verification = _named_step(build, "Verify release commit")
    assert verification["run"] == 'test "$(git rev-parse HEAD)" = "$RELEASE_SHA"'
    ci_gate = _named_step(build, "Require successful CI for release commit")
    ci_gate_run = ci_gate["run"]
    assert isinstance(ci_gate_run, str)
    assert (
        "actions/workflows/ci.yml/runs?head_sha=$RELEASE_SHA&status=success"
        in ci_gate_run
    )
    # A non-green release commit must fail with an actionable recovery message
    # instead of an opaque exit code, so a flaky lane cannot silently strand a
    # release.  See issue #1383.
    assert "::error" in ci_gate_run
    assert "exit 1" in ci_gate_run
    assert _step_names(build).index(
        "Require successful CI for release commit"
    ) < _step_names(build).index("Build Python distributions")


def test_release_candidate_dispatches_full_ci_after_lockfile_sync() -> None:
    release_please = RELEASE_PLEASE_WORKFLOW.read_text(encoding="utf-8")
    ci = CI_WORKFLOW.read_text(encoding="utf-8")

    ci_triggers = ci.split("on:", 1)[1].split("concurrency:", 1)[0]
    assert "workflow_dispatch:" in ci_triggers
    assert "name: required" in ci

    lockfile_sync = release_please.index("name: Synchronize release lockfile")
    candidate_dispatch = release_please.index("name: Dispatch release candidate CI")
    assert lockfile_sync < candidate_dispatch

    dispatch = release_please[candidate_dispatch:]
    assert "steps.release.outputs.prs_created == 'true'" in dispatch
    assert "gh workflow run ci.yml" in dispatch
    assert '--ref "$RELEASE_BRANCH"' in dispatch


def test_mcp_publisher_is_verified_before_oidc_or_publication() -> None:
    publisher = _job("publish-mcp")
    install = _named_step(publisher, "Install MCP Registry publisher")
    environment = install["env"]
    assert isinstance(environment, dict)
    assert environment["MCP_PUBLISHER_VERSION"] == "v1.8.0"
    script = install["run"]

    assert isinstance(script, str)
    assert "1370446bbe74d562608e8005a6ccce02d146a661fbd78674e11cc70b9618d6cf" in script
    assert "c978982c60e1b4903a976de090f04dc4fac4a320daa50704fcad2dbc93433d62" in script
    assert script.index("sha256sum --check --strict") < script.index(
        'tar xzf "$archive" mcp-publisher'
    )

    steps = _step_names(publisher)
    assert (
        steps.index("Verify immutable release commit")
        < steps.index("Install MCP Registry publisher")
        < steps.index("Authenticate to MCP Registry")
        < steps.index("Publish server metadata")
    )


def test_mcp_publish_waits_for_the_npm_distribution_and_retries() -> None:
    # The MCP Registry rejects metadata whose npm version is not yet visible.
    # npm publish returns before CDN propagation, so the job must wait for the
    # exact version and retry the publish instead of racing it (v0.15.1 through
    # v0.22.0 all failed registry validation with a 404).
    publisher = _job("publish-mcp")

    wait = _named_step(publisher, "Wait for the npm distribution to become visible")
    wait_script = wait["run"]
    assert isinstance(wait_script, str)
    assert "require('./npm/package.json').version" in wait_script
    assert "registry.npmjs.org/jacobian/${version}" in wait_script

    steps = _step_names(publisher)
    assert (
        steps.index("Wait for the npm distribution to become visible")
        < steps.index("Authenticate to MCP Registry")
        < steps.index("Publish server metadata")
    )

    publication = _named_step(publisher, "Publish server metadata")
    publish_script = publication["run"]
    assert isinstance(publish_script, str)
    assert "./mcp-publisher publish" in publish_script
    assert "attempts=5" in publish_script
    assert "sleep" in publish_script


@pytest.mark.parametrize(
    "version,tag,package,lookup,current,outcome",
    [
        ("1.2.3", "latest", "present", "present", "", "skip"),
        ("1.2.3-rc.2", "alpha", "present", "E404", "", "publish"),
        ("1.2.3", "latest", "present", "E404", "1.2.2", "publish"),
        ("1.2.3", "latest", "present", "E503", "", "error"),
        ("1.2.3", "latest", "E503", "E404", "", "error"),
        ("1.2.3", "latest", "E404", "E404", "", "publish"),
        ("1.2.3-rc.2", "alpha", "present", "E404", "1.2.3-beta.10", "publish"),
        ("1.2.3", "latest", "present", "E404", "1.2.10", "rollback"),
        ("1.2.3-rc.2", "alpha", "present", "E404", "1.2.3-rc.10", "rollback"),
    ],
)
def test_npm_release_writes_only_absent_versions(
    tmp_path: Path,
    version: str,
    tag: str,
    package: str,
    lookup: str,
    current: str,
    outcome: str,
) -> None:
    job = _job("publish-npm")
    script = _named_step(job, "Publish npm distribution")["run"]
    assert isinstance(script, str)
    npm_dir = tmp_path / "npm"
    npm_dir.mkdir()
    (npm_dir / "package.json").write_text(json.dumps({"version": version}))
    artifacts = tmp_path / "artifacts" / "npm"
    artifacts.mkdir(parents=True)
    (artifacts / "package.tgz").touch()

    # Execute the release shell with a local registry boundary. Record every
    # mutation so an otherwise successful second write is observable.
    registry = """
npm() {
    if [[ "$1" != view ]]; then
        printf '%s\\n' "$*" >>writes
        return
    fi
    if [[ "$2" == jacobian ]]; then
        local lookup="$PACKAGE"
        local value="$TAGS"
    elif [[ "$2" == "jacobian@$VERSION" ]]; then
        local lookup="$LOOKUP"
        local value="$VERSION"
    else
        return 2
    fi
    if [[ "$lookup" == present ]]; then
        echo "$value"
    else
        printf '{"error":{"code":"%s","detail":"previous request returned E404"}}\\n' "$lookup"
        echo "npm error code $lookup" >&2
        return 1
    fi
}
"""
    run = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", registry + script],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "VERSION": version,
            "PACKAGE": package,
            "TAGS": json.dumps({tag: current} if current else {}),
            "LOOKUP": lookup,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    writes = tmp_path / "writes"
    assert (writes.read_text().splitlines() if writes.exists() else []) == (
        [f"publish artifacts/npm/package.tgz --access public --tag {tag}"]
        if outcome == "publish"
        else []
    )
    assert (run.returncode == 0) == (outcome in {"skip", "publish"}), run.stderr
    if outcome == "rollback":
        assert f"{tag} already points to newer version {current}" in run.stderr


def test_release_please_updates_all_mcp_server_versions() -> None:
    configuration = json.loads(RELEASE_PLEASE_CONFIG.read_text(encoding="utf-8"))
    extra_files = configuration["packages"]["."]["extra-files"]
    server_updates = [
        entry
        for entry in extra_files
        if isinstance(entry, dict) and entry["path"] == "server.json"
    ]

    assert {entry["jsonpath"] for entry in server_updates} == {"$..version"}

    metadata = json.loads(SERVER_METADATA.read_text(encoding="utf-8"))
    assert metadata["version"] == metadata["packages"][0]["version"]


def test_local_diagnostics_are_excluded_from_source_distributions() -> None:
    configuration = loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    exclusions = configuration["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]

    assert "/.diagnostics" in exclusions
    assert "/.diagnostics/**" in exclusions
    assert ".diagnostics/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
