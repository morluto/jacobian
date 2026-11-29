"""Regression tests for the benchmark timing-history lifecycle."""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from datetime import UTC, datetime, timedelta
from importlib.machinery import SourceFileLoader
from itertools import permutations
from pathlib import Path
from types import ModuleType

import pytest


def _script() -> ModuleType:
    path = Path(__file__).parents[2] / ".github/scripts/manage-test-timings"
    loader = SourceFileLoader("manage_test_timings", str(path))
    spec = importlib.util.spec_from_loader("manage_test_timings", loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _artifact_payload(*, generated_at: datetime, duration: int | float = 1.25) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "benchmark-test-durations.json",
            json.dumps(
                {
                    "version": 1,
                    "suite": "benchmark",
                    "source_sha": "a" * 40,
                    "generated_at": generated_at.isoformat(),
                    "python_version": "3.12",
                    "shard_count": 4,
                    "pytest_split_version": "0.11.0",
                    "durations": {
                        "benchmarks/validation/test_example.py::test_case": duration
                    },
                }
            ),
        )
    return buffer.getvalue()


def test_stale_timing_artifact_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _script()
    now = datetime(2026, 8, 27, tzinfo=UTC)
    artifact = {
        "workflow_run": {"id": 1},
        "archive_download_url": "https://example.invalid/timings.zip",
        "created_at": (now - timedelta(days=31)).isoformat(),
    }
    monkeypatch.setattr(
        module,
        "api_json",
        lambda *_args, **_kwargs: {"head_branch": "main", "conclusion": "success"},
    )
    monkeypatch.setattr(
        module,
        "download",
        lambda *_args, **_kwargs: _artifact_payload(generated_at=now),
    )

    with pytest.raises(ValueError, match="timing artifact creation exceeds"):
        module.artifact_durations(
            artifact,
            api="https://api.example.invalid",
            repository="example/repository",
            token="unused",
            suite="benchmark",
            now=now,
        )


def test_fresh_main_timing_artifact_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    now = datetime(2026, 8, 27, tzinfo=UTC)
    artifact = {
        "workflow_run": {"id": 1},
        "archive_download_url": "https://example.invalid/timings.zip",
        "created_at": now.isoformat(),
    }
    monkeypatch.setattr(
        module,
        "api_json",
        lambda *_args, **_kwargs: {
            "head_branch": "main",
            "conclusion": "success",
            "head_sha": "a" * 40,
        },
    )
    monkeypatch.setattr(
        module,
        "download",
        lambda *_args, **_kwargs: _artifact_payload(generated_at=now),
    )

    assert module.artifact_durations(
        artifact,
        api="https://api.example.invalid",
        repository="example/repository",
        token="unused",
        suite="benchmark",
        now=now,
    ) == {"benchmarks/validation/test_example.py::test_case": 1.25}


@pytest.mark.parametrize("seconds", [10**309, 10**400, -1, float("inf"), float("nan")])
def test_prepare_recovers_older_history_after_an_invalid_duration(
    seconds: int | float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script()
    now = datetime.now(UTC)
    nodeid = "benchmarks/validation/test_example.py::test_case"

    def candidate(key: str, days: int) -> dict[str, object]:
        return {
            "id": key,
            "workflow_run": {"id": 1},
            "expired": False,
            "created_at": (now - timedelta(days=days)).isoformat(),
            "archive_download_url": key,
        }

    listing = {"artifacts": [candidate("older", 2), candidate("newer", 1)]}
    run = {"head_branch": "main", "conclusion": "success", "head_sha": "a" * 40}
    monkeypatch.setenv("GH_TOKEN", "unused")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/repository")
    monkeypatch.setattr(
        module, "api_json", lambda url, token: listing if "/artifacts?" in url else run
    )
    downloads = {
        key: _artifact_payload(generated_at=now, duration=duration)
        for key, duration in (("newer", seconds), ("older", 2.5))
    }
    monkeypatch.setattr(module, "download", lambda url, token: downloads[url])
    output = tmp_path / "durations.json"
    module.prepare(output, "benchmark")
    assert json.loads(output.read_text()) == {nodeid: 2.5}


def test_recent_timing_artifact_requires_recent_generation_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    now = datetime(2026, 8, 27, tzinfo=UTC)
    artifact = {
        "workflow_run": {"id": 1},
        "archive_download_url": "https://example.invalid/timings.zip",
        "created_at": now.isoformat(),
    }
    monkeypatch.setattr(
        module,
        "api_json",
        lambda *_args, **_kwargs: {"head_branch": "main", "conclusion": "success"},
    )
    monkeypatch.setattr(
        module,
        "download",
        lambda *_args, **_kwargs: _artifact_payload(
            generated_at=now - timedelta(days=31)
        ),
    )

    with pytest.raises(ValueError, match="timing artifact generation exceeds"):
        module.artifact_durations(
            artifact,
            api="https://api.example.invalid",
            repository="example/repository",
            token="unused",
            suite="benchmark",
            now=now,
        )


def test_timing_artifact_source_must_match_its_successful_workflow_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    now = datetime(2026, 8, 27, tzinfo=UTC)
    artifact = {
        "workflow_run": {"id": 1},
        "archive_download_url": "https://example.invalid/timings.zip",
        "created_at": now.isoformat(),
    }
    monkeypatch.setattr(
        module,
        "api_json",
        lambda *_args, **_kwargs: {
            "head_branch": "main",
            "conclusion": "success",
            "head_sha": "b" * 40,
        },
    )
    monkeypatch.setattr(
        module,
        "download",
        lambda *_args, **_kwargs: _artifact_payload(generated_at=now),
    )

    with pytest.raises(ValueError, match="source SHA does not match"):
        module.artifact_durations(
            artifact,
            api="https://api.example.invalid",
            repository="example/repository",
            token="unused",
            suite="benchmark",
            now=now,
        )


def test_math_timing_history_uses_four_shards_and_math_node_ids() -> None:
    module = _script()

    assert module.shard_count("math") == 4
    assert module.validate_durations(
        {"tests/math/logic/test_cnf.py::test_case": 1.25},
        "math-test-durations.json",
        "math",
    ) == {"tests/math/logic/test_cnf.py::test_case": 1.25}


def test_math_timing_history_admits_more_than_ten_thousand_cases() -> None:
    module = _script()
    durations = {
        f"tests/math/generated/test_{index}.py::test_case": 0.01
        for index in range(10_100)
    }

    assert len(module.validate_durations(durations, "timings.json", "math")) == 10_100


@pytest.mark.parametrize("suite", ["math", "benchmark"])
def test_merge_is_the_pointwise_maximum_in_every_shard_order(
    tmp_path: Path, suite: str
) -> None:
    module = _script()
    prefix = "tests/math" if suite == "math" else "benchmarks/validation"
    shared, first, second = (
        f"{prefix}/test_clock.py::test_{name}" for name in ("shared", "first", "second")
    )
    shards = _merge_inputs(
        tmp_path,
        [{shared: 3.0, first: 0.0}, {shared: 7.0}, {shared: 1.0, second: 2.0}, {}],
    )
    output = tmp_path / f"{suite}-test-durations.json"
    for inputs in permutations(shards):
        module.merge(list(inputs), output, "a" * 40, "3.12", "0.11.0", suite)
        payload = json.loads(output.read_text())
        assert payload["suite"] == suite
        assert payload["shard_count"] == 4
        assert payload["durations"] == {shared: 7.0, first: 0.0, second: 2.0}


def _merge_inputs(tmp_path: Path, shards: list[dict[str, float]]) -> list[Path]:
    inputs = []
    for index, durations in enumerate(shards):
        path = tmp_path / f"shard-{index}.json"
        path.write_text(json.dumps(durations), encoding="utf-8")
        inputs.append(path)
    return inputs


def test_grown_math_history_round_trips_through_artifact_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _script()
    # Real CI shards retain the full baseline plus newly executed test IDs.
    baseline = {
        f"tests/math/test_example.py::test_case[{i}]": 0.01 for i in range(20_011)
    }
    shards = [
        baseline,
        {**baseline, "tests/math/test_new.py::test_case": 1.25},
        baseline,
        baseline,
    ]
    output = tmp_path / "math-test-durations.json"
    module.merge(
        _merge_inputs(tmp_path, shards), output, "a" * 40, "3.12", "0.11.0", "math"
    )
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 3
    assert all("20011" in warning for warning in warnings)
    now = datetime.now(UTC)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, output.name)
    monkeypatch.setattr(module, "download", lambda *_args: buffer.getvalue())
    monkeypatch.setattr(
        module,
        "api_json",
        lambda *_args: {
            "head_branch": "main",
            "conclusion": "success",
            "head_sha": "a" * 40,
        },
    )
    recovered = module.artifact_durations(
        {
            "workflow_run": {"id": 1},
            "archive_download_url": "https://example.invalid/timings.zip",
            "created_at": now.isoformat(),
        },
        api="https://api.example.invalid",
        repository="example/repository",
        token="unused",
        suite="math",
        now=now,
    )
    assert recovered == shards[1]


@pytest.mark.parametrize(
    "suite,prefix", [("math", "tests/math/"), ("benchmark", "benchmarks/validation/")]
)
def test_timing_entry_limit_is_inclusive_and_bounded(suite: str, prefix: str) -> None:
    module = _script()
    durations = {
        f"{prefix}test_case.py::test_case[{i}]": 0.01 for i in range(module.MAX_ENTRIES)
    }
    assert module.validate_durations(durations, "timings.json", suite) == durations
    durations[f"{prefix}test_extra.py::test_case"] = 0.01
    with pytest.raises(ValueError, match="timing entries"):
        module.validate_durations(durations, "timings.json", suite)


def test_merge_rejects_oversized_union_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script()
    monkeypatch.setattr(module, "MAX_ENTRIES", 3)
    shards = [{f"tests/math/test_case.py::test_case[{i}]": 0.01} for i in range(4)]
    output = tmp_path / "history.json"
    with pytest.raises(ValueError, match="timing entries"):
        module.merge(
            _merge_inputs(tmp_path, shards), output, "a" * 40, "3.12", "0.11.0", "math"
        )
    assert not output.exists()


def test_merge_rejects_oversized_envelope_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script()
    monkeypatch.setattr(module, "MAX_BYTES", 256)
    shards = [{f"tests/math/test_case.py::test_case[{i}]": 0.01} for i in range(4)]
    output = tmp_path / "history.json"
    with pytest.raises(ValueError, match="bytes"):
        module.merge(
            _merge_inputs(tmp_path, shards), output, "a" * 40, "3.12", "0.11.0", "math"
        )
    assert not output.exists()


def test_json_byte_limit_is_inclusive_and_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    monkeypatch.setattr(module, "MAX_BYTES", 4)
    assert module.load_json_bytes(b"{}  ", "timings.json") == {}
    with pytest.raises(ValueError, match="bytes"):
        module.load_json_bytes(b"{}   ", "timings.json")
