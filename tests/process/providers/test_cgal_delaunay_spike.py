from __future__ import annotations

import json
import lzma
from pathlib import Path
from typing import Any, TypedDict, cast

from benchmarks.tooling.providers.cgal import run_spike
from tests.process.providers._spike_support import (
    _archive,
    _request,
    _result,
    _run_expected,
    _runner,
    _sha256,
)
from tools.command_runner import ToolCommandResult

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _base_pin() -> dict[str, Any]:
    path = PROJECT_ROOT / "tests/fixtures/providers/cgal/cgal_delaunay_pin.json"
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


class _Inputs(TypedDict):
    executable: Path
    source_archive: Path
    pin_path: Path


def _run(inputs: _Inputs, *outcomes: ToolCommandResult) -> dict[str, Any]:
    runner = _runner(outcomes)
    commands = ("--version", "--unique", "--cocircular")
    expected = tuple(
        _request(
            inputs["executable"],
            (argument,),
            environment={"LANG": "C", "LC_ALL": "C", "TZ": "UTC"},
            cwd=PROJECT_ROOT,
            timeout_seconds=5,
            stdout_limit_bytes=32_768,
            stderr_limit_bytes=16_384,
        )
        for argument in commands
    )
    return _run_expected(
        lambda: run_spike(cwd=PROJECT_ROOT, runner=runner, **inputs), runner, expected
    )


def _fixture(tmp_path: Path) -> _Inputs:
    executable = tmp_path / "cgal-spike"
    executable.touch()
    archive = tmp_path / "CGAL-6.2-library.tar.xz"
    _archive(
        archive,
        {
            "CGAL-6.2/include/CGAL/version.h": b"#define CGAL_VERSION 6.2\n",
            "CGAL-6.2/include/CGAL/Delaunay_triangulation_2.h": (
                b"SPDX-License-Identifier: GPL-3.0-or-later OR LicenseRef-Commercial\n"
            ),
        },
    )
    pin = _base_pin()
    pin["archive_sha256"] = _sha256(archive.read_bytes())
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin), encoding="utf-8")
    return _Inputs(executable=executable, source_archive=archive, pin_path=pin_path)


def _version() -> ToolCommandResult:
    return _result(
        stdout=(
            b"jacobian.cgal-delaunay-spike/v1 CGAL 6.2\ncompiler 13.3.0\nboost 1_79\n"
        )
    )


def test_exact_delaunay_spike_passes_but_defers_production(tmp_path: Path) -> None:
    cases = _base_pin()["reproductions"]
    report = _run(
        _fixture(tmp_path),
        _version(),
        *(
            _result(stdout=cases[name]["expected_output"].encode())
            for name in ("unique", "cocircular")
        ),
    )

    assert report["status"] == "COMPLETED"
    assert report["conclusion"] == "SPIKE_PASSED_PRODUCTION_DEFERRED"
    assert report["provider"]["license"]["open_source_id"] == "GPL-3.0-or-later"
    assert report["provider"]["distribution_decision"] == (
        "DO_NOT_DISTRIBUTE_WITH_MIT_CORE"
    )
    assert report["provider"]["toolchain"]["support"] == "SUPPORTED"
    assert not any(
        "below the CGAL 6.2 documented GNU support floor" in limitation
        for limitation in report["limitations"]
    )
    assert report["checker_feasibility"]["decision"] == "REVISE"
    assert report["operation_ids_registered"] == []


def test_absent_provider_is_an_explicit_non_conclusion(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    inputs["executable"].unlink()
    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert report["status"] == "UNAVAILABLE"
    assert report["conclusion"] == "NO_CONCLUSION"
    assert report["diagnostic"]["code"] == "PROVIDER_FILE_UNAVAILABLE"
    assert report["operation_ids_registered"] == []


def test_source_version_mismatch_fails_before_execution(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    report = run_spike(
        cwd=PROJECT_ROOT,
        executable=inputs["executable"],
        source_archive=inputs["source_archive"],
        runner=_runner([]),
    )

    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "SOURCE_VERSION_MISMATCH"


def test_protocol_version_and_malformed_result_fail_closed(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    wrong_version = _run(inputs, _result(stdout=b"CGAL 6.1\n"))
    malformed = _run(inputs, _version(), _result(stdout=b"partial triangulation\n"))

    assert wrong_version["diagnostic"]["code"] == "PROVIDER_VERSION_MISMATCH"
    assert malformed["diagnostic"]["code"] == "REPRODUCTION_MISMATCH"
    assert wrong_version["conclusion"] == malformed["conclusion"] == "NO_CONCLUSION"


def test_timeout_and_crash_are_distinct_non_conclusions(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    timed_out = _run(inputs, _result(timed_out=True))
    crashed = _run(inputs, _result(returncode=9))

    assert (timed_out["status"], timed_out["diagnostic"]["code"]) == (
        "TIMEOUT",
        "PROVIDER_TIMEOUT",
    )
    assert (crashed["status"], crashed["diagnostic"]["code"]) == (
        "ERROR",
        "PROVIDER_CRASH",
    )


def test_malformed_xz_archive_does_not_escape_as_an_exception(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)
    archive = inputs["source_archive"]
    archive.write_bytes(lzma.compress(b"not a tar archive"))
    pin = _base_pin()
    pin["archive_sha256"] = _sha256(archive.read_bytes())
    inputs["pin_path"].write_text(json.dumps(pin), encoding="utf-8")
    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "SOURCE_ARCHIVE_MALFORMED"


def test_incomplete_pin_is_a_typed_non_conclusion(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    pin = inputs["pin_path"]
    payload = json.loads(pin.read_text(encoding="utf-8"))
    del payload["reproductions"]["unique"]["scope"]
    pin.write_text(json.dumps(payload), encoding="utf-8")

    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert report["status"] == "ERROR"
    assert report["diagnostic"]["code"] == "INVALID_SPIKE_PIN"


def test_non_finite_timeout_is_rejected_before_launch(tmp_path: Path) -> None:
    report = run_spike(
        cwd=PROJECT_ROOT,
        executable=tmp_path / "missing",
        source_archive=tmp_path / "absent",
        runner=_runner([]),
        timeout_seconds=float("nan"),
    )

    assert report["status"] == "ERROR"
    assert report["diagnostic"]["code"] == "INVALID_TIMEOUT"
