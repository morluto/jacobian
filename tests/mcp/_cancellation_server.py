"""Synthetic process-backed server used only by MCP cancellation tests."""

from __future__ import annotations

import os
import sys

from pydantic import Field

from jacobian._models import StrictModel
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import MathTool
from jacobian.math.number_theory._divisibility import DIVISIBILITY_OPERATIONS
from jacobian.mcp.delivery import ResultDelivery
from jacobian.mcp.runtime import AppState
from jacobian.mcp.server import _build_server
from jacobian.process import run_bounded_process


class ProcessRequest(StrictModel):
    marker: str = Field(min_length=1, max_length=4_096)


class ProcessResult(StrictModel):
    cancelled: bool


def _run_process(request: ProcessRequest) -> ProcessResult:
    completed = run_bounded_process(
        [
            sys.executable,
            "-c",
            (
                "import json, os, pathlib, signal, subprocess, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                # SIG_IGN survives exec. Publish both PIDs in one rename.
                "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                "marker=pathlib.Path(sys.argv[1]); tmp=marker.with_suffix('.tmp'); "
                "tmp.write_text(json.dumps([os.getpid(), child.pid])); tmp.replace(marker); "
                "time.sleep(30)"
            ),
            request.marker,
        ],
        input_bytes=b"",
        timeout_seconds=20,
        environment=dict(os.environ),
        stdout_limit=4_096,
        stderr_limit=4_096,
    )
    return ProcessResult(cancelled=completed.cancelled)


def main() -> None:
    operation = MathTool(
        operation_id="test.process.wait",
        title="Wait in an owned process tree",
        description="Synthetic bounded process used only by MCP regression tests.",
        request_type=ProcessRequest,
        result_type=ProcessResult,
        run=_run_process,
    )
    _build_server(
        state=AppState(
            operation_catalog=Catalog((*DIVISIBILITY_OPERATIONS, operation)),
            result_delivery=ResultDelivery(4096)
            if "--bounded-delivery" in sys.argv[1:]
            else None,
        )
    ).run("stdio")


if __name__ == "__main__":
    main()
