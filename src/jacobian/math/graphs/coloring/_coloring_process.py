"""Killable process boundary for bounded graph-coloring solver calls."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, Never, overload

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
    lease_operation_phases,
    require_execution_deadline,
)
from jacobian.math.graphs.coloring._models import (
    _incident_edge_index_pairs_for_canonical_graph,
)
from jacobian.math.graphs.values import (
    IndexedSimpleUndirectedGraph,
    SimpleUndirectedGraph,
)
from jacobian.process import (
    ProcessResourceLimits,
    check_bounded_process_result,
    decode_checked_worker_output,
    run_bounded_process,
    worker_environment,
)

_COLORING_WORKER = Path(__file__).with_name("_worker.py")
_COLORING_WORKER_WALL_SECONDS = 30
_WORKER_OUTPUT_BYTES = 64 * 1024
_WORKER_ERROR_BYTES = 16_384
_WORKER_ADDRESS_SPACE_BYTES = 1_536 * 1024 * 1024
_WORKER_FILE_SIZE_BYTES = 1_024 * 1_024


def _unknown_outcome(reason: str) -> Never:
    if "max-conflicts-reached" in reason:
        raise OperationResourceExhaustedError(ExecutionResource.WORK)
    raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)


def _decide_coloring(solver: Any, variables: list[Any]) -> tuple[int, ...] | None:
    import z3

    outcome = solver.check()
    if outcome == z3.sat:
        model = solver.model()
        return tuple(model.eval(color).as_long() for color in variables)
    if outcome == z3.unsat:
        return None
    _unknown_outcome(solver.reason_unknown())


def run_k_colorability_solver_kernel(
    graph: IndexedSimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
) -> tuple[int, ...] | None:
    """Run one bounded vertex-coloring Z3 transaction."""

    import z3

    try:
        solver = z3.Solver()
        solver.set("max_conflicts", solver_conflicts)
        vertex_colors = [
            z3.Int(f"color_{vertex}") for vertex in range(graph.vertex_count)
        ]
        solver.add(*(z3.And(color >= 0, color < colors) for color in vertex_colors))
        solver.add(*(vertex_colors[u] != vertex_colors[v] for u, v in graph.edges))
        return _decide_coloring(solver, vertex_colors)
    except z3.Z3Exception as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


def run_edge_coloring_solver_kernel(
    graph: SimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
) -> tuple[int, ...] | None:
    """Run one bounded edge-coloring Z3 transaction."""

    import z3

    try:
        solver = z3.Solver()
        solver.set("max_conflicts", solver_conflicts)
        edge_colors = [z3.Int(f"c_{index}") for index in range(len(graph.edges))]
        solver.add(*(z3.And(color >= 0, color < colors) for color in edge_colors))
        for first, second in _incident_edge_index_pairs_for_canonical_graph(graph):
            solver.add(edge_colors[first] != edge_colors[second])
        return _decide_coloring(solver, edge_colors)
    except z3.Z3Exception as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


def run_precoloring_edge_repair_solver_kernel(
    graph: IndexedSimpleUndirectedGraph,
    colors: int,
    fixed_colors: tuple[tuple[int, int], ...],
    solver_conflicts: int,
) -> tuple[int, ...]:
    """Run one bounded minimum-monochromatic-edge optimization transaction."""

    import z3

    try:
        optimizer = z3.Optimize()
        optimizer.set("max_conflicts", solver_conflicts)
        vertex_colors = [
            z3.Int(f"color_{vertex}") for vertex in range(graph.vertex_count)
        ]
        optimizer.add(*(z3.And(color >= 0, color < colors) for color in vertex_colors))
        optimizer.add(
            *(vertex_colors[vertex] == color for vertex, color in fixed_colors)
        )
        repair_objective = z3.Sum(
            [
                z3.If(vertex_colors[left] == vertex_colors[right], 1, 0)
                for left, right in graph.edges
            ]
        )
        repair_cost = optimizer.minimize(repair_objective)
        outcome = optimizer.check()
        if outcome == z3.sat:
            # An interrupted optimization still reports sat with only an
            # incumbent witness, so proven bounds are required for optimality,
            # and the returned model must attain the proven bound.
            lower = repair_cost.lower()
            upper = repair_cost.upper()
            if (
                not z3.is_int_value(lower)
                or not z3.is_int_value(upper)
                or lower.as_long() != upper.as_long()
            ):
                raise OperationResourceExhaustedError(ExecutionResource.WORK)
            model = optimizer.model()
            model_value = model.eval(repair_objective, model_completion=True)
            if (
                not z3.is_int_value(model_value)
                or model_value.as_long() != lower.as_long()
            ):
                raise OperationResourceExhaustedError(ExecutionResource.WORK)
            return tuple(model.eval(color).as_long() for color in vertex_colors)
        if outcome == z3.unsat:
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
        _unknown_outcome(optimizer.reason_unknown())
    except z3.Z3Exception as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


@overload
def run_coloring_worker(
    kind: Literal["precoloring_edge_repair"],
    graph: IndexedSimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
    fixed_colors: tuple[tuple[int, int], ...],
) -> tuple[int, ...]: ...


@overload
def run_coloring_worker(
    kind: Literal["edge"],
    graph: SimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
) -> tuple[int, ...] | None: ...


@overload
def run_coloring_worker(
    kind: Literal["vertex"],
    graph: IndexedSimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
) -> tuple[int, ...] | None: ...


def run_coloring_worker(
    kind: Literal["vertex", "edge", "precoloring_edge_repair"],
    graph: IndexedSimpleUndirectedGraph | SimpleUndirectedGraph,
    colors: int,
    solver_conflicts: int,
    fixed_colors: tuple[tuple[int, int], ...] = (),
) -> tuple[int, ...] | None:
    """Run one complete coloring solver transaction in an isolated worker."""

    lease = lease_operation_phases(
        _COLORING_WORKER_WALL_SECONDS,
        admitted_response_bytes=_WORKER_OUTPUT_BYTES,
        validation_work=len(graph.edges),
    )
    try:
        with TemporaryDirectory(prefix="jacobian-graph-coloring-") as directory:
            remaining_seconds = lease.backend_deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise OperationExecutionTimeoutError(
                    "coloring backend lease expired",
                    configured_seconds=_COLORING_WORKER_WALL_SECONDS,
                )
            completed = run_bounded_process(
                [sys.executable, str(_COLORING_WORKER)],
                input_bytes=json.dumps(
                    {
                        "_deadline": lease.backend_deadline,
                        "kind": kind,
                        "graph": graph.model_dump(mode="json"),
                        "colors": colors,
                        "solver_conflicts": solver_conflicts,
                        "fixed_colors": fixed_colors,
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8"),
                timeout_seconds=remaining_seconds,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=_WORKER_OUTPUT_BYTES,
                stderr_limit=_WORKER_ERROR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=_COLORING_WORKER_WALL_SECONDS,
                    address_space_bytes=_WORKER_ADDRESS_SPACE_BYTES,
                    file_size_bytes=_WORKER_FILE_SIZE_BYTES,
                ),
                cwd=directory,
            )
    except OSError as exc:
        raise OperationBackendError(BackendFailureReason.STARTUP) from exc
    check_bounded_process_result(completed)

    def decode_result(payload: object) -> tuple[int, ...] | None:
        if not isinstance(payload, dict) or payload.keys() != {"outcome", "coloring"}:
            raise ValueError("invalid coloring worker frame")
        outcome, coloring = payload["outcome"], payload["coloring"]
        if (
            kind != "precoloring_edge_repair"
            and outcome == "unsat"
            and coloring is None
        ):
            return None
        expected = "optimal" if kind == "precoloring_edge_repair" else "sat"
        if outcome != expected or not isinstance(coloring, list):
            raise ValueError("worker outcome does not match the requested coloring")
        count = (
            len(graph.edges)
            if isinstance(graph, SimpleUndirectedGraph)
            else graph.vertex_count
        )
        if len(coloring) != count or any(
            type(c) is not int or not 0 <= c < colors for c in coloring
        ):
            raise ValueError(
                "worker coloring does not cover the requested axis and palette"
            )
        if isinstance(graph, SimpleUndirectedGraph):
            used: set[tuple[str, int]] = set()
            for edge, color in zip(graph.edges, coloring, strict=True):
                for vertex in edge:
                    if (vertex, color) in used:
                        raise ValueError("incident edges share a color")
                    used.add((vertex, color))
        elif kind == "vertex":
            if any(coloring[u] == coloring[v] for u, v in graph.edges):
                raise ValueError("adjacent vertices share a color")
        elif any(coloring[v] != c for v, c in fixed_colors):
            raise ValueError("worker coloring violates a fixed vertex color")
        return tuple(coloring)

    return decode_checked_worker_output(
        completed.stdout,
        decode_result=decode_result,
        checkpoint=lambda: require_execution_deadline(lease.operation_deadline),
    )


__all__ = [
    "run_coloring_worker",
    "run_edge_coloring_solver_kernel",
    "run_k_colorability_solver_kernel",
    "run_precoloring_edge_repair_solver_kernel",
]
