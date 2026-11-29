"""A real valid worker result expiring during parsing is not malformed output."""

import time
from functools import partial
from threading import Event
from typing import Any

import pytest

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    request_cancellation,
    request_execution,
)
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.graphs.optimization import _chromatic_number, _invariants
from jacobian.math.graphs.optimization._coloring_models import (
    GraphChromaticNumberOutput,
    GraphChromaticNumberRequest,
)
from jacobian.math.graphs.optimization._models import GraphOptimizationRequest
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.process import BoundedProcessResult


def _completed(
    *,
    returncode: int | None = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
    stdout_exceeded: bool = False,
    stderr_exceeded: bool = False,
    timed_out: bool = False,
    cancelled: bool = False,
) -> BoundedProcessResult:
    """Name the operational state instead of repeating result fields."""
    return BoundedProcessResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        stdout_exceeded=stdout_exceeded,
        stderr_exceeded=stderr_exceeded,
        timed_out=timed_out,
        cancelled=cancelled,
    )


@pytest.mark.parametrize("kind", ["chromatic", "clique"])
@pytest.mark.parametrize("cancel", [False, True])
def test_control_expiry_after_real_response_validation(
    monkeypatch: pytest.MonkeyPatch, kind: str, cancel: bool
) -> None:
    graph = SimpleUndirectedGraph(vertices=("a", "b"), edges=(("a", "b"),))
    if kind == "chromatic":
        module: Any = _chromatic_number
        request: Any = GraphChromaticNumberRequest.model_validate(
            {"graph": graph, "resource_budget": {"wall_seconds": 1}}
        )
        result_model: Any = GraphChromaticNumberOutput
        payload = {
            "status": "EXACT",
            "order": 2,
            "chromatic_number": 2,
            "lower_bound": 2,
            "upper_bound": 2,
            "coloring": {"a": 0, "b": 1},
            "solver_status": "SPECIAL_CASE",
            "tested": [],
            "detail": "One edge requires two colors",
            "lower_clique": ["a", "b"],
            "refutation": "",
        }
        execute = module._search_chromatic_number
    else:
        module = _invariants
        request = GraphOptimizationRequest.model_validate(
            {"graph": graph, "resource_budget": {"wall_seconds": 1}}
        )
        expected = module._clique_execute_kernel(request)
        result_model = type(expected)
        payload = expected.model_dump(mode="json")
        execute = module._clique_execute
    response = _completed(stdout=encode_worker_result_frame(payload))
    monkeypatch.setattr(module, "run_bounded_process", lambda *a, **_kwargs: response)
    now = [0.0]
    event = Event()
    original = result_model.model_validate
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    assert execute(request).status == "EXACT"

    def delayed(cls: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(value, *args, **kwargs)
        if cancel:
            event.set()
        else:
            now[0] = 2.0
        return result

    monkeypatch.setattr(result_model, "model_validate", classmethod(delayed))
    with request_cancellation(event):
        if cancel:
            with pytest.raises(OperationExecutionCancelledError):
                execute(request)
        else:
            with pytest.raises(OperationExecutionTimeoutError):
                execute(request)


def test_augmentation_noop_expiry_is_an_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.graphs.triangle_free_diameter_augmentation import (
        _augmentation_z3 as module,
    )
    from jacobian.math.graphs.triangle_free_diameter_augmentation._models import (
        TriangleFreeDiameterAugmentationBudget,
    )

    graph = SimpleUndirectedGraph(vertices=("a", "b"), edges=(("a", "b"),))
    now = [0.0]
    original = module._diameter

    def delayed(value: SimpleUndirectedGraph) -> int | None:
        result = original(value)
        now[0] = 2.0
        return result

    monkeypatch.setattr(module, "_diameter", delayed)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    with pytest.raises(OperationExecutionTimeoutError):
        module.solve_triangle_free_diameter_augmentation_values(
            graph, 1, TriangleFreeDiameterAugmentationBudget(wall_seconds=1)
        )


@pytest.mark.parametrize("cancel", [False, True])
def test_hypergraph_response_validation_control_outcome(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    from jacobian.math.combinatorics.finite_structures.hypergraphs import (
        _independence_z3 as module,
    )
    from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
        FiniteHypergraph,
        HypergraphIndependenceBudget,
        HypergraphIndependenceResult,
    )

    source = FiniteHypergraph(vertices=("a", "b", "c"), edges=(("edge", ("a", "b")),))
    budget = HypergraphIndependenceBudget(wall_seconds=1)
    response = {
        "status": "EXACT",
        "witness_indices": [0, 2],
        "solver_calls": 1,
        "refutation": "0",
    }
    monkeypatch.setattr(
        module, "_run_independence_worker", lambda *a, **_kwargs: response
    )
    now = [0.0]
    event = Event()
    original = HypergraphIndependenceResult._require_source_claim

    def delayed(result: HypergraphIndependenceResult) -> None:
        original(result)
        if cancel:
            event.set()
        else:
            now[0] = 2.0

    monkeypatch.setattr(HypergraphIndependenceResult, "_require_source_claim", delayed)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    with request_cancellation(event):
        if cancel:
            with pytest.raises(OperationExecutionCancelledError):
                module.solve_independence_number(source, budget)
        else:
            with pytest.raises(OperationExecutionTimeoutError):
                module.solve_independence_number(source, budget)


def test_hypergraph_worker_timeout_is_not_solver_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.combinatorics.finite_structures.hypergraphs import (
        _independence_z3 as module,
    )
    from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
        FiniteHypergraph,
        HypergraphIndependenceBudget,
    )

    source = FiniteHypergraph(vertices=("a", "b", "c"), edges=(("edge", ("a", "b")),))
    monkeypatch.setattr(
        module,
        "run_bounded_process",
        lambda *a, **_kwargs: _completed(returncode=None, timed_out=True),
    )
    with pytest.raises(OperationExecutionTimeoutError):
        module.solve_independence_number(
            source, HypergraphIndependenceBudget(wall_seconds=1)
        )


@pytest.mark.parametrize("hypergraph", [False, True])
def test_local_independence_verification_uses_the_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch, hypergraph: bool
) -> None:
    if hypergraph:
        from jacobian.math.combinatorics.finite_structures.hypergraphs import (
            FiniteHypergraph,
            independence_number,
            verify_independence_number,
        )

        claim = independence_number(FiniteHypergraph(vertices=("a", "b"), edges=()))
        verify = partial(verify_independence_number, claim)
    else:
        from jacobian.math.graphs import (
            independence_number as graph_independence_number,
        )
        from jacobian.math.graphs import (
            verify_independence_number as verify_graph_independence,
        )

        graph_claim = graph_independence_number(
            SimpleUndirectedGraph(vertices=("a", "b"), edges=())
        )
        verify = partial(verify_graph_independence, graph_claim)

    now = [103.5]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    with request_execution(100.0):
        assert verify()
        now[0] = 105.0
        with pytest.raises(OperationExecutionTimeoutError):
            verify()


@pytest.mark.parametrize("cancel", [False, True])
def test_expiry_during_finite_graph_witness_check_precedes_invalid_witness(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    from jacobian.math.graphs.optimization import _finite_optimization as module

    graph = SimpleUndirectedGraph(vertices=("a", "b"), edges=(("a", "b"),))
    request = GraphOptimizationRequest.model_validate(
        {"graph": graph, "resource_budget": {"wall_seconds": 1}}
    )
    operation = module.DOMINATION_MINIMUM_OPERATION
    expected = module._run_worker_kernel(operation.operation_id, request)
    monkeypatch.setattr(
        module,
        "run_bounded_process",
        lambda *a, **_kwargs: _completed(
            stdout=encode_worker_result_frame(expected.model_dump(mode="json"))
        ),
    )
    now = [0.0]
    event = Event()

    def delayed(*args: object) -> bool:
        if cancel:
            event.set()
        else:
            now[0] = 2.0
        return False

    monkeypatch.setattr(module, "_valid_witness", delayed)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    with request_cancellation(event):
        if cancel:
            with pytest.raises(OperationExecutionCancelledError):
                operation.run(request)
        else:
            with pytest.raises(OperationExecutionTimeoutError):
                operation.run(request)
