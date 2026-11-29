"""Regression tests binding independence-number results to their source graph."""

from __future__ import annotations

import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, pairwise
from pathlib import Path
from time import monotonic
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian._execution import (
    OperationBackendError,
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    request_execution,
)
from jacobian._worker_protocol import (
    encode_worker_result_frame,
)
from jacobian.math.graphs import _independence_z3 as z3_backend
from jacobian.math.graphs.independence import (
    IndependenceNumberBudget,
    IndependenceNumberRequest,
    IndependenceNumberResult,
    verify_independence_number,
)
from jacobian.math.graphs.independence import (
    _compute_independence_number as solve_independence_number,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.process import (
    BoundedProcessResult,
    ProcessResourceLimits,
    run_bounded_process,
)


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


def _graph(
    vertices: tuple[str, ...], edges: tuple[tuple[str, str], ...]
) -> SimpleUndirectedGraph:
    return SimpleUndirectedGraph(vertices=vertices, edges=edges)


def _path_graph() -> SimpleUndirectedGraph:
    return _graph(("a", "b", "c"), (("a", "b"), ("b", "c")))


def test_budget_exposes_only_enforced_limits() -> None:
    assert (
        "max_solver_calls"
        not in IndependenceNumberBudget.model_json_schema()["properties"]
    )
    with pytest.raises(ValidationError):
        IndependenceNumberBudget.model_validate({"max_solver_calls": 1})


def test_producer_results_parse_structurally() -> None:
    empty = solve_independence_number(IndependenceNumberRequest(graph=_graph((), ())))
    assert empty.status == "EXACT"
    assert empty.optimum_value == 0
    reparsed_empty = IndependenceNumberResult.model_validate(empty.model_dump())
    assert reparsed_empty == empty

    complete = solve_independence_number(
        IndependenceNumberRequest(graph=_graph(("a", "b"), (("a", "b"),)))
    )
    assert complete.status == "EXACT"
    assert complete.optimum_value == 1
    assert complete.witness_vertices in (("a",), ("b",))

    disconnected = solve_independence_number(
        IndependenceNumberRequest(graph=_graph(("a", "b", "c", "d"), (("a", "b"),)))
    )
    assert disconnected.optimum_value == 3

    nonunique = solve_independence_number(
        IndependenceNumberRequest(graph=_graph(("a", "b"), ()))
    )
    assert nonunique.optimum_value == 2
    assert nonunique.witness_vertices == ("a", "b")
    assert IndependenceNumberResult.model_validate(nonunique.model_dump()) == nonunique


def test_witness_membership_and_edge_freedom_are_enforced() -> None:
    request = IndependenceNumberRequest(graph=_path_graph())
    result = solve_independence_number(request)
    assert result.optimum_value == 2
    dumped = result.model_dump()

    nonexistent = copy.deepcopy(dumped)
    nonexistent["witness_vertices"] = ["a", "zz"]
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(nonexistent)

    added_edge = copy.deepcopy(dumped)
    added_edge["graph"]["edges"] = [
        ["a", "b"],
        ["b", "c"],
        ["a", "c"],
    ]
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(added_edge)

    foreign_graph = copy.deepcopy(dumped)
    foreign_graph["graph"] = {
        "vertices": ["a", "b", "c", "d"],
        "edges": [["a", "d"]],
    }
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(foreign_graph)


def test_field_mutations_are_rejected() -> None:
    request = IndependenceNumberRequest(graph=_path_graph())
    result = solve_independence_number(request)
    dumped = result.model_dump()

    forged_order = copy.deepcopy(dumped)
    forged_order["order"] = 7
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(forged_order)

    unsorted_witness = copy.deepcopy(dumped)
    if len(unsorted_witness["witness_vertices"]) > 1:
        unsorted_witness["witness_vertices"] = list(
            reversed(unsorted_witness["witness_vertices"])
        )
        with pytest.raises(ValidationError):
            IndependenceNumberResult.model_validate(unsorted_witness)

    cardinality_break = copy.deepcopy(dumped)
    cardinality_break["incumbent_value"] = result.incumbent_value + 1
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(cardinality_break)

    bound_break = copy.deepcopy(dumped)
    bound_break["lower_bound"] = result.lower_bound + 1
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(bound_break)

    unknown_with_optimum = copy.deepcopy(dumped)
    unknown_with_optimum["status"] = "UNKNOWN"
    unknown_with_optimum["termination_reason"] = "SOLVER_UNKNOWN"
    unknown_with_optimum["upper_bound"] = result.order
    unknown_with_optimum["optimum_value"] = result.optimum_value
    with pytest.raises(ValidationError, match="cannot claim an optimum"):
        IndependenceNumberResult.model_validate(unknown_with_optimum)


@pytest.mark.parametrize("status", ("EXACT", "UNKNOWN"))
@pytest.mark.parametrize(
    ("reason", "expected_status"),
    (
        ("OPTIMUM_ESTABLISHED", "EXACT"),
        ("SPECIAL_CASE", "EXACT"),
        ("WALL_TIME", "UNKNOWN"),
        ("SOLVER_UNKNOWN", "UNKNOWN"),
        ("SOLVER_UNSAT", "UNKNOWN"),
    ),
)
def test_termination_reason_matches_result_state(
    status: str, reason: str, expected_status: str
) -> None:
    exact = status == "EXACT"
    graph = _path_graph() if reason != "SPECIAL_CASE" else _graph((), ())
    witness = ("a", "c") if graph.vertices and exact else ()
    result = {
        "graph": graph.model_dump(mode="json"),
        "status": status,
        "order": len(graph.vertices),
        "optimum_value": len(witness) if exact else None,
        "incumbent_value": len(witness),
        "lower_bound": len(witness),
        "upper_bound": len(witness) if exact else len(graph.vertices),
        "witness_vertices": witness,
        "termination_reason": reason,
        "detail": "Independently constructed search outcome",
    }
    encoded = json.dumps(result)
    if status == expected_status:
        assert IndependenceNumberResult.model_validate_json(encoded).status == status
    else:
        with pytest.raises(ValidationError, match="termination reason"):
            IndependenceNumberResult.model_validate_json(encoded)


def test_matching_via_edge_intersection_composition() -> None:
    """The Atlas move dual -> edge-intersection -> independence stays bound.

    The triangle hypergraphs of K4 and K5 have pairwise-intersecting
    hyperedges, so their edge-intersection graphs are complete and the
    matching numbers replay as one.
    """

    from itertools import combinations

    for order in (4, 5):
        triangles = [frozenset(c) for c in combinations(range(order), 3)]
        count = len(triangles)
        pairs = tuple(
            (f"t{i}", f"t{j}")
            for i in range(count)
            for j in range(i + 1, count)
            if triangles[i] & triangles[j]
        )
        graph = _graph(tuple(f"t{i}" for i in range(count)), pairs)
        result = solve_independence_number(IndependenceNumberRequest(graph=graph))
        assert result.status == "EXACT"
        assert result.optimum_value == 1


def _matching_graph(edges: int) -> SimpleUndirectedGraph:
    return _graph(
        tuple(f"m{index:02d}" for index in range(2 * edges)),
        tuple((f"m{2 * index:02d}", f"m{2 * index + 1:02d}") for index in range(edges)),
    )


def test_matching_produced_exact_result_reparses() -> None:
    """The reported rejection case: 15 disjoint edges, order 30, optimum 15.

    The producing solve must emit an ``EXACT`` payload whose serialized
    output loads back structurally as an equal ``IndependenceNumberResult``.
    """

    graph = _matching_graph(15)
    result = solve_independence_number(IndependenceNumberRequest(graph=graph))
    assert result.status == "EXACT"
    assert result.optimum_value == 15
    assert result.order == 30
    assert result.termination_reason == "OPTIMUM_ESTABLISHED"
    reparsed = IndependenceNumberResult.model_validate(result.model_dump())
    assert reparsed == result


def test_structured_disjoint_graphs_return_exact_results() -> None:

    cycle_vertices = []
    cycle_edges = []
    for component in range(10):
        ids = [f"c{component}_{index}" for index in range(5)]
        cycle_vertices += ids
        for index in range(5):
            left, right = sorted((ids[index], ids[(index + 1) % 5]))
            cycle_edges.append((left, right))
    cycles = _graph(tuple(cycle_vertices), tuple(cycle_edges))
    mixed = _graph(
        ("i0", "i1", "i2", "p0", "p1", "p2"),
        (("p0", "p1"), ("p1", "p2")),
    )

    for graph, expected in ((cycles, 20), (mixed, 5)):
        result = solve_independence_number(IndependenceNumberRequest(graph=graph))
        assert result.status == "EXACT"
        assert result.optimum_value == expected
        reparsed = IndependenceNumberResult.model_validate(result.model_dump())
        assert reparsed == result


class _StubBound:
    """A Z3 objective bound carrying a concrete integer estimate."""

    def __init__(self, value: int) -> None:
        self._value = value

    def as_long(self) -> int:
        return self._value


class _StubVariable:
    def __init__(self, name: str) -> None:
        self.name = name


class _StubModel:
    def eval(self, variable: _StubVariable, model_completion: bool) -> bool:
        assert model_completion is True
        return variable.name.endswith("_0")


class _StubObjective:
    """Open Optimize bounds: proven incumbent 1, unproven estimate 2."""

    def lower(self) -> _StubBound:
        return _StubBound(1)

    def upper(self) -> _StubBound:
        return _StubBound(2)


class _StubClosedObjective(_StubObjective):
    def lower(self) -> _StubBound:
        return _StubBound(1)

    def upper(self) -> _StubBound:
        return _StubBound(1)


class _StubOptimizer:
    def set(self, *args: object, **kwargs: object) -> None:
        return None

    def add(self, *args: object) -> None:
        return None

    def maximize(self, expression: object) -> _StubObjective:
        return _StubObjective()

    def check(self) -> int:
        return _StubZ3.sat

    def model(self) -> _StubModel:
        return _StubModel()


class _StubZ3:
    """Minimal Optimize surface: sat with one selected vertex, open bounds."""

    sat = 1
    unsat = -1

    def Bool(self, name: str) -> _StubVariable:  # noqa: N802 (z3 API mirror)
        return _StubVariable(name)

    @staticmethod
    def Or(*expressions: object) -> object:  # noqa: N802 (z3 API mirror)
        return expressions

    @staticmethod
    def Not(expression: object) -> object:  # noqa: N802 (z3 API mirror)
        return expression

    @staticmethod
    def Sum(expressions: list[object]) -> object:  # noqa: N802 (z3 API mirror)
        return expressions

    @staticmethod
    def If(  # noqa: N802 (z3 API mirror)
        condition: object, then: object, otherwise: object
    ) -> object:
        assert condition is not None and otherwise is not None
        return then

    @staticmethod
    def is_true(value: object) -> bool:
        return value is True

    @staticmethod
    def is_int_value(value: object) -> bool:
        return isinstance(value, _StubBound)

    Optimize = _StubOptimizer


class _StubClosedCardinalityOptimizer(_StubOptimizer):
    def maximize(self, expression: object) -> _StubObjective:
        return _StubClosedObjective()


class _StubClosedCardinalityZ3(_StubZ3):
    Optimize = _StubClosedCardinalityOptimizer


def _triangle_graph() -> SimpleUndirectedGraph:
    return SimpleUndirectedGraph(
        vertices=("a", "b", "c"),
        edges=(("a", "b"), ("a", "c"), ("b", "c")),
    )


def test_closed_cardinality_is_exact_without_membership_objectives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independence exactness depends only on the closed cardinality bound."""

    monkeypatch.setitem(sys.modules, "z3", _StubClosedCardinalityZ3())
    result = z3_backend._solve_independence_number_values_kernel(
        _triangle_graph(), IndependenceNumberBudget()
    )
    assert result.status == "EXACT"
    assert result.optimum_value == result.upper_bound == 1
    assert IndependenceNumberResult.model_validate(result.model_dump()) == result


class _StubLexIncompleteOptimizer(_StubOptimizer):
    """First Optimize closes cardinality; later instances leave lex open."""

    _created = 0

    def __init__(self) -> None:
        type(self)._created += 1
        self._phase = type(self)._created

    def maximize(self, expression: object) -> _StubObjective:
        if self._phase == 1:
            return _StubClosedObjective()
        return _StubObjective()

    def check(self) -> int:
        return _StubZ3.sat


class _StubLexIncompleteZ3(_StubZ3):
    Optimize = _StubLexIncompleteOptimizer


def test_canonical_witness_requires_closed_lex_objectives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "z3", _StubLexIncompleteZ3())
    _StubLexIncompleteOptimizer._created = 0
    result = z3_backend._solve_independence_number_values_kernel(
        _triangle_graph(),
        IndependenceNumberBudget(),
        canonicalize_witness=True,
    )
    assert result.status == "UNKNOWN"
    assert result.optimum_value is None
    assert result.upper_bound == result.order == 3


def test_sat_with_open_objective_bounds_reports_order_as_upper_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incomplete ``sat`` optimize still validates against the order bound.

    Z3 can return ``sat`` with a feasible incumbent while its objective
    bounds remain open, so the producing fallthrough must normalize the
    upper bound to the independently safe graph order instead of echoing
    the optimizer's intermediate estimate into the result.
    """

    monkeypatch.setitem(sys.modules, "z3", _StubZ3())
    result = z3_backend._solve_independence_number_values_kernel(
        _path_graph(), IndependenceNumberBudget()
    )
    assert result.status == "UNKNOWN"
    assert result.optimum_value is None
    assert result.incumbent_value == 2
    assert result.lower_bound == 2
    assert result.upper_bound == result.order == 3
    assert IndependenceNumberResult.model_validate(result.model_dump()) == result


def test_independence_worker_covers_encoding_and_solving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = IndependenceNumberRequest(
        graph=_path_graph(), resource_budget=IndependenceNumberBudget(wall_seconds=3)
    )
    expected = z3_backend._solve_independence_number_values_kernel(
        request.graph, request.resource_budget
    )
    recorded: dict[str, object] = {}

    def complete_worker(*args: object, **kwargs: object) -> BoundedProcessResult:
        recorded["args"] = args
        recorded.update(kwargs)
        return _completed(
            stdout=encode_worker_result_frame(
                expected.model_dump(mode="json", exclude={"graph"})
            )
        )

    monkeypatch.setattr(z3_backend, "run_bounded_process", complete_worker)

    result = solve_independence_number(request)

    assert result == expected
    timeout_seconds = recorded["timeout_seconds"]
    assert isinstance(timeout_seconds, float)
    assert 0 < timeout_seconds <= 3
    assert Path(str(recorded["cwd"])).name.startswith("jacobian-graph-independence-")
    limits = recorded["resource_limits"]
    assert isinstance(limits, ProcessResourceLimits)
    assert limits.cpu_seconds == 3
    assert limits.address_space_bytes == 1_536 * 1024 * 1024
    assert limits.file_size_bytes == 1_024 * 1_024


def test_independence_worker_failure_is_not_an_exact_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(returncode=None, timed_out=True),
    )

    with pytest.raises(OperationExecutionTimeoutError):
        solve_independence_number(IndependenceNumberRequest(graph=_path_graph()))


def test_independence_worker_projection_cannot_replace_the_submitted_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = IndependenceNumberRequest(graph=_path_graph())
    result = solve_independence_number(request)
    payload = result.model_dump(mode="json")
    payload["graph"] = _graph(request.graph.vertices, (("a", "b"),)).model_dump(
        mode="json"
    )
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(
            stdout=encode_worker_result_frame(payload)
        ),
    )

    with pytest.raises(OperationBackendError):
        solve_independence_number(request)


def test_native_result_does_not_inherit_canonical_output_limit() -> None:
    oversized = "v" * (6 * 1024 * 1024)
    request = IndependenceNumberRequest(graph=_graph((oversized,), ()))
    result = solve_independence_number(request)

    assert result.graph == request.graph
    assert result.optimum_value == 1


def test_incomplete_tight_upper_bound_is_rejected() -> None:
    """An UNKNOWN upper bound must bind to an independently safe quantity.

    Forging an edgeless three-vertex graph down to witness ``("a",)`` with
    ``upper_bound = 1`` claims an incumbent gap that no source-bound check
    authenticates; validation now requires the graph order itself.
    """

    dumped = solve_independence_number(
        IndependenceNumberRequest(graph=_graph(("a", "b", "c"), ()))
    ).model_dump()
    dumped["status"] = "UNKNOWN"
    dumped["optimum_value"] = None
    dumped["witness_vertices"] = ["a"]
    dumped["incumbent_value"] = 1
    dumped["lower_bound"] = 1
    dumped["upper_bound"] = 1
    dumped["termination_reason"] = "SOLVER_UNKNOWN"
    with pytest.raises(ValidationError):
        IndependenceNumberResult.model_validate(dumped)


@pytest.mark.parametrize("labels", [("a", "b", "c"), ("b", "a", "c"), ("c", "b", "a")])
def test_worker_cannot_promote_a_witness_below_a_source_lower_bound(
    monkeypatch: pytest.MonkeyPatch, labels: tuple[str, str, str]
) -> None:
    leaf, center, last_leaf = labels
    graph = SimpleUndirectedGraph.model_validate(
        {
            "vertices": tuple(sorted(labels)),
            "edges": tuple(
                sorted(
                    (tuple(sorted((leaf, center))), tuple(sorted((center, last_leaf))))
                )
            ),
        }
    )
    request = IndependenceNumberRequest(graph=graph)
    genuine = solve_independence_number(request)
    assert genuine.optimum_value == 2
    payload = genuine.model_dump(mode="json", exclude={"graph"})
    payload.update(
        optimum_value=1,
        incumbent_value=1,
        lower_bound=1,
        upper_bound=1,
        witness_vertices=[center],
    )
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(
            stdout=encode_worker_result_frame(payload)
        ),
    )
    with pytest.raises(OperationBackendError):
        solve_independence_number(request)


@pytest.mark.parametrize("copies", (1, 4))
def test_improving_one_component_refutes_a_feasible_optimum(
    copies: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    vertices = tuple(f"{j}-{i}" for j in range(copies) for i in range(5))
    edges = tuple(
        (f"{j}-{left}", f"{j}-{right}")
        for j in range(copies)
        for left, right in ((0, 2), (0, 3), (0, 4), (1, 2), (1, 3))
    )
    request = IndependenceNumberRequest(
        graph=SimpleUndirectedGraph(vertices=vertices, edges=edges)
    )
    genuine = solve_independence_number(request)
    # Each component has an independent triple and no independent four-set.
    for j in range(copies):
        block = vertices[5 * j : 5 * j + 5]
        assert all(pair not in edges for pair in combinations(block[2:], 2))
        assert all(
            any(pair in edges for pair in combinations(group, 2))
            for group in combinations(block, 4)
        )
    assert genuine.optimum_value == 3 * copies
    assert (
        IndependenceNumberResult.model_validate_json(genuine.model_dump_json())
        == genuine
    )

    payload = genuine.model_dump(mode="json")
    claimed = 2 * copies
    payload.update(
        optimum_value=claimed,
        incumbent_value=claimed,
        lower_bound=claimed,
        upper_bound=claimed,
        witness_vertices=[f"{j}-{i}" for j in range(copies) for i in (1, 4)],
    )
    assert not verify_independence_number(
        IndependenceNumberResult.model_validate_json(json.dumps(payload))
    )
    payload.pop("graph")
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(
            stdout=encode_worker_result_frame(payload)
        ),
    )
    with pytest.raises(OperationBackendError):
        solve_independence_number(request)


@pytest.mark.parametrize("pendant_pairs", (0, 56))
def test_worker_rejects_suboptimal_claim_on_a_graph_with_leaves(
    pendant_pairs: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    vertices = tuple(f"v{i:03}" for i in range(15 + 2 * pendant_pairs))
    core_edges = {
        (vertices[left], vertices[right])
        for left, right in (
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 2),
            (1, 3),
            (0, 5),
            (12, 14),
            *((i, i + 1) for i in range(5, 14)),
        )
    }
    edges = tuple(sorted(core_edges | set(pairwise(vertices[14:]))))
    request = IndependenceNumberRequest(
        graph=SimpleUndirectedGraph(vertices=vertices, edges=edges)
    )
    genuine = solve_independence_number(request)
    # The core cannot contain nine independent vertices. Each new pair
    # contributes at most one. The chosen endpoints avoid the attachment.
    assert all(
        any(pair in core_edges for pair in combinations(group, 2))
        for group in combinations(vertices[:15], 9)
    )
    assert genuine.optimum_value == 8 + pendant_pairs
    smaller = tuple(vertices[i] for i in (1, 4, 5, 7, 9, 11, 13)) + vertices[16::2]
    assert set(combinations(smaller, 2)).isdisjoint(edges)
    payload = genuine.model_dump(mode="json", exclude={"graph"})
    payload.update(
        optimum_value=len(smaller),
        incumbent_value=len(smaller),
        lower_bound=len(smaller),
        upper_bound=len(smaller),
        witness_vertices=smaller,
    )
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(
            stdout=encode_worker_result_frame(payload)
        ),
    )
    with pytest.raises(OperationBackendError):
        solve_independence_number(request)


def _cycle_labels(order: int, prefix: str) -> tuple[str, ...]:
    # Place the earliest labels three apart to make a maximal set smaller
    # than the alternating independent set on the cycle.
    vertices = tuple(f"{prefix}{i:03}" for i in range(order))
    early_positions = tuple(range(0, order, 3))
    positions = (
        *early_positions,
        *(i for i in range(order) if i not in early_positions),
    )
    labels = dict(zip(positions, vertices, strict=True))
    return tuple(labels[i] for i in range(order))


@pytest.mark.parametrize(
    ("order", "structure"),
    [(17, "cycle"), (125, "cycle"), (17, "joined_cycles"), (17, "mixed_cores")],
)
def test_worker_checks_cycle_components_after_leaf_reduction(
    order: int, structure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cycles = [_cycle_labels(order, "a")]
    if structure != "cycle":
        cycles.append(_cycle_labels(order, "b"))
    vertices = tuple(vertex for cycle in cycles for vertex in cycle)
    edges = [edge for cycle in cycles for edge in pairwise((*cycle, cycle[0]))]
    claimed = tuple(vertex for cycle in cycles for vertex in cycle[::3])
    expected = len(cycles) * (order // 2)
    if structure == "mixed_cores":
        cycle, chorded = cycles
        edges.append((chorded[1], chorded[4]))
        # The chord preserves this alternate witness of optimum size. Its
        # unresolved component must contribute to the reduced lower bound.
        claimed = (*cycle[::3], *chorded[:-1:2])
    if structure != "cycle":
        vertices += ("hub", "leaf")
        edges.extend((("leaf", "hub"), *((cycle[1], "hub") for cycle in cycles)))
        claimed += ("leaf",)
        expected += 1

    graph = _graph(
        tuple(sorted(vertices)), tuple(sorted((min(x, y), max(x, y)) for x, y in edges))
    )
    request = IndependenceNumberRequest(graph=graph)
    genuine = solve_independence_number(request)
    assert genuine.optimum_value == expected
    assert verify_independence_number(genuine)
    assert len(claimed) < expected
    assert all(not set(edge).issubset(claimed) for edge in graph.edges)

    payload = genuine.model_dump(mode="json", exclude={"graph"})
    payload.update(
        optimum_value=len(claimed),
        incumbent_value=len(claimed),
        lower_bound=len(claimed),
        upper_bound=len(claimed),
        witness_vertices=sorted(claimed),
    )
    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(
            stdout=encode_worker_result_frame(payload)
        ),
    )
    with pytest.raises(OperationBackendError):
        solve_independence_number(request)


def test_explicit_verifier_proves_and_refutes_large_nonbipartite_optima(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cycle = _cycle_labels(17, "v")
    # A chord leaves the alternating witness feasible and forces a general
    # nonbipartite check beyond the component and degree-two bounds.
    edges = (*pairwise((*cycle, cycle[0])), (cycle[1], cycle[4]))
    graph = _graph(
        tuple(sorted(cycle)), tuple(sorted((min(x, y), max(x, y)) for x, y in edges))
    )
    genuine = solve_independence_number(IndependenceNumberRequest(graph=graph))
    assert genuine.optimum_value == len(cycle) // 2
    payload = genuine.model_dump(mode="json")
    payload.update(
        optimum_value=6,
        incumbent_value=6,
        lower_bound=6,
        upper_bound=6,
        witness_vertices=sorted(cycle[::3]),
    )
    claim = IndependenceNumberResult.model_validate_json(json.dumps(payload))
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified = pool.submit(verify_independence_number, genuine)
        refuted = pool.submit(verify_independence_number, claim)
        assert verified.result() is True
        assert refuted.result() is False

    for candidate, evidence in (
        (claim, True),
        (claim, {"refutation": "0"}),
        (genuine, False),
        (genuine, {"larger_witness": list(cycle[:9])}),
    ):

        def replace_evidence(
            *args: Any, response: object = evidence, **kwargs: Any
        ) -> BoundedProcessResult:
            completed = run_bounded_process(*args, **kwargs)
            assert completed.returncode == 0
            return _completed(stdout=encode_worker_result_frame(response))

        with monkeypatch.context() as worker:
            worker.setattr(z3_backend, "run_bounded_process", replace_evidence)
            with pytest.raises(OperationBackendError):
                verify_independence_number(candidate)

    monkeypatch.setattr(
        z3_backend,
        "run_bounded_process",
        lambda *_args, **_kwargs: _completed(returncode=None, cancelled=True),
    )
    with pytest.raises(OperationExecutionCancelledError):
        verify_independence_number(genuine)


def test_expired_verification_cannot_return_a_small_graph_claim() -> None:
    graph = _path_graph()
    genuine = solve_independence_number(IndependenceNumberRequest(graph=graph))
    started = monotonic()
    with (
        request_execution(started - 1, outer_deadline=started),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        verify_independence_number(genuine)


def test_large_bipartite_claim_is_checked_by_the_verifier() -> None:
    left = tuple(f"a{i:02}" for i in range(11))
    right = tuple(f"b{i:02}" for i in range(5))
    graph = SimpleUndirectedGraph(
        vertices=left + right, edges=tuple((a, b) for a in left for b in right)
    )
    genuine = solve_independence_number(IndependenceNumberRequest(graph=graph))
    assert genuine.optimum_value == len(left)
    assert (
        IndependenceNumberResult.model_validate_json(genuine.model_dump_json())
        == genuine
    )
    payload = genuine.model_dump(mode="json")
    payload.update(
        optimum_value=len(right),
        incumbent_value=len(right),
        lower_bound=len(right),
        upper_bound=len(right),
        witness_vertices=list(right),
    )
    assert not verify_independence_number(
        IndependenceNumberResult.model_validate_json(json.dumps(payload))
    )
