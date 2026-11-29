"""Tests for network optimization operations."""

import json
from collections.abc import Callable
from fractions import Fraction
from itertools import product
from typing import Any, cast

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs.flows import operations as flow_operations
from jacobian.math.graphs.flows._models import (
    CapacitatedEdge,
    CostedFlowEdge,
    CostedFlowGraph,
    FlowEdgeResult,
    FlowGraph,
    MaxFlowRequest,
    MinCostFlowRequest,
    MinCostFlowResult,
    MinCutRequest,
)
from jacobian.math.graphs.flows._tools import (
    TOOLS,
    compute_max_flow,
    compute_min_cost_flow,
    compute_min_cut,
)


def test_catalog_contains_only_audited_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "graph.bipartite.degree_constrained_factor.compute",
        "graph.flow.maximum.compute",
        "graph.cut.minimum_st.compute",
        "graph.menger.edge_disjoint.compute",
        "network.min_cost_flow.compute",
    }


def test_min_cost_flow_matches_two_path_optimum() -> None:
    capacities = (Fraction(1, 3), Fraction(1, 2), Fraction(3, 2))
    for direct, via, demand, direct_cost in product(
        capacities,
        capacities,
        (0, 1, 2),
        (Fraction(-1, 5), Fraction(2, 3), Fraction(7, 5)),
    ):
        paths = (
            (0, 2, direct, direct_cost),
            (0, 1, via, Fraction(1, 6)),
            (1, 2, via, Fraction(1, 2)),
        )
        graph = CostedFlowGraph(
            vertex_count=3,
            edges=tuple(
                CostedFlowEdge(
                    source=u,
                    target=v,
                    capacity=CanonicalRational.from_fraction(cap),
                    cost=CanonicalRational.from_fraction(cost),
                )
                for u, v, cap, cost in paths
            ),
        )
        request = MinCostFlowRequest(graph=graph, demands=(-demand, 0, demand))
        result = compute_min_cost_flow(request)
        assert result.graph == graph and result.demands == request.demands
        # Routing x units via vertex 1 leaves demand - x on the direct edge.
        low, high = max(Fraction(0), demand - direct), min(Fraction(demand), via)
        assert result.feasible == (low <= high)
        if low > high:
            assert result.flow_edges == () and result.total_cost.as_fraction() == 0
            continue
        flow = {
            (edge.source, edge.target): edge.flow.as_fraction()
            for edge in result.flow_edges
        }
        x = flow.get((0, 1), Fraction(0))
        assert low <= x <= high
        witness = {(0, 2): demand - x, (0, 1): x, (1, 2): x}
        assert flow == {edge: value for edge, value in witness.items() if value}
        assert len(flow) == len(result.flow_edges)
        via_cost = Fraction(2, 3)
        assert (
            result.total_cost.as_fraction() == direct_cost * (demand - x) + via_cost * x
        )
        assert result.total_cost.as_fraction() == min(
            direct_cost * (demand - endpoint) + via_cost * endpoint
            for endpoint in (low, high)
        )


@pytest.mark.parametrize("bad", [True, 1.0, Fraction(1, 2), "1"])
def test_min_cost_flow_requires_integer_demands_at_input_boundaries(bad: Any) -> None:
    graph = CostedFlowGraph(vertex_count=2, edges=())
    demands = (-bad if not isinstance(bad, str) else "-1", bad)
    with pytest.raises(OperationDomainValidationError, match="must be integers"):
        flow_operations.min_cost_flow(graph, cast(Any, demands))
    with pytest.raises(ValidationError):
        MinCostFlowRequest.model_validate({"graph": graph, "demands": demands})
    result = compute_min_cost_flow(MinCostFlowRequest(graph=graph, demands=(0, 0)))
    with pytest.raises(ValidationError):
        MinCostFlowResult.model_validate(result.model_dump() | {"demands": demands})


@pytest.mark.parametrize("exponent", [4, 16_383, 16_384])
def test_self_loop_objective_uses_the_reduced_output_height(exponent: int) -> None:
    magnitude = 10**exponent
    for sign in (1, -1):
        edge = CostedFlowEdge(
            source=0,
            target=0,
            capacity=CanonicalRational.from_integer_ratio(magnitude, 1),
            cost=CanonicalRational.from_integer_ratio(sign * magnitude, 1),
        )
        graph = CostedFlowGraph(vertex_count=2, edges=(edge,))
        if sign == -1 and 2 * exponent >= 32_768:
            with pytest.raises(OperationResourceAdmissionError, match="height bound"):
                flow_operations.min_cost_flow(graph, (0, 0))
        else:
            cost, feasible, rows = flow_operations.min_cost_flow(graph, (0, 0))
            assert feasible and cost.num == (0 if sign == 1 else -(magnitude**2))
            assert tuple(r.flow for r in rows) == (
                () if sign == 1 else (edge.capacity,)
            )


def test_independent_self_loops_retain_vertex_order() -> None:
    unit = CanonicalRational.from_integer_ratio(1, 1)
    graph = CostedFlowGraph(
        vertex_count=3,
        edges=tuple(
            CostedFlowEdge(
                source=i,
                target=i,
                capacity=unit,
                cost=CanonicalRational.from_integer_ratio(-i, 1),
            )
            for i in (2, 0, 1)
        ),
    )
    cost, feasible, rows = flow_operations.min_cost_flow(graph, (0, 0, 0))
    assert feasible and cost.as_fraction() == -3
    assert [(r.source, r.target, r.flow) for r in rows] == [(1, 1, unit), (2, 2, unit)]


def _two_path_graph() -> CostedFlowGraph:
    return CostedFlowGraph(
        vertex_count=3,
        edges=(
            CostedFlowEdge(
                source=0,
                target=1,
                capacity=CanonicalRational(num=5, den=2),
                cost=CanonicalRational(num=1, den=3),
            ),
            CostedFlowEdge(
                source=0,
                target=2,
                capacity=CanonicalRational(num=5, den=1),
                cost=CanonicalRational(num=4, den=1),
            ),
            CostedFlowEdge(
                source=2,
                target=1,
                capacity=CanonicalRational(num=5, den=1),
                cost=CanonicalRational(num=1, den=1),
            ),
        ),
    )


def test_min_cost_flow_parsing_is_structural() -> None:
    """Serialization preserves the source-bound structural result."""
    request = MinCostFlowRequest(graph=_two_path_graph(), demands=(-2, 2, 0))
    result = compute_min_cost_flow(request)
    assert result.feasible is True
    dumped = json.loads(result.model_dump_json())
    assert MinCostFlowResult.model_validate_json(json.dumps(dumped)) == result

    forged_payload = json.loads(result.model_dump_json())
    forged_payload["graph"]["edges"][0]["capacity"] = {
        "num": "1",
        "den": "1",
    }
    forged = MinCostFlowResult.model_validate_json(json.dumps(forged_payload))
    assert forged.graph.edges[0].capacity != result.graph.edges[0].capacity

    forged_payload = json.loads(result.model_dump_json())
    forged_payload["total_cost"] = {"num": "9999", "den": "1"}
    forged = MinCostFlowResult.model_validate_json(json.dumps(forged_payload))
    assert forged.total_cost != result.total_cost


def test_min_cost_flow_kernel_runs_once_when_result_is_serialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    nx_module = cast(Any, vars(flow_operations)["nx"])
    original = cast(Callable[..., object], nx_module.network_simplex)

    def counted(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(nx_module, "network_simplex", counted)
    result = compute_min_cost_flow(
        MinCostFlowRequest(graph=_two_path_graph(), demands=(-2, 2, 0))
    )
    assert calls == 1
    assert MinCostFlowResult.model_validate(result.model_dump()) == result
    assert calls == 1


def test_min_cost_flow_result_parser_retains_structural_checks() -> None:
    result = compute_min_cost_flow(
        MinCostFlowRequest(graph=_two_path_graph(), demands=(-2, 2, 0))
    )
    dumped = json.loads(result.model_dump_json())
    shrunk = dict(dumped)
    shrunk["graph"]["edges"][0]["capacity"] = {"num": "1", "den": "1"}
    assert MinCostFlowResult.model_validate_json(json.dumps(shrunk)).graph.edges[
        0
    ].capacity == CanonicalRational(num=1, den=1)

    malformed = dict(dumped)
    malformed["demands"] = [0]
    with pytest.raises(ValidationError):
        MinCostFlowResult.model_validate(malformed)


def test_min_cost_flow_infeasible_result_carries_no_claim() -> None:
    with pytest.raises(ValidationError):
        MinCostFlowResult(
            graph=_two_path_graph(),
            demands=(-2, 2, 0),
            total_cost=CanonicalRational(num=7, den=1),
            feasible=False,
        )


def test_min_cost_flow_derived_scale_admission_fails_closed() -> None:
    """Oversized derived LCMs are rejected before backend construction."""
    primes: list[int] = []
    candidate = 2
    while len(primes) < 500:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    pairs = [(i, j) for i in range(64) for j in range(64) if i != j][: len(primes)]
    edges = tuple(
        CostedFlowEdge(
            source=source,
            target=target,
            capacity=CanonicalRational(num=1, den=prime**3),
            cost=CanonicalRational(num=1, den=1),
        )
        for (source, target), prime in zip(pairs, primes, strict=True)
    )
    graph = CostedFlowGraph(vertex_count=64, edges=edges)
    request = MinCostFlowRequest(graph=graph, demands=tuple([0] * 64))
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_min_cost_flow(request)
    assert exc_info.value.errors()[0]["type"] == "graph.flow.derived_scale_bound"
    zero = CanonicalRational.from_integer_ratio(0, 1)
    claim = MinCostFlowResult(
        graph=graph, demands=request.demands, total_cost=zero, feasible=True
    )
    assert flow_operations.verify_min_cost_flow(claim)
    unit = CanonicalRational.from_integer_ratio(1, 1)
    loop = CostedFlowEdge(source=0, target=0, capacity=unit, cost=unit)
    supported = MinCostFlowResult(
        graph=CostedFlowGraph(vertex_count=graph.vertex_count, edges=(*edges, loop)),
        demands=request.demands,
        total_cost=unit,
        feasible=True,
        flow_edges=(FlowEdgeResult(source=0, target=0, flow=unit),),
    )
    assert flow_operations.verify_min_cost_flow(supported)

    assert not flow_operations.verify_min_cost_flow(
        claim.model_copy(
            update={"total_cost": CanonicalRational.from_integer_ratio(1, 1)}
        )
    )


@pytest.mark.parametrize("compute", [compute_max_flow, compute_min_cut])
def test_exact_flow_and_cut_height_is_admitted_before_backend(
    compute: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large rational intermediates fail as typed admission, not result decoding."""
    digits = 17_000
    denominator_a = 10**digits + 1
    denominator_b = 10**digits + 3
    graph = FlowGraph(
        vertex_count=4,
        edges=(
            CapacitatedEdge(
                source=0,
                target=1,
                capacity=CanonicalRational.from_integer_ratio(1, denominator_a),
            ),
            CapacitatedEdge(
                source=1,
                target=3,
                capacity=CanonicalRational.from_integer_ratio(1, denominator_a),
            ),
            CapacitatedEdge(
                source=0,
                target=2,
                capacity=CanonicalRational.from_integer_ratio(1, denominator_b),
            ),
            CapacitatedEdge(
                source=2,
                target=3,
                capacity=CanonicalRational.from_integer_ratio(1, denominator_b),
            ),
        ),
    )
    nx_module = cast(Any, vars(flow_operations))["nx"]
    monkeypatch.setattr(
        nx_module,
        "maximum_flow" if compute is compute_max_flow else "minimum_cut",
        lambda *args, **kwargs: pytest.fail("backend ran before height admission"),
    )
    request = (
        MaxFlowRequest(graph=graph, source=0, sink=3)
        if compute is compute_max_flow
        else MinCutRequest(graph=graph, source=0, sink=3)
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute(request)
    assert exc_info.value.errors()[0]["type"] == "graph.flow.derived_height_bound"


def test_exact_flow_height_admission_retains_small_rational_boundary() -> None:
    graph = FlowGraph(
        vertex_count=2,
        edges=(
            CapacitatedEdge(
                source=0,
                target=1,
                capacity=CanonicalRational.from_integer_ratio(1, 3),
            ),
        ),
    )
    flow = compute_max_flow(MaxFlowRequest(graph=graph, source=0, sink=1))
    cut = compute_min_cut(MinCutRequest(graph=graph, source=0, sink=1))
    assert flow.flow_value.as_fraction() == Fraction(1, 3)
    assert cut.cut_value.as_fraction() == Fraction(1, 3)


@pytest.mark.parametrize("demands, feasible", [((0, 0), True), ((-1, 1), False)])
def test_edgeless_min_cost_flow(demands: tuple[int, ...], feasible: bool) -> None:
    request = MinCostFlowRequest(
        graph=CostedFlowGraph(vertex_count=2, edges=()), demands=demands
    )
    result = compute_min_cost_flow(request)
    assert result.feasible is feasible
    assert result.total_cost.as_fraction() == 0
    assert result.flow_edges == ()


def test_min_cost_flow_backend_error_is_not_infeasibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import networkx as nx

    graph = CostedFlowGraph(
        vertex_count=2,
        edges=(
            CostedFlowEdge(
                source=0,
                target=1,
                capacity=CanonicalRational(num=1, den=1),
                cost=CanonicalRational(num=1, den=1),
            ),
        ),
    )
    request = MinCostFlowRequest(graph=graph, demands=(-1, 1))
    assert compute_min_cost_flow(request).feasible

    def fail(*args: object, **kwargs: object) -> object:
        raise nx.NetworkXError("injected backend failure")

    monkeypatch.setattr(nx, "network_simplex", fail)
    with pytest.raises(nx.NetworkXError, match="injected backend failure"):
        compute_min_cost_flow(request)


@pytest.mark.parametrize("side", [31, 32, 40])
def test_sparse_capacity_matching_beyond_64_vertices(side: int) -> None:
    q = CanonicalRational.from_integer_ratio
    edges = []

    def edge(u: int, v: int, cap: int, cost: int) -> None:
        edges.append(
            CostedFlowEdge(source=u, target=v, capacity=q(cap, 1), cost=q(cost, 1))
        )

    for i in range(side):
        edge(0, 1 + i, 2, 0)
        edge(1 + side + i, 2 * side + 1, 2, 0)
        for j in range(4):
            edge(1 + i, 1 + side + (i + j) % side, 1, -(4 - j))
    edge(0, 2 * side + 1, 2 * side, 0)
    request = MinCostFlowRequest(
        graph=CostedFlowGraph(vertex_count=2 * side + 2, edges=tuple(edges)),
        demands=(-2 * side,) + (0,) * (2 * side) + (2 * side,),
    )
    result = compute_min_cost_flow(
        MinCostFlowRequest.model_validate_json(request.model_dump_json())
    )
    assert result.feasible and result.total_cost.as_fraction() == -7 * side
    balance = [Fraction()] * (2 * side + 2)
    capacities = {(e.source, e.target): e.capacity.as_fraction() for e in edges}
    for flow in result.flow_edges:
        amount = flow.flow.as_fraction()
        assert 0 <= amount <= capacities[flow.source, flow.target]
        balance[flow.source] -= amount
        balance[flow.target] += amount
    assert tuple(balance) == request.demands
    assert (
        MinCostFlowResult.model_validate_json(result.model_dump_json()).graph
        == request.graph
    )
