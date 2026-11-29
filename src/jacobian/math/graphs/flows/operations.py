"""Native exact operations for directed graph flows."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from itertools import pairwise
from math import gcd
from typing import Any

import networkx as nx

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.graphs.flows._models import (
    MAX_MIN_COST_FLOW_DERIVED_SCALE_DIGITS,
    BipartiteDegreeRequirements,
    BipartiteFactorObstruction,
    BipartiteFactorResult,
    CostedFlowGraph,
    EdgeDisjointPathsGraph,
    EdgeDisjointPathsResult,
    FlowEdgeResult,
    FlowEdgeValue,
    FlowGraph,
    MaxFlowResult,
    MinCostFlowResult,
    MinCutResult,
    _bounded_flow_derived_height,
)
from jacobian.math.graphs.values import IndexedSimpleUndirectedGraph

__all__ = [
    "bipartite_degree_constrained_factor",
    "edge_disjoint_paths",
    "max_flow",
    "min_cost_flow",
    "min_cut",
    "verify_edge_disjoint_paths",
    "verify_max_flow",
    "verify_min_cut",
]


def _bipartite_requirements(
    graph: IndexedSimpleUndirectedGraph,
    left: tuple[int, ...],
    right: tuple[int, ...],
    requirements: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(requirements) != len(left) + len(right):
        raise OperationDomainValidationError(
            location=("requirements",),
            code="graph.bipartite_factor.requirements_cover_source_vertices",
            message="requirements must contain exactly one degree per source vertex",
        )
    left_requirements = requirements[: len(left)]
    right_requirements = requirements[len(left) :]
    if any(degree < 0 for degree in requirements):
        raise OperationDomainValidationError(
            location=("requirements",),
            code="graph.bipartite_factor.requirements_nonnegative",
            message="every required degree must be nonnegative",
        )
    degrees = [0] * graph.vertex_count
    for left_vertex, right_vertex in graph.edges:
        degrees[left_vertex] += 1
        degrees[right_vertex] += 1
    for vertex, requirement in enumerate(requirements):
        if requirement > degrees[vertex]:
            raise OperationDomainValidationError(
                location=("requirements",),
                code="graph.bipartite_factor.requirement_exceeds_source_degree",
                message=(
                    f"required degree {requirement} at vertex {vertex} exceeds "
                    f"its source degree {degrees[vertex]}"
                ),
            )
    if sum(left_requirements) != sum(right_requirements):
        raise OperationDomainValidationError(
            location=("requirements",),
            code="graph.bipartite_factor.requirement_totals_disagree",
            message="left and right required-degree totals must be equal",
        )
    return left_requirements, right_requirements


def _build_factor_network(
    graph: IndexedSimpleUndirectedGraph,
    left: tuple[int, ...],
    right: tuple[int, ...],
    left_requirements: tuple[int, ...],
    right_requirements: tuple[int, ...],
) -> nx.DiGraph[int]:
    network: nx.DiGraph[int] = nx.DiGraph()
    source = graph.vertex_count
    sink = source + 1
    network.add_nodes_from(range(sink + 1))
    for vertex, requirement in zip(left, left_requirements, strict=True):
        if requirement:
            network.add_edge(source, vertex, capacity=requirement)
    for vertex, requirement in zip(right, right_requirements, strict=True):
        if requirement:
            network.add_edge(vertex, sink, capacity=requirement)
    for edge in graph.edges:
        network.add_edge(edge[0], edge[1], capacity=1)
    return network


def _hall_obstruction(
    graph: IndexedSimpleUndirectedGraph,
    left: tuple[int, ...],
    requirements: tuple[int, ...],
    network: nx.DiGraph[int],
    flow: dict[int, dict[int, int]],
) -> BipartiteFactorObstruction:
    """Extract the deficient left set from this completed flow's residual cut.

    For S on the left, each right vertex v can receive at most the smaller
    of its demand and its number of incident S-edges. This generalized Hall
    capacity includes unit edge capacities, unlike the sum of neighbor demands.
    """
    source = graph.vertex_count
    residual = {vertex: set[int]() for vertex in network}
    for start, end, data in network.edges(data=True):
        amount = flow[start][end]
        if amount < data["capacity"]:
            residual[start].add(end)
        if amount > 0:
            residual[end].add(start)
    reachable = {source}
    pending = [source]
    while pending:
        for neighbor in residual[pending.pop()]:
            if neighbor not in reachable:
                reachable.add(neighbor)
                pending.append(neighbor)
    vertices = tuple(vertex for vertex in left if vertex in reachable)
    incidence_counts: dict[int, int] = {}
    for start, end in graph.edges:
        if start in reachable:
            incidence_counts[end] = incidence_counts.get(end, 0) + 1
    required = sum(requirements[vertex] for vertex in vertices)
    capacity = sum(
        min(requirements[vertex], count) for vertex, count in incidence_counts.items()
    )
    return BipartiteFactorObstruction(
        side="LEFT",
        vertices=vertices,
        neighbors=tuple(sorted(incidence_counts)),
        required=required,
        capacity=capacity,
    )


def bipartite_degree_constrained_factor(
    graph: IndexedSimpleUndirectedGraph,
    left: tuple[int, ...],
    right: tuple[int, ...],
    requirements: tuple[int, ...],
) -> BipartiteFactorResult:
    """Return a spanning prescribed-degree factor or an exact obstruction."""

    left_set = set(left)
    if left != tuple(range(len(left))) or right != tuple(
        range(len(left), len(left) + len(right))
    ):
        raise OperationDomainValidationError(
            location=("left", "right"),
            code="graph.bipartite_factor.partition_axis",
            message=(
                "left must be 0..len(left)-1 and right must be "
                "len(left)..len(left)+len(right)-1"
            ),
        )
    if len(left) + len(right) != graph.vertex_count or any(
        (edge[0] in left_set) == (edge[1] in left_set) for edge in graph.edges
    ):
        raise OperationDomainValidationError(
            location=("graph", "left", "right"),
            code="graph.bipartite_factor.crossing_edges",
            message="the partition must cover all vertices and every edge must cross it",
        )
    left_requirements, right_requirements = _bipartite_requirements(
        graph, left, right, requirements
    )
    network = _build_factor_network(
        graph, left, right, left_requirements, right_requirements
    )
    source = graph.vertex_count
    sink = source + 1
    flow_value, flow_dict = nx.maximum_flow(network, source, sink)
    if flow_value == sum(left_requirements):
        selected: set[int] = set()
        for source_vertex, targets in flow_dict.items():
            if source_vertex in left_set:
                selected.update(
                    edge_index
                    for edge_index, edge in enumerate(graph.edges)
                    if edge[0] == source_vertex
                    and edge[1] in targets
                    and targets[edge[1]] == 1
                )
        return BipartiteFactorResult(
            graph=graph,
            left=left,
            right=right,
            requirements=BipartiteDegreeRequirements(
                left=left_requirements, right=right_requirements
            ),
            status="FOUND",
            selected_edge_indices=tuple(sorted(selected)),
        )
    obstruction = _hall_obstruction(
        graph,
        left,
        tuple(left_requirements) + tuple(right_requirements),
        network,
        flow_dict,
    )
    return BipartiteFactorResult(
        graph=graph,
        left=left,
        right=right,
        requirements=BipartiteDegreeRequirements(
            left=left_requirements, right=right_requirements
        ),
        status="INFEASIBLE",
        obstruction=obstruction,
    )


def _admit_terminals(
    graph: FlowGraph | EdgeDisjointPathsGraph, source: int, sink: int
) -> None:
    if not 0 <= source < graph.vertex_count:
        raise OperationDomainValidationError(
            location=("source",),
            code="graph.source_must_be_in_0_graph_vertex_count_1",
            message="source must be in 0..graph.vertex_count-1",
        )
    if not 0 <= sink < graph.vertex_count:
        raise OperationDomainValidationError(
            location=("sink",),
            code="graph.sink_must_be_in_0_graph_vertex_count_1",
            message="sink must be in 0..graph.vertex_count-1",
        )
    if source == sink:
        raise OperationDomainValidationError(
            location=("source", "sink"),
            code="graph.source_and_sink_must_be_distinct",
            message="source and sink must be distinct",
        )


def _admit_min_cost_flow_source(
    graph: CostedFlowGraph, demands: tuple[int, ...]
) -> None:
    if graph.vertex_count * (graph.vertex_count + len(graph.edges)) > 64 * (64 + 512):
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.flow.network_work_bound",
            message="min-cost flow requires n*(n+m) <= 36864 for vertices n and edges m",
        )
    if len(demands) != graph.vertex_count:
        raise OperationDomainValidationError(
            location=("demands",),
            code="graph.demands_length_must_match_vertex_count",
            message="demands length must match vertex_count",
        )
    if any(type(demand) is not int for demand in demands):
        raise OperationDomainValidationError(
            location=("demands",),
            code="graph.flow.integer_demands",
            message="flow demands must be integers",
        )
    if sum(demands) != 0:
        raise OperationDomainValidationError(
            location=("demands",),
            code="graph.demands_must_sum_to_zero",
            message="demands must sum to zero",
        )


def _bounded_scale(denominators: Iterable[int], kind: str, digits: int) -> int:
    """Limit the common denominator before multiplying in a new factor."""
    scale = 1
    limit = 10**digits - 1
    for denominator in denominators:
        factor = denominator // gcd(scale, denominator)
        if scale > limit // factor:
            raise OperationResourceAdmissionError(
                location=("graph", "edges"),
                code="graph.flow.derived_scale_bound",
                message=f"the least common multiple of {kind} denominators exceeds the {digits}-digit derived-scale limit",
            )
        scale *= factor
    return scale


def _build_digraph(graph: FlowGraph) -> nx.DiGraph[int]:
    result: nx.DiGraph[Any] = nx.DiGraph()
    result.add_nodes_from(range(graph.vertex_count))
    for edge in graph.edges:
        result.add_edge(edge.source, edge.target, capacity=edge.capacity.as_fraction())
    return result


def _rational(value: Fraction | int) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value))


def max_flow(
    graph: FlowGraph, source: int, sink: int
) -> tuple[CanonicalRational, tuple[FlowEdgeValue, ...]]:
    """Return the exact maximum flow value and its edge decomposition."""

    _admit_terminals(graph, source, sink)
    try:
        _bounded_flow_derived_height(graph.edges)
    except ValueError as exc:
        raise OperationResourceAdmissionError(
            location=("graph", "edges"),
            code="graph.flow.derived_height_bound",
            message=str(exc),
        ) from exc
    flow_value, flow_dict = nx.maximum_flow(_build_digraph(graph), source, sink)
    if not isinstance(flow_value, (int, Fraction)):
        raise RuntimeError("NetworkX did not preserve the exact flow value")
    flow_edges = tuple(
        FlowEdgeValue(source=u, target=v, flow=_rational(amount))
        for u, targets in flow_dict.items()
        for v, amount in targets.items()
        if amount != 0
    )
    return _rational(flow_value), flow_edges


def min_cut(
    graph: FlowGraph, source: int, sink: int
) -> tuple[CanonicalRational, tuple[int, ...], tuple[int, ...]]:
    """Return the exact minimum s-t cut value and its partition."""

    _admit_terminals(graph, source, sink)
    try:
        _bounded_flow_derived_height(graph.edges)
    except ValueError as exc:
        raise OperationResourceAdmissionError(
            location=("graph", "edges"),
            code="graph.flow.derived_height_bound",
            message=str(exc),
        ) from exc
    cut_value, partition = nx.minimum_cut(_build_digraph(graph), source, sink)
    if not isinstance(cut_value, (int, Fraction)):
        raise RuntimeError("NetworkX did not preserve the exact cut value")
    reachable, unreachable = partition
    return _rational(cut_value), tuple(sorted(reachable)), tuple(sorted(unreachable))


def edge_disjoint_paths(
    graph: EdgeDisjointPathsGraph, source: int, sink: int
) -> tuple[tuple[int, ...], ...]:
    """Return all exact edge-disjoint source-to-sink paths."""

    _admit_terminals(graph, source, sink)
    network: nx.DiGraph[Any] = nx.DiGraph()
    network.add_nodes_from(range(graph.vertex_count))
    network.add_edges_from(graph.edges)
    try:
        return tuple(
            tuple(path) for path in nx.edge_disjoint_paths(network, source, sink)
        )
    except nx.NetworkXNoPath:
        return ()


def _min_cost_output(value: Fraction) -> CanonicalRational:
    # Check the reduced components. An unreduced objective can be much larger
    # than the exact rational returned to the caller.
    largest = max(abs(value.numerator), value.denominator)
    if (
        largest.bit_length() > 3 * MAX_CANONICAL_RATIONAL_DIGITS
        and largest >= 10**MAX_CANONICAL_RATIONAL_DIGITS
    ):
        raise OperationResourceAdmissionError(
            location=("graph", "edges"),
            code="graph.flow.result_height_bound",
            message="minimum-cost flow result exceeds the canonical rational height bound",
        )
    return _rational(value)


def min_cost_flow(
    graph: CostedFlowGraph, demands: tuple[int, ...]
) -> tuple[CanonicalRational, bool, tuple[FlowEdgeResult, ...]]:
    """Return the exact minimum-cost flow outcome."""

    _admit_min_cost_flow_source(graph, demands)
    edges = graph.edges
    flow_scale = _bounded_scale(
        (e.capacity.den for e in edges),
        "capacity",
        MAX_MIN_COST_FLOW_DERIVED_SCALE_DIGITS,
    )
    cost_scale = _bounded_scale(
        (e.cost.den for e in edges), "cost", MAX_MIN_COST_FLOW_DERIVED_SCALE_DIGITS
    )
    if all(edge.source == edge.target for edge in edges):
        if any(demands):
            return _rational(0), False, ()
        # Self-loops have zero balance at every vertex. Each negative-cost
        # loop therefore takes its full capacity independently.
        active = sorted(
            (edge for edge in edges if edge.cost.num < 0 and edge.capacity.num > 0),
            key=lambda edge: edge.source,
        )
        objective = sum(
            (edge.cost.as_fraction() * edge.capacity.as_fraction() for edge in active),
            Fraction(),
        )
        return (
            _min_cost_output(objective),
            True,
            tuple(
                FlowEdgeResult(
                    source=edge.source, target=edge.target, flow=edge.capacity
                )
                for edge in active
            ),
        )
    network: nx.DiGraph[Any] = nx.DiGraph()
    network.add_nodes_from(range(graph.vertex_count))
    for node in range(graph.vertex_count):
        network.nodes[node]["demand"] = demands[node] * flow_scale
    for edge in edges:
        capacity_num, capacity_den = edge.capacity.as_integer_ratio()
        cost_num, cost_den = edge.cost.as_integer_ratio()
        network.add_edge(
            edge.source,
            edge.target,
            capacity=capacity_num * (flow_scale // capacity_den),
            weight=cost_num * (cost_scale // cost_den),
        )
    try:
        flow_cost_int, flow_dict = nx.network_simplex(network)
    except nx.NetworkXUnfeasible:
        return _rational(0), False, ()
    flow_edges = tuple(
        FlowEdgeResult(
            source=u,
            target=v,
            flow=_min_cost_output(Fraction(int(amount), flow_scale)),
        )
        for u, targets in flow_dict.items()
        for v, amount in targets.items()
        if amount != 0
    )
    total_cost = Fraction(int(flow_cost_int), flow_scale * cost_scale)
    return _min_cost_output(total_cost), True, flow_edges


def _admitted_terminals(
    graph: FlowGraph | EdgeDisjointPathsGraph, source: int, sink: int
) -> bool:
    """Return whether terminals satisfy the operation's admitted domain."""
    try:
        _admit_terminals(graph, source, sink)
    except OperationDomainValidationError:
        return False
    return True


def verify_max_flow(claim: MaxFlowResult) -> bool:
    """Check capacities, conservation and absence of residual augmenting paths.

    The network has at most 64 vertices and 512 edges; no solver is rerun.
    """
    if not _admitted_terminals(claim.graph, claim.source, claim.sink):
        return False
    flows = {
        (edge.source, edge.target): edge.flow.as_fraction() for edge in claim.flow_edges
    }
    balance = [Fraction() for _ in range(claim.graph.vertex_count)]
    residual: list[set[int]] = [set() for _ in balance]
    for edge in claim.graph.edges:
        u, v = edge.source, edge.target
        amount = flows.get((u, v), Fraction())
        capacity = edge.capacity.as_fraction()
        if not 0 <= amount <= capacity:
            return False
        balance[u] -= amount
        balance[v] += amount
        if amount < capacity:
            residual[u].add(v)
        if amount > 0:
            residual[v].add(u)
    value = claim.flow_value.as_fraction()
    if any(
        amount
        != (-value if vertex == claim.source else value if vertex == claim.sink else 0)
        for vertex, amount in enumerate(balance)
    ):
        return False
    reached = {claim.source}
    frontier = [claim.source]
    while frontier:
        for vertex in residual[frontier.pop()]:
            if vertex not in reached:
                reached.add(vertex)
                frontier.append(vertex)
    return claim.sink not in reached


def verify_min_cut(claim: MinCutResult) -> bool:
    """Check the cut relation against the admitted source network.

    Verifies s-t separation and that the claimed value equals the cut
    capacity. Minimality is the producer's outcome: certifying it needs a
    primal flow witness or a solver rerun, neither of which this bounded
    relation check performs.
    """
    if not _admitted_terminals(claim.graph, claim.source, claim.sink):
        return False
    left, right = set(claim.reachable), set(claim.unreachable)
    if claim.source not in left or claim.sink not in right:
        return False
    capacity = sum(
        (
            edge.capacity.as_fraction()
            for edge in claim.graph.edges
            if edge.source in left and edge.target in right
        ),
        Fraction(),
    )
    return capacity == claim.cut_value.as_fraction()


def verify_edge_disjoint_paths(claim: EdgeDisjointPathsResult) -> bool:
    """Check path witnesses are edge-disjoint source-to-sink paths.

    Verifies endpoints, simplicity, edge membership, disjointness, and count
    alignment. Maximality (Menger) is the producer's outcome: certifying it
    needs a cut dual or a solver rerun, neither of which this bounded
    relation check performs.
    """
    if not _admitted_terminals(claim.graph, claim.source, claim.sink):
        return False
    edges = set(claim.graph.edges)
    used: set[tuple[int, int]] = set()
    if claim.path_count != len(claim.paths):
        return False
    for path in claim.paths:
        if (
            len(path) < 2
            or path[0] != claim.source
            or path[-1] != claim.sink
            or len(set(path)) != len(path)
        ):
            return False
        for edge in pairwise(path):
            if edge not in edges or edge in used:
                return False
            used.add(edge)
    return True


def verify_min_cost_flow(claim: MinCostFlowResult) -> bool:
    """Check feasibility, conservation, capacities, and cost of a flow claim.

    For the feasible branch this establishes the full feasibility relation
    against the retained network and demands. Optimality needs dual
    potentials, which the carrier does not retain, so it remains the
    producer's outcome. The infeasible branch carries no witness, so it
    does not verify and likewise remains a producer outcome.
    """
    try:
        _admit_min_cost_flow_source(claim.graph, claim.demands)
    except OperationDomainValidationError:
        return False
    if not claim.feasible:
        return False
    if not claim.flow_edges:
        return not any(claim.demands) and claim.total_cost.as_fraction() == 0
    edges = {(edge.source, edge.target): edge for edge in claim.graph.edges}
    if len(claim.flow_edges) > len(edges):
        return False
    seen: set[tuple[int, int]] = set()
    terms: list[tuple[int, int, Fraction, Fraction]] = []
    for record in claim.flow_edges:
        key = record.source, record.target
        edge = edges.get(key)
        if edge is None or key in seen:
            return False
        seen.add(key)
        amount = record.flow.as_fraction()
        if not 0 <= amount <= edge.capacity.as_fraction():
            return False
        if amount:
            terms.append(
                (record.source, record.target, amount, edge.cost.as_fraction())
            )
    # Only the submitted flow and the prices on its support enter these
    # rational sums. Unused arc denominators have no bearing on the witness.
    _bounded_scale(
        (amount.denominator for _, _, amount, _ in terms),
        "flow",
        MAX_CANONICAL_RATIONAL_DIGITS,
    )
    _bounded_scale(
        (cost.denominator for _, _, _, cost in terms),
        "cost",
        MAX_CANONICAL_RATIONAL_DIGITS,
    )
    net = [Fraction() for _ in range(claim.graph.vertex_count)]
    total = Fraction()
    for source, target, amount, cost in terms:
        net[source] -= amount
        net[target] += amount
        total += amount * cost
    return tuple(net) == claim.demands and total == claim.total_cost.as_fraction()
