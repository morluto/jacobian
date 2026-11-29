"""Bounded source checks for independence-number claims."""

from collections.abc import Iterator
from enum import Enum, auto

from jacobian._execution import request_checkpoint
from jacobian.math.graphs.values import SimpleUndirectedGraph

_MAX_EXACT_COMPONENT_ORDER = 14


class _Optimality(Enum):
    ESTABLISHED = auto()
    REFUTED = auto()
    UNRESOLVED = auto()


def _validation_work(graph: SimpleUndirectedGraph) -> int:
    order = len(graph.vertices)
    full, tail = divmod(order, _MAX_EXACT_COMPONENT_ORDER)
    # The sum of exponential search sizes is maximized by packing the
    # admitted component cutoff, including components created by peeling.
    # Peeling costs at most quadratically many degree tests. Component walks
    # and cycle tests are linear, and bipartite matching is polynomial.
    return (
        full * (1 << (_MAX_EXACT_COMPONENT_ORDER + 1))
        + (1 << (tail + 1))
        + order * (3 * order + len(graph.edges))
    )


def _small_optimum(mask: int, neighbors: list[int]) -> int:
    if not mask:
        return 0
    vertex = mask & -mask
    rest = mask ^ vertex
    without_neighbors = rest & ~neighbors[vertex.bit_length() - 1]
    if rest == without_neighbors:
        return 1 + _small_optimum(rest, neighbors)
    return max(
        1 + _small_optimum(without_neighbors, neighbors),
        _small_optimum(rest, neighbors),
    )


def _components(mask: int, neighbors: list[int]) -> Iterator[int]:
    remaining = mask
    while remaining:
        request_checkpoint("during graph independence component validation")
        frontier = remaining & -remaining
        component = 0
        while frontier:
            vertex = frontier & -frontier
            frontier ^= vertex
            remaining ^= vertex
            component |= vertex
            frontier |= neighbors[vertex.bit_length() - 1] & remaining
        yield component


def _component_optimum(component: int, neighbors: list[int]) -> int | None:
    order = component.bit_count()
    if order <= _MAX_EXACT_COMPONENT_ORDER:
        return _small_optimum(component, neighbors)
    pending = component
    while pending:
        vertex = pending & -pending
        if (neighbors[vertex.bit_length() - 1] & component).bit_count() != 2:
            return _bipartite_optimum(component, neighbors)
        pending ^= vertex
    # This connected degree-two component is a cycle. Adjacent pairs bound
    # the size by half the order, attained by taking alternating vertices.
    return order // 2


def _bipartite_optimum(component: int, neighbors: list[int]) -> int | None:
    import networkx as nx

    graph: nx.Graph[int] = nx.Graph()
    pending = component
    while pending:
        vertex = pending & -pending
        pending ^= vertex
        graph.add_node(vertex)
        rightward = neighbors[vertex.bit_length() - 1] & pending
        while rightward:
            neighbor = rightward & -rightward
            rightward ^= neighbor
            graph.add_edge(vertex, neighbor)
    try:
        sides = nx.algorithms.bipartite.color(graph)
    except nx.NetworkXError:
        return None
    matching = nx.algorithms.bipartite.maximum_matching(
        graph, top_nodes={node for node, side in sides.items() if side}
    )
    # Koenig's theorem identifies a minimum cover with a maximum matching.
    return component.bit_count() - len(matching) // 2


def _peel_leaves(component: int, neighbors: list[int]) -> tuple[int, int]:
    """Remove isolated vertices and leaf edges with their exact contribution."""
    offset = 0
    pending = component
    while pending:
        leaf = pending & -pending
        adjacent = neighbors[leaf.bit_length() - 1] & component
        if adjacent.bit_count() <= 1:
            # An optimum can include the leaf: swap its sole neighbor out if
            # necessary. The rest lies outside the leaf's closed neighborhood.
            component &= ~(leaf | adjacent)
            offset += 1
            pending = component
        else:
            pending ^= leaf
    return component, offset


def _check_optimality(
    graph: SimpleUndirectedGraph, witness: tuple[str, ...]
) -> _Optimality:
    vertex_bit = {vertex: 1 << i for i, vertex in enumerate(graph.vertices)}
    neighbors = [0] * len(vertex_bit)
    for left, right in graph.edges:
        left_bit, right_bit = vertex_bit[left], vertex_bit[right]
        neighbors[left_bit.bit_length() - 1] |= right_bit
        neighbors[right_bit.bit_length() - 1] |= left_bit
    witness_mask = sum(vertex_bit[vertex] for vertex in witness)
    all_vertices = (1 << len(vertex_bit)) - 1
    all_components_settled = True
    for component in _components(all_vertices, neighbors):
        chosen = (component & witness_mask).bit_count()
        if component.bit_count() <= _MAX_EXACT_COMPONENT_ORDER:
            if _small_optimum(component, neighbors) > chosen:
                return _Optimality.REFUTED
            continue

        remainder, lower_bound = _peel_leaves(component, neighbors)
        for part in _components(remainder, neighbors):
            optimum = _component_optimum(part, neighbors)
            if optimum is None:
                all_components_settled = False
                lower_bound += (part & witness_mask).bit_count()
            else:
                lower_bound += optimum
        if lower_bound > chosen:
            return _Optimality.REFUTED
    if all_components_settled:
        return _Optimality.ESTABLISHED
    if len(_greedy_independent_vertices(graph)) > len(witness):
        return _Optimality.REFUTED
    return _Optimality.UNRESOLVED


def _greedy_independent_vertices(graph: SimpleUndirectedGraph) -> tuple[str, ...]:
    """Build a deterministic feasible witness from the graph in degree order."""
    neighbors: dict[str, set[str]] = {vertex: set() for vertex in graph.vertices}
    for left, right in graph.edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    chosen: list[str] = []
    blocked: set[str] = set()
    for vertex in sorted(graph.vertices, key=lambda v: (len(neighbors[v]), v)):
        if vertex not in blocked:
            chosen.append(vertex)
            blocked.update(neighbors[vertex])
    return tuple(sorted(chosen))
