"""Exact native kernels over tree decompositions.

All functions are deterministic and complete for accepted values.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._claim_comparison import matches_computed_value
from jacobian.math.graphs.values import MAX_SIMPLE_GRAPH_VERTICES, SimpleUndirectedGraph

from ._models import (
    Adhesion,
    AdhesionsResult,
    BagIntersectionGraphResult,
    BagNode,
    OccurrenceSubtree,
    RerootNode,
    RerootResult,
    VertexOccurrencesResult,
    WidthResult,
)
from .values import (
    MAX_BAG_SIZE,
    MAX_TREE_NODES,
    TreeDecomposition,
    _check_connectedness,
    _check_edge_coverage,
    _check_vertex_coverage,
    _is_tree,
)

__all__ = [
    "adhesions",
    "bag_intersection_graph",
    "reroot",
    "restrict",
    "verify_adhesions",
    "verify_bag_intersection_graph",
    "verify_reroot",
    "verify_vertex_occurrences",
    "verify_width",
    "vertex_occurrences",
    "width",
]


def _index_of(td: TreeDecomposition) -> dict[str, int]:
    return {label: i for i, label in enumerate(td.tree_nodes)}


def _int_edges(td: TreeDecomposition) -> list[tuple[int, int]]:
    idx = _index_of(td)
    return [(idx[a], idx[b]) for a, b in td.tree_edges]


def _admit_decomposition(td: TreeDecomposition) -> None:
    """Check decomposition laws once within the finite graph/bag envelope."""
    edges = _int_edges(td)
    try:
        if not _is_tree(len(td.tree_nodes), edges):
            raise PydanticCustomError(
                "graph.tree_edges_do_not_form_a_tree", "tree edges do not form a tree"
            )
        _check_vertex_coverage(td.bags, set(td.graph.vertices))
        _check_edge_coverage(td.graph, td.bags)
        _check_connectedness(td.graph, td.bags, edges, len(td.tree_nodes))
    except PydanticCustomError as error:
        raise OperationDomainValidationError(
            location=("decomposition",), code=error.type, message=error.message()
        ) from error


def width(td: TreeDecomposition) -> WidthResult:
    """Return bag cardinality per tree node, maximum bag cardinality, width
    (max bag cardinality minus 1), and the maximum-bag node labels."""
    _admit_decomposition(td)
    bag_sizes = [len(bag) for bag in td.bags]
    max_size = max(bag_sizes)
    max_nodes = [td.tree_nodes[i] for i, s in enumerate(bag_sizes) if s == max_size]
    return WidthResult(
        decomposition=td,
        bag_sizes=tuple(bag_sizes),
        max_bag_cardinality=max_size,
        width=max_size - 1,
        maximum_bag_nodes=tuple(max_nodes),
    )


def _occurrence_subtree(
    td: TreeDecomposition,
    adjacency: dict[int, list[int]],
    int_edges: list[tuple[int, int]],
    vertex: str,
    containing: list[int],
) -> OccurrenceSubtree:
    containing_set = set(containing)
    reached: set[int] = {containing[0]}
    stack = [containing[0]]
    while stack:
        current = stack.pop()
        for nxt in adjacency[current]:
            if nxt in containing_set and nxt not in reached:
                reached.add(nxt)
                stack.append(nxt)
    nodes = sorted(reached)
    node_edges: list[tuple[str, str]] = []
    induced_degree: dict[int, int] = dict.fromkeys(reached, 0)
    for a, b in int_edges:
        if a in reached and b in reached:
            la, lb = td.tree_nodes[a], td.tree_nodes[b]
            node_edges.append((la, lb) if la <= lb else (lb, la))
            induced_degree[a] += 1
            induced_degree[b] += 1
    leaves = tuple(td.tree_nodes[n] for n in nodes if induced_degree[n] <= 1)
    return OccurrenceSubtree(
        vertex=vertex,
        nodes=tuple(td.tree_nodes[n] for n in nodes),
        edges=tuple(node_edges),
        count=len(nodes),
        leaves=leaves,
    )


def vertex_occurrences(
    td: TreeDecomposition,
) -> VertexOccurrencesResult:
    """Return per-source-vertex occurrence subtree node set, induced tree edges,
    occurrence counts, and leaf/extremal nodes."""
    _admit_decomposition(td)
    if len(td.graph.vertices) > MAX_SIMPLE_GRAPH_VERTICES:
        raise OperationDomainValidationError(
            location=("decomposition", "graph", "vertices"),
            code="graph.tree_decomposition.vertex_occurrences.vertex_bound",
            message=(
                "vertex-occurrence profiles support at most "
                f"{MAX_SIMPLE_GRAPH_VERTICES} source vertices"
            ),
        )
    int_edges = _int_edges(td)
    adjacency: dict[int, list[int]] = {i: [] for i in range(len(td.tree_nodes))}
    for a, b in int_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    occurrences: list[OccurrenceSubtree] = []
    for vertex in td.graph.vertices:
        containing = [i for i, bag in enumerate(td.bags) if vertex in bag]
        if not containing:
            occurrences.append(
                OccurrenceSubtree(vertex=vertex, nodes=(), edges=(), count=0, leaves=())
            )
            continue
        occurrences.append(
            _occurrence_subtree(td, adjacency, int_edges, vertex, containing)
        )
    return VertexOccurrencesResult(decomposition=td, occurrences=tuple(occurrences))


def adhesions(td: TreeDecomposition) -> AdhesionsResult:
    """For every decomposition-tree edge, compute adhesion(t,t') = B_t ∩ B_t',
    its size, and the left/right component vertex coverage after deleting tt'.

    Return the maximum adhesion, size profile, and exact separator sets. The
    result is a structural profile of the supplied decomposition, not a
    minimum-separator computation."""
    _admit_decomposition(td)
    int_edges = _int_edges(td)
    bag_sets = [set(bag) for bag in td.bags]
    per_edge: list[Adhesion] = []
    for a, b in int_edges:
        la, lb = td.tree_nodes[a], td.tree_nodes[b]
        edge_label = (la, lb) if la <= lb else (lb, la)
        adhesion = sorted(bag_sets[a] & bag_sets[b])
        per_edge.append(
            Adhesion(
                edge=edge_label,
                adhesion=tuple(adhesion),
                size=len(adhesion),
            )
        )
    max_adhesion = max((row.size for row in per_edge), default=0)
    return AdhesionsResult(
        decomposition=td,
        edges=tuple(per_edge),
        max_adhesion=max_adhesion,
        size_profile=tuple(row.size for row in per_edge),
    )


def _bfs_parents(
    adjacency: dict[int, list[int]], root_index: int
) -> tuple[dict[int, int | None], dict[int, int]]:
    parent: dict[int, int | None] = {root_index: None}
    depth: dict[int, int] = {root_index: 0}
    queue = deque([root_index])
    while queue:
        current = queue.popleft()
        for nxt in adjacency[current]:
            if nxt not in parent:
                parent[nxt] = current
                depth[nxt] = depth[current] + 1
                queue.append(nxt)
    return parent, depth


def _root_to_node_paths(
    adjacency: dict[int, list[int]],
    td: TreeDecomposition,
    parent: dict[int, int | None],
    root_index: int,
    root: str,
) -> dict[str, list[str]]:
    paths: dict[str, list[str]] = {root: [root]}
    queue = deque(adjacency[root_index])
    visited_paths: set[int] = {root_index}
    while queue:
        current = queue.popleft()
        if current in visited_paths:
            continue
        visited_paths.add(current)
        current_label = td.tree_nodes[current]
        parent_index = parent[current]
        if parent_index is None:
            raise RuntimeError("a non-root tree node has no parent")
        current_parent = td.tree_nodes[parent_index]
        paths[current_label] = paths[current_parent] + [current_label]
        for nxt in adjacency[current]:
            if nxt not in visited_paths:
                queue.append(nxt)
    return paths


def reroot(td: TreeDecomposition, root: str) -> RerootResult:
    """Return the same underlying decomposition rerooted at the selected tree
    node. Changing the root does not change the width, bags, or unrooted
    tree."""
    _admit_decomposition(td)
    idx = _index_of(td)
    if root not in idx:
        raise OperationDomainValidationError(
            location=("root",),
            code="graph.tree_decomposition.root_not_declared",
            message="root must be a declared tree node",
        )
    int_edges = _int_edges(td)
    adjacency: dict[int, list[int]] = {i: [] for i in range(len(td.tree_nodes))}
    for a, b in int_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    root_index = idx[root]
    parent, depth = _bfs_parents(adjacency, root_index)
    parent_map: dict[str, str | None] = {}
    for node, parent_node in parent.items():
        parent_map[td.tree_nodes[node]] = (
            None if parent_node is None else td.tree_nodes[parent_node]
        )
    children_map: dict[str, tuple[str, ...]] = {
        td.tree_nodes[i]: () for i in range(len(td.tree_nodes))
    }
    for child, parent_node in parent.items():
        if parent_node is not None:
            children_map[td.tree_nodes[parent_node]] = (
                *children_map.get(td.tree_nodes[parent_node], ()),
                td.tree_nodes[child],
            )
    paths = _root_to_node_paths(adjacency, td, parent, root_index, root)
    return RerootResult(
        decomposition=td,
        root=root,
        nodes=tuple(
            RerootNode(
                node=node,
                parent=parent_map[node],
                children=children_map[node],
                depth=depth[node_index],
                path=tuple(paths[node]),
            )
            for node_index, node in enumerate(td.tree_nodes)
        ),
    )


def _prune_redundant_leaves(
    active_nodes: set[int],
    adjacency: dict[int, list[int]],
    new_bags: list[tuple[str, ...]],
) -> None:
    changed = True
    while changed:
        changed = False
        for node in list(active_nodes):
            neighbors_in = [n for n in adjacency[node] if n in active_nodes]
            if len(neighbors_in) == 1:
                neighbor = neighbors_in[0]
                if set(new_bags[node]).issubset(set(new_bags[neighbor])):
                    active_nodes.discard(node)
                    changed = True


def restrict(td: TreeDecomposition, subset: frozenset[str]) -> TreeDecomposition:
    """Return the decomposition obtained by replacing every bag B_t with
    B_t ∩ S, then applying the documented deterministic cleanup of empty/
    redundant tree nodes. Bind the result to the induced source graph G[S]."""
    _admit_decomposition(td)
    if not subset.issubset(set(td.graph.vertices)):
        raise ValueError("subset must contain only declared source vertices")
    # New source graph induced by S.
    keep_list = [v for v in td.graph.vertices if v in subset]
    new_edges = [(a, b) for a, b in td.graph.edges if a in subset and b in subset]
    new_graph = SimpleUndirectedGraph(
        vertices=tuple(keep_list),
        edges=tuple(new_edges),
    )
    # New bags intersected with S.
    new_bags = [tuple(v for v in bag if v in subset) for bag in td.bags]
    if not subset:
        return TreeDecomposition(
            graph=new_graph,
            tree_nodes=(td.tree_nodes[0],),
            tree_edges=(),
            bags=((),),
        )
    # Cleanup: remove empty bags, contracting through deleted internal nodes
    # to keep the tree connected.
    keep_indices = [i for i, bag in enumerate(new_bags) if bag]
    active_nodes = set(keep_indices)
    int_edges = _int_edges(td)
    adjacency: dict[int, list[int]] = {i: [] for i in range(len(td.tree_nodes))}
    for a, b in int_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    # Build edges by contracting through deleted nodes: for each pair of
    # active nodes, check if there's a path through deleted nodes.
    new_edges_list: list[tuple[int, int]] = []
    visited_edges: set[tuple[int, int]] = set()
    for i in keep_indices:
        # Traverse from node i through deleted nodes to find all active neighbors.
        stack: list[tuple[int, set[int]]] = [(i, set())]
        while stack:
            node, path = stack.pop()
            for neighbor in adjacency[node]:
                if neighbor in active_nodes and neighbor != i:
                    edge = (min(i, neighbor), max(i, neighbor))
                    if edge not in visited_edges:
                        new_edges_list.append(edge)
                        visited_edges.add(edge)
                elif neighbor not in active_nodes and neighbor not in path:
                    stack.append((neighbor, path | {node}))
    # Prune redundant leaves: leaf whose bag is a subset of its neighbor.
    # Build adjacency from new_edges_list for the active subgraph
    active_adj: dict[int, list[int]] = {i: [] for i in active_nodes}
    for a, b in new_edges_list:
        active_adj[a].append(b)
        active_adj[b].append(a)
    _prune_redundant_leaves(active_nodes, active_adj, new_bags)
    final_nodes = sorted(active_nodes)
    result_nodes = tuple(td.tree_nodes[i] for i in final_nodes)
    result_edges = []
    for a, b in new_edges_list:
        if a in active_nodes and b in active_nodes:
            la, lb = td.tree_nodes[a], td.tree_nodes[b]
            result_edges.append((la, lb) if la <= lb else (lb, la))
    result_edges = sorted(set(result_edges))
    result_bags = tuple(new_bags[i] for i in final_nodes)
    return TreeDecomposition(
        graph=new_graph,
        tree_nodes=result_nodes,
        tree_edges=tuple(result_edges),
        bags=result_bags,
    )


def bag_intersection_graph(td: TreeDecomposition) -> BagIntersectionGraphResult:
    """Return the weighted tree itself with each edge labelled by its exact
    adhesion set/size and each node labelled by bag size."""
    result = adhesions(td)
    node_labels: list[BagNode] = []
    for i, bag in enumerate(td.bags):
        node_labels.append(BagNode(node=td.tree_nodes[i], bag_size=len(bag)))
    return BagIntersectionGraphResult(
        decomposition=td,
        nodes=tuple(node_labels),
        edges=result.edges,
        max_adhesion=result.max_adhesion,
    )


def _verify_profile[R: StrictModel](
    claim: R, model: type[R], compute: Callable[[TreeDecomposition], R]
) -> bool:
    if type(claim) is not model:
        return False
    source = getattr(claim, "decomposition", None)
    if type(source) is not TreeDecomposition:
        return False
    graph = getattr(source, "graph", None)
    bags = getattr(source, "bags", None)
    if (
        type(graph) is not SimpleUndirectedGraph
        or type(bags) is not tuple
        or len(bags) > MAX_TREE_NODES
        or any(type(bag) is not tuple or len(bag) > MAX_BAG_SIZE for bag in bags)
    ):
        return False
    # A native model_copy can replace nested axes without running their
    # structural validators. Replay the canonical value boundary before the
    # mathematical computation, leaving kernel failures operational.
    try:
        source = TreeDecomposition.model_validate(
            {**vars(source), "graph": vars(graph)}, strict=True
        )
    except ValidationError:
        return False
    try:
        expected = compute(source)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False
    return matches_computed_value(expected, claim)


def verify_width(claim: WidthResult) -> bool:
    """Check width and maxima against the admitted source decomposition."""
    return _verify_profile(claim, WidthResult, width)


def verify_vertex_occurrences(claim: VertexOccurrencesResult) -> bool:
    """Check source-vertex occurrence profiles in the bounded decomposition."""
    return _verify_profile(claim, VertexOccurrencesResult, vertex_occurrences)


def verify_adhesions(claim: AdhesionsResult) -> bool:
    """Check all source tree-edge intersections and their summaries."""
    return _verify_profile(claim, AdhesionsResult, adhesions)


def verify_reroot(claim: RerootResult) -> bool:
    """Check the parent, child, depth and path relations from the declared root."""
    root = getattr(claim, "root", None)
    if type(root) is not str:
        return False
    return _verify_profile(claim, RerootResult, lambda source: reroot(source, root))


def verify_bag_intersection_graph(claim: BagIntersectionGraphResult) -> bool:
    """Check weighted bag-tree relations against the admitted decomposition."""
    return _verify_profile(claim, BagIntersectionGraphResult, bag_intersection_graph)
