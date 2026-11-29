"""NetworkX conversion and Z3 kernels for bounded graph optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    remaining_timeout_ms,
)
from jacobian.math.graphs.optimization._budget import remaining_ms as _remaining_ms
from jacobian.math.graphs.optimization._coloring_models import (
    ChromaticGraph,
    ChromaticSearchStep,
    GraphChromaticNumberOutput,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def canonical_graph(graph: SimpleUndirectedGraph) -> SimpleUndirectedGraph:
    """Normalize vertex and undirected edge order for solver input."""

    edges = tuple(
        sorted(
            (min(edge_left, edge_right), max(edge_left, edge_right))
            for edge_left, edge_right in graph.edges
        )
    )
    return SimpleUndirectedGraph(vertices=tuple(sorted(graph.vertices)), edges=edges)


def coloring_cnf(
    graph: ChromaticGraph,
    colors: int,
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Build exactly-one and edge-separation clauses for one graph and k."""

    variable_names = tuple(
        f"v{vertex:02d}_c{color:02d}"
        for vertex in range(len(graph.vertices))
        for color in range(colors)
    )

    def variable(vertex: int, color: int) -> int:
        return vertex * colors + color + 1

    clauses: list[tuple[int, ...]] = []
    for vertex in range(len(graph.vertices)):
        clauses.append(tuple(variable(vertex, color) for color in range(colors)))
        for color_left in range(colors):
            for color_right in range(color_left + 1, colors):
                clauses.append(
                    (-variable(vertex, color_left), -variable(vertex, color_right))
                )
    vertex_index = {vertex: index for index, vertex in enumerate(graph.vertices)}
    for edge_left, edge_right in graph.edges:
        for color in range(colors):
            clauses.append(
                (
                    -variable(vertex_index[edge_left], color),
                    -variable(vertex_index[edge_right], color),
                )
            )
    return variable_names, tuple(clauses)


def build_simple_graph(graph: SimpleUndirectedGraph) -> Any:
    """Build a networkx Graph from a validated graph.

    The canonical value has already enforced uniqueness, canonical edge
    orientation, no self-loops, and declared endpoints.
    """

    import networkx as nx

    g: nx.Graph[Any] = nx.Graph()
    g.add_nodes_from(graph.vertices)
    for left, right in graph.edges:
        g.add_edge(left, right)
    return g


@dataclass(frozen=True, slots=True)
class ChromaticSearchResult:
    result: GraphChromaticNumberOutput
    lower_clique: tuple[str, ...]


def solve_chromatic_number(
    graph: ChromaticGraph,
    *,
    wall_seconds: int,
    started: float,
) -> ChromaticSearchResult:
    """Bounded Z3 k-colorability search returning EXACT or UNKNOWN.

    The result is always contract-valid.  EXACT carries the chromatic
    number, matching bounds, and a witness coloring.  UNKNOWN carries the
    partial lower/upper bounds, the incumbent greedy coloring, and the
    tested k-colorability trace; it is never a negative conclusion.
    """

    import z3

    vertices = graph.vertices
    n = len(vertices)
    if n == 0:
        return ChromaticSearchResult(
            GraphChromaticNumberOutput(
                status="EXACT",
                vertices=vertices,
                order=0,
                chromatic_number=0,
                lower_bound=0,
                upper_bound=0,
                coloring={},
                solver_status="SPECIAL_CASE",
                tested=(),
                detail="the empty graph requires zero colors",
            ),
            (),
        )

    seed = tuple(graph.edges[0]) if graph.edges else vertices[:1]
    if _remaining_ms(started, wall_seconds) <= 0:
        return _unknown_chromatic_result(
            vertices=vertices,
            lower_clique=seed,
            upper_bound=n,
            coloring={vertex: color for color, vertex in enumerate(vertices)},
            tested=[],
            detail="the chromatic-number wall-clock budget expired",
        )

    import networkx as nx

    networkx_graph = build_simple_graph(graph)
    # A proper DSATUR coloring and a clique supply the initial bounds.
    greedy_raw = nx.coloring.greedy_color(
        networkx_graph, strategy="saturation_largest_first"
    )
    greedy = {vertex: int(greedy_raw[vertex]) for vertex in vertices}
    upper_bound = max(greedy.values(), default=-1) + 1
    if _remaining_ms(started, wall_seconds) <= 0:
        return _unknown_chromatic_result(
            vertices=vertices,
            lower_clique=seed,
            upper_bound=upper_bound,
            coloring=greedy,
            tested=[],
            detail="the chromatic-number wall-clock budget expired",
        )
    # One clique supplies a lower bound without enumerating maximal cliques.
    if graph.edges:
        clique = tuple(sorted(nx.approximation.max_clique(networkx_graph)))
        if len(clique) > len(seed):
            seed = clique
    starting_lower_bound = len(seed)
    if _remaining_ms(started, wall_seconds) <= 0:
        return _unknown_chromatic_result(
            vertices=vertices,
            lower_clique=seed,
            upper_bound=upper_bound,
            coloring=greedy,
            tested=[],
            detail="the chromatic-number wall-clock budget expired",
        )
    if upper_bound == starting_lower_bound:
        return ChromaticSearchResult(
            GraphChromaticNumberOutput(
                status="EXACT",
                vertices=vertices,
                order=n,
                chromatic_number=upper_bound,
                lower_bound=upper_bound,
                upper_bound=upper_bound,
                coloring=greedy,
                solver_status="SPECIAL_CASE",
                tested=(),
                detail="a proper coloring and a clique establish matching bounds",
            ),
            seed,
        )

    rejected: list[ChromaticSearchStep] = []
    encoded_graph = canonical_graph(graph)
    for colors in range(starting_lower_bound, upper_bound + 1):
        remaining_ms = _remaining_ms(started, wall_seconds)
        if remaining_ms <= 0:
            return _unknown_chromatic_result(
                vertices=vertices,
                lower_clique=seed,
                upper_bound=upper_bound,
                coloring=greedy,
                tested=rejected,
                detail="the chromatic-number wall-clock budget expired",
            )
        solver = z3.Solver()
        solver.set(timeout=remaining_timeout_ms(max(1, remaining_ms)))
        variable_names, clauses = coloring_cnf(encoded_graph, colors)
        variables = {
            index: z3.Bool(name) for index, name in enumerate(variable_names, start=1)
        }
        for clause in clauses:
            literals = tuple(
                variables[abs(literal)]
                if literal > 0
                else z3.Not(variables[abs(literal)])
                for literal in clause
            )
            solver.add(z3.Or(*literals))

        result = solver.check()
        if result == z3.unknown:
            return _unknown_chromatic_result(
                vertices=vertices,
                lower_clique=seed,
                upper_bound=upper_bound,
                coloring=greedy,
                tested=[
                    *rejected,
                    ChromaticSearchStep(colors=colors, status="UNKNOWN"),
                ],
                detail=(
                    "Z3 did not settle the k-colorability decision within the "
                    "remaining wall-clock budget"
                ),
            )
        if result == z3.unsat:
            rejected.append(ChromaticSearchStep(colors=colors, status="UNSATISFIABLE"))
            continue

        model = solver.model()
        coloring = {
            node: next(
                color
                for color in range(colors)
                if z3.is_true(
                    model.eval(
                        variables[index * colors + color + 1],
                        model_completion=True,
                    )
                )
            )
            for index, node in enumerate(encoded_graph.vertices)
        }
        return ChromaticSearchResult(
            GraphChromaticNumberOutput(
                status="EXACT",
                vertices=vertices,
                order=n,
                chromatic_number=colors,
                lower_bound=colors,
                upper_bound=colors,
                coloring=coloring,
                solver_status="SATISFIABLE",
                tested=(
                    *rejected,
                    ChromaticSearchStep(colors=colors, status="SATISFIABLE"),
                ),
                detail="Z3 found the first satisfying k after settling all smaller k",
            ),
            seed,
        )

    # Exhausting the range would reject the known feasible greedy coloring.
    raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)


def _unknown_chromatic_result(
    *,
    vertices: tuple[str, ...],
    lower_clique: tuple[str, ...],
    upper_bound: int,
    coloring: dict[str, int],
    tested: list[ChromaticSearchStep],
    detail: str,
) -> ChromaticSearchResult:
    rejected = len(tested) - bool(tested and tested[-1].status == "UNKNOWN")
    return ChromaticSearchResult(
        GraphChromaticNumberOutput(
            status="UNKNOWN",
            vertices=vertices,
            order=len(vertices),
            lower_bound=len(lower_clique) + rejected,
            upper_bound=upper_bound,
            coloring=coloring,
            solver_status="UNKNOWN",
            tested=tuple(tested),
            detail=detail,
        ),
        lower_clique,
    )
