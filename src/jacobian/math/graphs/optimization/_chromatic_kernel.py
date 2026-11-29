"""NetworkX conversion and Z3 kernels for bounded graph optimization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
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

MAX_CHROMATIC_REFUTATION_BYTES = 128 * 1024
CHROMATIC_PROOF_FILE_BYTES = 1024 * 1024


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
    *,
    clique: tuple[str, ...] = (),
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
    # Renaming colors on a clique preserves k-colorability. Append these units
    # after the source clauses so both processes use the same variable axis.
    clauses.extend(
        (variable(vertex_index[vertex], color),) for color, vertex in enumerate(clique)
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
    refutation: str = ""


def _read_refutation(path: Path) -> str | None:
    # Ignore the solver's input and deletion records. Each retained addition
    # must be implied by the parent's own clauses and earlier additions.
    with path.open("rb") as stream:
        raw = stream.read(CHROMATIC_PROOF_FILE_BYTES + 1)
    if len(raw) >= CHROMATIC_PROOF_FILE_BYTES:
        return None
    additions = b"\n".join(
        line for line in raw.splitlines() if not line.startswith((b"i ", b"d "))
    )
    if len(additions) > MAX_CHROMATIC_REFUTATION_BYTES:
        return None
    if not additions:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    return additions.decode("ascii")


@dataclass(frozen=True, slots=True)
class _Colorable:
    coloring: dict[str, int]


@dataclass(frozen=True, slots=True)
class _Uncolorable:
    refutation: str


@dataclass(frozen=True, slots=True)
class _Undecided:
    detail: str


def _test_colorability(
    graph: ChromaticGraph,
    colors: int,
    clique: tuple[str, ...],
    remaining: Callable[[], int],
    proof_path: Path | None,
) -> _Colorable | _Uncolorable | _Undecided:
    import z3

    if proof_path is None:
        solver = z3.Solver()
        names, clauses = coloring_cnf(graph, colors)
    else:
        proof_path.unlink(missing_ok=True)
        solver = z3.Tactic("sat").solver()
        solver.set(
            **{"drat.file": str(proof_path), "drat.binary": False, "elim_vars": False}
        )
        names, clauses = coloring_cnf(graph, colors, clique=clique)
    variables = {index: z3.Bool(name) for index, name in enumerate(names, start=1)}
    for clause in clauses:
        solver.add(
            z3.Or(
                *(
                    variables[literal] if literal > 0 else z3.Not(variables[-literal])
                    for literal in clause
                )
            )
        )

    timeout = remaining()
    if timeout <= 0:
        return _Undecided("the chromatic-number wall-clock budget expired")
    solver.set(timeout=remaining_timeout_ms(timeout))
    result = solver.check()
    if result == z3.unknown:
        return _Undecided(
            "Z3 did not settle k-colorability within the remaining wall-clock budget"
        )
    if result == z3.unsat:
        if proof_path is None:
            return _Uncolorable("")
        del solver  # Close the proof log before consuming its final record.
        proof = _read_refutation(proof_path)
        if proof is None:
            return _Undecided(
                "the k-colorability refutation exceeded the proof size budget"
            )
        return _Uncolorable(proof)

    model = solver.model()
    return _Colorable(
        {
            node: next(
                color
                for color in range(colors)
                if z3.is_true(
                    model.eval(
                        variables[index * colors + color + 1], model_completion=True
                    )
                )
            )
            for index, node in enumerate(graph.vertices)
        }
    )


def solve_chromatic_number(
    graph: ChromaticGraph,
    *,
    wall_seconds: int,
    started: float,
    proof_path: Path | None = None,
) -> ChromaticSearchResult:
    """Bounded Z3 k-colorability search returning EXACT or UNKNOWN.

    The result is always contract-valid.  EXACT carries the chromatic
    number, matching bounds, and a witness coloring.  UNKNOWN carries the
    partial lower/upper bounds, the incumbent greedy coloring, and the
    tested k-colorability trace; it is never a negative conclusion.
    """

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
    refutation = ""
    encoded_graph = canonical_graph(graph)

    def remaining() -> int:
        return _remaining_ms(started, wall_seconds)

    for colors in range(starting_lower_bound, upper_bound + 1):
        if remaining() <= 0:
            return _unknown_chromatic_result(
                vertices=vertices,
                lower_clique=seed,
                upper_bound=upper_bound,
                coloring=greedy,
                tested=rejected,
                refutation=refutation,
                detail="the chromatic-number wall-clock budget expired",
            )
        decision = (
            _Colorable(greedy)
            if colors == upper_bound
            else _test_colorability(encoded_graph, colors, seed, remaining, proof_path)
        )
        if isinstance(decision, _Undecided):
            return _unknown_chromatic_result(
                vertices=vertices,
                lower_clique=seed,
                upper_bound=upper_bound,
                coloring=greedy,
                tested=[
                    *rejected,
                    ChromaticSearchStep(colors=colors, status="UNKNOWN"),
                ],
                refutation=refutation,
                detail=decision.detail,
            )
        if isinstance(decision, _Uncolorable):
            refutation = decision.refutation
            rejected.append(ChromaticSearchStep(colors=colors, status="UNSATISFIABLE"))
            continue

        return ChromaticSearchResult(
            GraphChromaticNumberOutput(
                status="EXACT",
                vertices=vertices,
                order=n,
                chromatic_number=colors,
                lower_bound=colors,
                upper_bound=colors,
                coloring=decision.coloring,
                solver_status="SATISFIABLE",
                tested=(
                    *rejected,
                    ChromaticSearchStep(colors=colors, status="SATISFIABLE"),
                ),
                detail="a proper coloring witnesses the first feasible k",
            ),
            seed,
            refutation,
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
    refutation: str = "",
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
        refutation,
    )
