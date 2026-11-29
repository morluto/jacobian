"""Typed wire contracts for graph coloring and independent set operations."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, WithJsonSchema, model_validator
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.math._labels import OpaqueLabel
from jacobian.math.graphs._input import (
    GraphValueInputEncoding,
    IndexedSimpleUndirectedGraphInput,
    SimpleUndirectedGraphInput,
    indexed_graph_input_schema,
    simple_graph_input_schema,
)
from jacobian.math.graphs.values import (
    MAX_SIMPLE_GRAPH_VERTICES,
    IndexedSimpleUndirectedGraph,
    SimpleUndirectedGraph,
)

# The old 64-vertex envelope admitted a complete 64-vertex graph, hence at
# most C(64, 2) edge variables.  Retain that formula/output envelope rather
# than treating 64 vertices as the mathematical domain: sparse graphs on the
# shared 256-vertex axis are no more expensive in the vertex-coloring formula.
MAX_COLORING_VERTICES = MAX_SIMPLE_GRAPH_VERTICES
_DENSE_COLORING_REFERENCE_ORDER = 64
MAX_COLORING_COLORS = _DENSE_COLORING_REFERENCE_ORDER
MAX_EDGE_COLORING_EDGES = (
    _DENSE_COLORING_REFERENCE_ORDER * (_DENSE_COLORING_REFERENCE_ORDER - 1) // 2
)
# Edge coloring has one inequality for every incident pair of edges.  A K_64
# has 64 * C(63, 2) such pairs; this is the retained bound on the materialized
# edge-coloring formula and checker, independently of the vertex count.
MAX_EDGE_COLORING_CONFLICT_PAIRS = (
    _DENSE_COLORING_REFERENCE_ORDER
    * (_DENSE_COLORING_REFERENCE_ORDER - 1)
    * (_DENSE_COLORING_REFERENCE_ORDER - 2)
    // 2
)
# Polynomial-time checks (independent_set.maximal, edge_coloring.check) and
# SAT-based operations use the shared 256-vertex graph axis.  The derived
# edge-variable and incident-pair limits above bound formula construction;
# SAT search itself remains bounded by the explicit conflict budget.
DEFAULT_SOLVER_CONFLICT_BUDGET = 100_000
"""Default request-visible SAT conflict budget for one colorability decision."""

MAX_SOLVER_CONFLICT_BUDGET = 1_000_000
"""Upper bound on the accepted SAT conflict budget."""


def _require_indexed_coloring_graph(graph: IndexedSimpleUndirectedGraph) -> None:
    if graph.vertex_count > MAX_COLORING_VERTICES:
        raise PydanticCustomError(
            "graph.coloring_vertex_count_exceeds_formula_bound",
            f"coloring operations support at most {MAX_COLORING_VERTICES} vertices",
        )
    if len(graph.edges) > MAX_EDGE_COLORING_EDGES:
        raise PydanticCustomError(
            "graph.coloring_edge_count_exceeds_formula_bound",
            "coloring operations support at most "
            f"{MAX_EDGE_COLORING_EDGES} adjacency constraints",
        )


def _indexed_coloring_graph_schema(*, request: bool = False) -> JsonSchemaValue:
    """Project the coloring envelope onto the shared indexed graph value."""

    schema = (
        indexed_graph_input_schema()
        if request
        else IndexedSimpleUndirectedGraph.model_json_schema()
    )
    schema["description"] = (
        "An integer-indexed simple undirected graph accepted by the coloring "
        f"operations: at most {MAX_COLORING_VERTICES} vertices and at most "
        f"{MAX_EDGE_COLORING_EDGES} adjacency constraints. Sparse graphs may "
        "use the full vertex axis."
    )
    schema["properties"]["vertex_count"].update(maximum=MAX_COLORING_VERTICES)
    schema["properties"]["edges"].update(maxItems=MAX_EDGE_COLORING_EDGES)
    return schema


IndexedColoringGraph = Annotated[
    IndexedSimpleUndirectedGraph,
    WithJsonSchema(_indexed_coloring_graph_schema()),
]

IndexedColoringGraphInput = Annotated[
    IndexedSimpleUndirectedGraphInput,
    WithJsonSchema(_indexed_coloring_graph_schema(request=True), mode="validation"),
]


def _edge_coloring_graph_schema(*, request: bool = False) -> JsonSchemaValue:
    """Project the edge-coloring input bounds onto the shared graph schema."""

    schema = (
        simple_graph_input_schema()
        if request
        else SimpleUndirectedGraph.model_json_schema()
    )
    schema["description"] = (
        "A simple undirected graph accepted by the edge-coloring operations: "
        f"at most {MAX_COLORING_VERTICES} vertices, at most "
        f"{MAX_EDGE_COLORING_EDGES} edges, and at most "
        f"{MAX_EDGE_COLORING_CONFLICT_PAIRS} incident-edge constraints."
    )
    schema["properties"]["vertices"].update(maxItems=MAX_COLORING_VERTICES)
    schema["properties"]["edges"].update(maxItems=MAX_EDGE_COLORING_EDGES)
    return schema


EdgeColoringGraph = Annotated[
    SimpleUndirectedGraph,
    WithJsonSchema(_edge_coloring_graph_schema()),
]


EdgeColoringGraphInput = Annotated[
    SimpleUndirectedGraphInput,
    WithJsonSchema(_edge_coloring_graph_schema(request=True), mode="validation"),
]


def _incident_edge_index_pairs_for_canonical_graph(
    graph: SimpleUndirectedGraph,
) -> list[tuple[int, int]]:
    """Return pairs of edge indices that share a vertex (must differ in color)."""
    incidence: dict[str, list[int]] = {}
    for edge_index, (u, v) in enumerate(graph.edges):
        incidence.setdefault(u, []).append(edge_index)
        incidence.setdefault(v, []).append(edge_index)
    pairs: list[tuple[int, int]] = []
    for indices in incidence.values():
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                pairs.append((indices[a], indices[b]))
    return pairs


def _edge_coloring_conflict_pair_count(graph: SimpleUndirectedGraph) -> int:
    """Count edge-pair inequalities without materializing the pair list."""

    degrees = dict.fromkeys(graph.vertices, 0)
    for left, right in graph.edges:
        degrees[left] += 1
        degrees[right] += 1
    return sum(degree * (degree - 1) // 2 for degree in degrees.values())


def _require_edge_coloring_graph_bound(graph: SimpleUndirectedGraph) -> None:
    if len(graph.edges) > MAX_EDGE_COLORING_EDGES:
        raise PydanticCustomError(
            "graph.edge_coloring_edge_count_exceeds_formula_bound",
            f"edge-coloring supports at most {MAX_EDGE_COLORING_EDGES} edges",
        )
    if _edge_coloring_conflict_pair_count(graph) > MAX_EDGE_COLORING_CONFLICT_PAIRS:
        raise PydanticCustomError(
            "graph.edge_coloring_incident_pair_count_exceeds_formula_bound",
            "edge-coloring supports at most "
            f"{MAX_EDGE_COLORING_CONFLICT_PAIRS} incident-edge constraints",
        )


def _require_coloring_sequence(
    graph: SimpleUndirectedGraph,
    coloring: tuple[int, ...],
    colors: int,
) -> None:
    if len(coloring) != len(graph.edges):
        raise PydanticCustomError(
            "graph.coloring_must_assign_one_color_per_edge",
            "coloring must assign one color per edge",
        )
    for value in coloring:
        if not 0 <= value < colors:
            raise PydanticCustomError(
                "graph.coloring_values_must_be_in_0_colors_1",
                "coloring values must be in 0..colors-1",
            )


class KColorabilityRequest(StrictModel):
    """Decide whether a bounded simple graph admits a proper ``k``-coloring."""

    graph: IndexedColoringGraphInput
    colors: int = Field(ge=1, le=MAX_COLORING_COLORS)
    solver_conflicts: int = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
        description=(
            "Request-visible SAT work budget: the exact solver is cut off "
            "after this many conflict clauses; exhaustion is an operational "
            "timeout and establishes no coloring decision."
        ),
    )


class VertexColoringAssignment(StrictModel):
    """A graph-indexed vertex-coloring witness.

    ``coloring[i]`` is the color assigned to vertex ``i``.  This carrier
    checks its graph, palette, and axis shape; properness is a separate
    consumer-side relation check.
    """

    graph: IndexedColoringGraph
    colors: int = Field(ge=1, le=MAX_COLORING_COLORS)
    coloring: tuple[StrictInt, ...] = Field(
        max_length=MAX_COLORING_VERTICES,
        description="Colors aligned to graph vertices in 0..colors-1.",
    )

    @model_validator(mode="after")
    def require_structural_assignment(self) -> Self:
        if len(self.coloring) != self.graph.vertex_count:
            raise PydanticCustomError(
                "graph.coloring_must_assign_one_color_per_vertex",
                "coloring must assign one color per vertex",
            )
        if any(not 0 <= color < self.colors for color in self.coloring):
            raise PydanticCustomError(
                "graph.coloring_values_must_be_in_0_colors_1",
                "coloring values must be in 0..colors-1",
            )
        return self


class KColorabilityResult(StrictModel):
    """Whether a proper ``k``-coloring exists, with one coloring witness."""

    graph: IndexedColoringGraph
    colors: int = Field(ge=1, le=MAX_COLORING_COLORS)
    solver_conflicts: int = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
    )
    status: Literal["DECIDED"] = "DECIDED"
    colorable: bool
    coloring: VertexColoringAssignment | None = None
    vertex_count: int = Field(ge=0, le=MAX_COLORING_VERTICES)

    @classmethod
    def _from_kernel(
        cls,
        *,
        graph: IndexedSimpleUndirectedGraph,
        colors: int,
        solver_conflicts: int,
        coloring: tuple[int, ...] | None,
    ) -> Self:
        """Construct a result already established by the owner-local kernel."""

        assignment = (
            VertexColoringAssignment(graph=graph, colors=colors, coloring=coloring)
            if coloring is not None
            else None
        )
        return cls.model_construct(
            graph=graph,
            colors=colors,
            solver_conflicts=solver_conflicts,
            status="DECIDED",
            colorable=coloring is not None,
            coloring=assignment,
            vertex_count=graph.vertex_count,
        )

    @model_validator(mode="after")
    def require_claim_consistency(self) -> Self:
        if self.vertex_count != self.graph.vertex_count:
            raise PydanticCustomError(
                "graph.vertex_count_must_equal_the_graph_s_vertex_count",
                "vertex_count must equal the graph's vertex count",
            )
        if self.colorable:
            _require_k_colorability_positive_witness(self)
        else:
            _require_k_colorability_negative_shape(self)
        return self


class PrecoloringEdgeRepairRequest(StrictModel):
    """Minimize monochromatic edges over bounded total coloring extensions.

    The first exact slice admits up to 256 indexed vertices, 2016 edges, 64
    colors, at most one fixed color per vertex, and a request-visible Z3
    conflict budget of at most 1,000,000. Sparse graphs may use the full
    vertex axis; dense graphs are bounded by the shared coloring edge bound.
    """

    graph: IndexedColoringGraphInput
    colors: int = Field(ge=1, le=MAX_COLORING_COLORS)
    fixed_colors: tuple[tuple[int, int], ...] = Field(
        default=(),
        max_length=MAX_COLORING_VERTICES,
        description=(
            "Fixed vertex colors in compact (vertex, color) source-index order. "
            "Empty means no fixed assignments."
        ),
    )
    solver_conflicts: int = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
    )

    @model_validator(mode="after")
    def require_source_bound_precolouring(self) -> Self:
        if len(self.fixed_colors) > self.graph.vertex_count:
            raise PydanticCustomError(
                "graph.precoloring_too_many_fixed_colors",
                "fixed_colors cannot assign more vertices than the graph has",
            )
        if any(
            vertex < 0 or vertex >= self.graph.vertex_count
            for vertex, _ in self.fixed_colors
        ):
            raise PydanticCustomError(
                "graph.precoloring_fixed_vertex_out_of_range",
                "every fixed-color vertex must use the source graph axis",
            )
        if any(color < 0 or color >= self.colors for _, color in self.fixed_colors):
            raise PydanticCustomError(
                "graph.precoloring_fixed_color_out_of_range",
                "every fixed color must be in 0..colors-1",
            )
        fixed_vertices = tuple(vertex for vertex, _ in self.fixed_colors)
        if len(set(fixed_vertices)) != len(fixed_vertices):
            raise PydanticCustomError(
                "graph.precoloring_fixed_colors_must_assign_one_color_per_vertex",
                "fixed_colors must assign one color per vertex",
            )
        if tuple(sorted(fixed_vertices)) != fixed_vertices:
            raise PydanticCustomError(
                "graph.precoloring_fixed_colors_must_be_strictly_increasing",
                "fixed_colors must use strictly increasing source vertices",
            )
        return self


def _monochromatic_edge_indices(
    graph: IndexedSimpleUndirectedGraph, coloring: tuple[int, ...]
) -> tuple[int, ...]:
    """Collect exactly the source edges made monochromatic by an assignment."""

    return tuple(
        index
        for index, (left, right) in enumerate(graph.edges)
        if coloring[left] == coloring[right]
    )


class _PrecoloringEdgeRepairContext(StrictModel):
    """Shared checked context for kernel construction and caller-authored claims."""

    graph: IndexedColoringGraph
    colors: int = Field(ge=1, le=MAX_COLORING_COLORS)
    fixed_colors: tuple[tuple[int, int], ...] = Field(
        default=(),
        max_length=MAX_COLORING_VERTICES,
    )
    solver_conflicts: int = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
    )

    def _require_coloring_context(self, coloring: VertexColoringAssignment) -> None:
        if coloring.graph != self.graph or coloring.colors != self.colors:
            raise PydanticCustomError(
                "graph.precoloring_witness_must_bind_source_and_palette",
                "coloring must bind the result graph and palette",
            )
        result_vertices = tuple(vertex for vertex, _ in self.fixed_colors)
        if len(set(result_vertices)) != len(result_vertices):
            raise PydanticCustomError(
                "graph.precoloring_fixed_colors_must_assign_one_color_per_vertex",
                "fixed_colors must assign one color per vertex",
            )
        if tuple(sorted(result_vertices)) != result_vertices:
            raise PydanticCustomError(
                "graph.precoloring_fixed_colors_must_be_strictly_increasing",
                "fixed_colors must use strictly increasing source vertices",
            )
        if any(
            vertex < 0 or vertex >= self.graph.vertex_count
            for vertex, _ in self.fixed_colors
        ):
            raise PydanticCustomError(
                "graph.precoloring_fixed_vertex_out_of_range",
                "every fixed-color vertex must use the source graph axis",
            )
        if any(color < 0 or color >= self.colors for _, color in self.fixed_colors):
            raise PydanticCustomError(
                "graph.precoloring_fixed_color_out_of_range",
                "every fixed color must be in 0..colors-1",
            )
        fixed: dict[int, int] = dict(self.fixed_colors)
        if any(coloring.coloring[vertex] != color for vertex, color in fixed.items()):
            raise PydanticCustomError(
                "graph.precoloring_witness_must_extend_fixed_colors",
                "coloring must extend every fixed color",
            )


class _CheckedPrecoloringEdgeRepairContext(_PrecoloringEdgeRepairContext):
    """Validate a kernel assignment before deriving its repaired-edge relation."""

    coloring: VertexColoringAssignment

    @model_validator(mode="after")
    def bind_coloring_context(self) -> Self:
        self._require_coloring_context(self.coloring)
        return self


class PrecoloringEdgeRepairResult(_PrecoloringEdgeRepairContext):
    """One exact minimum edge-repair optimum and its total coloring witness.

    The producing kernel establishes optimality and the monochromatic-edge
    relation. Parsing retains bounded witness structure and source context;
    it does not establish a caller-authored repair claim.
    """

    repaired_edge_count: int = Field(ge=0, le=MAX_EDGE_COLORING_EDGES)
    coloring: VertexColoringAssignment
    repaired_edge_indices: tuple[int, ...] = Field(max_length=MAX_EDGE_COLORING_EDGES)

    @model_validator(mode="after")
    def bind_optimum_witness(self) -> Self:
        if self.repaired_edge_count != len(self.repaired_edge_indices):
            raise PydanticCustomError(
                "graph.precoloring_repair_count_must_match_indices",
                "repaired_edge_count must equal repaired_edge_indices length",
            )
        if len(set(self.repaired_edge_indices)) != len(self.repaired_edge_indices):
            raise PydanticCustomError(
                "graph.precoloring_repaired_edges_must_be_unique",
                "repaired_edge_indices must be unique",
            )
        if tuple(sorted(self.repaired_edge_indices)) != self.repaired_edge_indices:
            raise PydanticCustomError(
                "graph.precoloring_repaired_edges_must_be_sorted",
                "repaired_edge_indices must be sorted",
            )
        if any(
            index < 0 or index >= len(self.graph.edges)
            for index in self.repaired_edge_indices
        ):
            raise PydanticCustomError(
                "graph.precoloring_repaired_edges_must_be_source_bound",
                "repaired_edge_indices must use the source edge axis",
            )
        self._require_coloring_context(self.coloring)
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        graph: IndexedSimpleUndirectedGraph,
        colors: int,
        fixed_colors: tuple[tuple[int, int], ...],
        solver_conflicts: int,
        coloring: tuple[int, ...],
    ) -> Self:
        """Check a solved coloring, then derive its repair relation exactly once.

        The operation has admitted the source and established optimality. The
        shared context still checks all field bounds, the total assignment,
        source/palette binding, and the fixed-color extension. Only the sorted,
        source-bound repaired indices and their count are trusted here because
        this factory derives them. Public parsing retains their structural
        shape and source references without deriving the relation again.
        """

        context = _CheckedPrecoloringEdgeRepairContext(
            graph=graph,
            colors=colors,
            fixed_colors=fixed_colors,
            solver_conflicts=solver_conflicts,
            coloring=VertexColoringAssignment(
                graph=graph, colors=colors, coloring=coloring
            ),
        )
        repaired = _monochromatic_edge_indices(context.graph, context.coloring.coloring)
        return cls.model_construct(
            graph=context.graph,
            colors=context.colors,
            fixed_colors=context.fixed_colors,
            solver_conflicts=context.solver_conflicts,
            coloring=context.coloring,
            repaired_edge_count=len(repaired),
            repaired_edge_indices=repaired,
        )


def _require_k_colorability_positive_witness(result: KColorabilityResult) -> None:
    """A colorable claim must carry a proper source-bound witness."""

    if result.coloring is None:
        raise PydanticCustomError(
            "graph.a_colorable_result_must_carry_a_coloring_witness",
            "a colorable result must carry a coloring witness",
        )
    if result.coloring.graph != result.graph or result.coloring.colors != result.colors:
        raise PydanticCustomError(
            "graph.coloring_witness_must_bind_result_graph_and_palette",
            "coloring witness must bind the result graph and palette",
        )


def _require_k_colorability_negative_shape(result: KColorabilityResult) -> None:
    """A non-colorability claim carries no positive witness."""

    if result.coloring is not None:
        raise PydanticCustomError(
            "graph.a_non_colorable_result_must_not_carry_a_coloring",
            "a non-colorable result must not carry a coloring",
        )
    if not result.graph.edges:
        raise PydanticCustomError(
            "graph.empty_graph_is_k_colorable_but_result_claims_not",
            "empty graph is k-colorable but result claims not colorable",
        )


class MaximalIndependentSetRequest(StrictModel):
    """One canonical candidate set in a bounded simple graph."""

    graph: IndexedColoringGraphInput
    candidate_set: tuple[int, ...] = Field(max_length=MAX_COLORING_VERTICES)

    @model_validator(mode="after")
    def require_canonical_candidate_set(self) -> Self:
        if tuple(sorted(self.candidate_set)) != self.candidate_set:
            raise PydanticCustomError(
                "graph.candidate_set_must_be_strictly_increasing",
                "candidate_set must be strictly increasing",
            )
        if len(set(self.candidate_set)) != len(self.candidate_set):
            raise PydanticCustomError(
                "graph.candidate_set_must_not_contain_duplicate_vertice",
                "candidate_set must not contain duplicate vertices",
            )
        if any(
            vertex < 0 or vertex >= self.graph.vertex_count
            for vertex in self.candidate_set
        ):
            raise PydanticCustomError(
                "graph.candidate_vertices_must_lie_in_0_vertex_count_1",
                "candidate vertices must lie in 0..vertex_count-1",
            )
        return self


class MaximalIndependentSetResult(StrictModel):
    """A closed decision with a concrete rejection witness when applicable."""

    graph: IndexedSimpleUndirectedGraph
    candidate_set: tuple[int, ...]
    decision: Literal["MAXIMAL", "NOT_INDEPENDENT", "INDEPENDENT_NOT_MAXIMAL"]
    blocking_edge: tuple[int, int] | None = None
    addable_vertex: int | None = None

    @model_validator(mode="after")
    def bind_witness_to_decision(self) -> Self:
        if tuple(sorted(set(self.candidate_set))) != self.candidate_set or any(
            vertex < 0 or vertex >= self.graph.vertex_count
            for vertex in self.candidate_set
        ):
            raise PydanticCustomError(
                "graph.candidate_source",
                "candidate must use the ordered source vertex axis",
            )
        if self.decision == "MAXIMAL":
            if self.blocking_edge is not None or self.addable_vertex is not None:
                raise PydanticCustomError(
                    "graph.a_maximal_result_must_not_carry_a_rejection_witn",
                    "a maximal result must not carry a rejection witness",
                )
            return self
        if self.decision == "NOT_INDEPENDENT":
            if self.blocking_edge is None or self.addable_vertex is not None:
                raise PydanticCustomError(
                    "graph.non_independent_result_requires_exactly_one_blocking",
                    "a non-independent result requires exactly one blocking edge",
                )
            u, v = self.blocking_edge
            if u < 0 or v < 0 or u >= v or v >= self.graph.vertex_count:
                raise PydanticCustomError(
                    "graph.blocking_edge_must_be_a_canonical_pair_u_v",
                    "blocking_edge must be a canonical pair u < v",
                )
            return self
        if self.blocking_edge is not None or self.addable_vertex is None:
            raise PydanticCustomError(
                "graph.independent_non_maximal_result_requires_exactly_one",
                "an independent non-maximal result requires exactly one addable vertex",
            )
        if not 0 <= self.addable_vertex < self.graph.vertex_count:
            raise PydanticCustomError(
                "graph.addable_vertex_must_be_nonnegative",
                "addable_vertex must use the source vertex axis",
            )
        return self


# ---------------------------------------------------------------------------
# Edge coloring
# ---------------------------------------------------------------------------


class EdgeColoringAssignment(StrictModel):
    """Canonical source-bound edge-coloring value.

    One simple undirected graph, one palette size, and one color per edge:
    ``coloring[i]`` is the color of ``graph.edges[i]`` in ``0..colors-1``
    (graph.edges order is authoritative).  Returned by
    ``graph.edge_coloring.k_decide`` for colorable graphs and accepted
    unchanged by ``graph.edge_coloring.check``, which decides properness;
    structural validity only, so improper candidates are representable.
    """

    graph: EdgeColoringGraph
    colors: StrictInt = Field(ge=1, le=MAX_COLORING_COLORS)
    coloring: tuple[StrictInt, ...] = Field(
        max_length=MAX_EDGE_COLORING_EDGES,
        description=(
            "Edge colors aligned to graph.edges: coloring[i] is the color of "
            "graph.edges[i] in 0..colors-1 (graph.edges order is authoritative)."
        ),
    )

    @model_validator(mode="after")
    def require_bounded_assignment(self) -> Self:
        _require_coloring_sequence(self.graph, self.coloring, self.colors)
        return self


def _require_negative_shape(result: EdgeKColorabilityResult) -> None:
    """A non-colorability claim carries no positive witness."""

    if result.coloring is not None:
        raise PydanticCustomError(
            "graph.a_non_colorable_result_must_not_carry_a_coloring",
            "a non-colorable result must not carry a coloring",
        )
    if not result.graph.edges:
        raise PydanticCustomError(
            "graph.empty_edge_colorable_but_result_claims_colorable",
            "empty graph is k-edge-colorable but result claims not colorable",
        )


def _require_positive_witness(result: EdgeKColorabilityResult) -> None:
    """A colorable claim must carry a proper source-bound witness."""

    if result.coloring is None:
        raise PydanticCustomError(
            "graph.a_colorable_result_must_carry_a_coloring_witness",
            "a colorable result must carry a coloring witness",
        )
    if result.coloring.graph != result.graph or result.coloring.colors != result.colors:
        raise PydanticCustomError(
            "graph.witness_must_bind_the_result_s_own_graph_and_pal",
            "witness must bind the result's own graph and palette",
        )


class EdgeKColorabilityRequest(StrictModel):
    """Decide whether a simple graph admits a proper ``k``-edge-coloring."""

    graph: EdgeColoringGraphInput
    colors: StrictInt = Field(ge=1, le=MAX_COLORING_COLORS)
    solver_conflicts: StrictInt = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
        description=(
            "Request-visible SAT work budget: the exact solver is cut off "
            "after this many conflict clauses; exhaustion is an operational "
            "timeout and establishes no coloring decision."
        ),
    )


class EdgeKColorabilityResult(StrictModel):
    """Whether a proper ``k``-edge-coloring exists, with one coloring witness."""

    graph: SimpleUndirectedGraph
    colors: StrictInt = Field(ge=1, le=MAX_COLORING_COLORS)
    solver_conflicts: StrictInt = Field(
        default=DEFAULT_SOLVER_CONFLICT_BUDGET,
        ge=1,
        le=MAX_SOLVER_CONFLICT_BUDGET,
    )
    status: Literal["DECIDED"] = "DECIDED"
    colorable: bool
    coloring: EdgeColoringAssignment | None = None
    edge_count: StrictInt = Field(ge=0, le=MAX_EDGE_COLORING_EDGES)

    @classmethod
    def _from_kernel(
        cls,
        *,
        graph: SimpleUndirectedGraph,
        colors: int,
        solver_conflicts: int,
        coloring: tuple[int, ...] | None,
    ) -> Self:
        """Construct a result already established by the owner-local kernel."""

        return cls.model_construct(
            graph=graph,
            colors=colors,
            solver_conflicts=solver_conflicts,
            status="DECIDED",
            colorable=coloring is not None,
            coloring=EdgeColoringAssignment(
                graph=graph, colors=colors, coloring=coloring
            )
            if coloring is not None
            else None,
            edge_count=len(graph.edges),
        )

    @model_validator(mode="after")
    def require_witness_consistency(self) -> Self:
        if self.edge_count != len(self.graph.edges):
            raise PydanticCustomError(
                "graph.edge_count_must_equal_the_number_of_graph_edges",
                "edge_count must equal the number of graph edges",
            )
        if self.colorable:
            _require_positive_witness(self)
        else:
            _require_negative_shape(self)
        return self


class _EdgeColoringAssignmentInput(EdgeColoringAssignment):
    graph: EdgeColoringGraphInput


EdgeColoringAssignmentInput = Annotated[
    EdgeColoringAssignment,
    GraphValueInputEncoding(EdgeColoringAssignment, _EdgeColoringAssignmentInput),
]


class EdgeColoringCheckRequest(StrictModel):
    """Validate one source-bound edge-to-color assignment as a proper coloring."""

    assignment: EdgeColoringAssignmentInput


class EdgeColoringCheckResult(StrictModel):
    """Whether the submitted edge coloring is proper, with a replayable conflict pair."""

    assignment: EdgeColoringAssignment
    proper: bool
    blocking_edge: tuple[str, str] | None = None
    conflicting_edge: tuple[str, str] | None = None

    @classmethod
    def _from_kernel(
        cls,
        *,
        assignment: EdgeColoringAssignment,
        proper: bool,
        blocking_edge: tuple[str, str] | None,
        conflicting_edge: tuple[str, str] | None,
    ) -> Self:
        return cls.model_construct(
            assignment=assignment,
            proper=proper,
            blocking_edge=blocking_edge,
            conflicting_edge=conflicting_edge,
        )

    @model_validator(mode="after")
    def require_blocking_edge_consistency(self) -> Self:
        if self.proper:
            if self.blocking_edge is not None or self.conflicting_edge is not None:
                raise PydanticCustomError(
                    "graph.a_proper_coloring_must_not_carry_a_blocking_edge",
                    "a proper coloring must not carry a blocking edge",
                )
            return self
        if self.blocking_edge is None or self.conflicting_edge is None:
            raise PydanticCustomError(
                "graph.an_improper_coloring_must_carry_a_conflicting_ed",
                "an improper coloring must carry a conflicting edge pair",
            )
        return self


class EdgeColorList(StrictModel):
    """Allowed colors for one canonical graph edge."""

    edge: tuple[str, str] = Field(
        description="One canonical graph edge with lexicographic endpoint order."
    )
    colors: tuple[OpaqueLabel, ...] = Field(
        default=(),
        description="Allowed colors for this edge; empty lists are feasible "
        "only when the edge needs no color, i.e. never, so they force "
        "infeasibility rather than malformation.",
    )

    @model_validator(mode="after")
    def require_unique_list_colors(self) -> Self:
        if len(set(self.colors)) != len(self.colors):
            raise PydanticCustomError(
                "graph.list_edge_coloring.list_colors_not_unique",
                "every edge list must hold distinct colors",
            )
        if self.edge[0] >= self.edge[1]:
            raise PydanticCustomError(
                "graph.list_edge_coloring.list_edge_order",
                "list edges must use lexicographic endpoint order",
            )
        return self


class ColorCapacity(StrictModel):
    """Upper capacity for one palette color."""

    color: OpaqueLabel
    capacity: StrictInt = Field(
        ge=0,
        description="Maximum edges carrying this color; zero forbids the color.",
    )


ListEdgeColoringStatus = Literal["FEASIBLE", "INFEASIBLE", "UNKNOWN"]


class ListCapacityEdgeColoringRequest(StrictModel):
    """Prescribed-list edge coloring with per-color capacities.

    Every graph edge needs exactly one list entry and every palette color
    exactly one capacity entry; capacities clamp to the edge count without
    changing feasibility. An edge with an empty list is well-formed but
    unsatisfiable.
    """

    graph: SimpleUndirectedGraphInput
    palette: tuple[OpaqueLabel, ...] = Field(
        description="Finite color palette with unique nonempty labels."
    )
    lists: tuple[EdgeColorList, ...] = Field(
        description="One allowed-color list per graph edge."
    )
    capacities: tuple[ColorCapacity, ...] = Field(
        description="One upper capacity per palette color."
    )

    @model_validator(mode="after")
    def require_total_binding(self) -> Self:
        if len(set(self.palette)) != len(self.palette) or any(
            not color for color in self.palette
        ):
            raise PydanticCustomError(
                "graph.list_edge_coloring.palette_not_unique",
                "the palette must hold unique nonempty colors",
            )
        palette_set = set(self.palette)
        graph_edges = {tuple(sorted(edge)) for edge in self.graph.edges}
        list_edges = [tuple(entry.edge) for entry in self.lists]
        if len(set(list_edges)) != len(list_edges):
            raise PydanticCustomError(
                "graph.list_edge_coloring.list_identity",
                "edge lists must use distinct graph edges",
            )
        if set(list_edges) != graph_edges:
            raise PydanticCustomError(
                "graph.list_edge_coloring.list_coverage",
                "edge lists must cover exactly the graph edges",
            )
        capacity_colors = [entry.color for entry in self.capacities]
        if len(set(capacity_colors)) != len(capacity_colors):
            raise PydanticCustomError(
                "graph.list_edge_coloring.capacity_identity",
                "capacities must use distinct colors",
            )
        if set(capacity_colors) != palette_set:
            raise PydanticCustomError(
                "graph.list_edge_coloring.capacity_coverage",
                "capacities must cover exactly the palette",
            )
        for entry in self.lists:
            outside = set(entry.colors) - palette_set
            if outside:
                raise PydanticCustomError(
                    "graph.list_edge_coloring.list_color_outside_palette",
                    "every list color must belong to the palette",
                )
        return self


class ListCapacityEdgeColoringResult(StrictModel):
    """Feasibility and assignment for list/capacity edge coloring.

    ``assignment`` parallels ``graph.edges`` and is present exactly for
    FEASIBLE outcomes. INFEASIBLE is claimed only after exhaustive search;
    UNKNOWN records a node-limit stop without a mathematical conclusion.
    """

    graph: SimpleUndirectedGraph
    palette: tuple[str, ...]
    lists: tuple[EdgeColorList, ...]
    capacities: tuple[ColorCapacity, ...]
    status: ListEdgeColoringStatus
    assignment: tuple[OpaqueLabel, ...] | None = None

    @model_validator(mode="after")
    def require_coherent_outcome(self) -> Self:
        if (self.status == "FEASIBLE") != (self.assignment is not None):
            raise PydanticCustomError(
                "graph.list_edge_coloring.assignment_binding",
                "an assignment is present exactly for feasible outcomes",
            )
        if self.assignment is not None:
            if len(self.assignment) != len(self.graph.edges):
                raise PydanticCustomError(
                    "graph.list_edge_coloring.assignment_length",
                    "the assignment must parallel the graph edges",
                )
            palette = set(self.palette)
            if any(color not in palette for color in self.assignment):
                raise PydanticCustomError(
                    "graph.list_edge_coloring.assignment_palette",
                    "assigned colors must belong to the palette",
                )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        graph: SimpleUndirectedGraph,
        palette: tuple[str, ...],
        lists: tuple[EdgeColorList, ...],
        capacities: tuple[ColorCapacity, ...],
        status: ListEdgeColoringStatus,
        assignment: tuple[OpaqueLabel, ...] | None = None,
    ) -> Self:
        """Construct an outcome established by the owner-local kernel."""

        return cls.model_construct(
            graph=graph,
            palette=palette,
            lists=lists,
            capacities=capacities,
            status=status,
            assignment=assignment,
        )
