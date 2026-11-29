"""Provider-independent values for finite simple undirected graphs."""

from __future__ import annotations

import unicodedata
from typing import Annotated, Literal, Self

from pydantic import (
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel

GraphCompositionOperation = Literal[
    "DISJOINT_UNION",
    "JOIN",
    "COMPLEMENT",
    "LEXICOGRAPHIC_PRODUCT",
]

MAX_GRAPH_LABEL_BYTES = 64
MAX_GRAPH_COLOR_BYTES = 64
MAX_SIMPLE_GRAPH_VERTICES = 256
MAX_SIMPLE_GRAPH_EDGES = (
    MAX_SIMPLE_GRAPH_VERTICES * (MAX_SIMPLE_GRAPH_VERTICES - 1) // 2
)
# Encoding envelope is independent of each consumer's computational admission.
# Hypergraph incidence graphs need |V|+|E| vertices and one graph edge per
# incidence (at most 36,000).
MAX_ENCODED_SIMPLE_GRAPH_VERTICES = 12_256
MAX_ENCODED_SIMPLE_GRAPH_EDGES = max(MAX_SIMPLE_GRAPH_EDGES, 36_000)
# Indexed values also carry line graphs. Computational admission belongs to
# each consumer, not to the producer-independent value's encoding envelope.
MAX_INDEXED_SIMPLE_GRAPH_VERTICES = 1024
MAX_INDEXED_SIMPLE_GRAPH_EDGES = 65_536

GraphVertexLabel = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_GRAPH_LABEL_BYTES),
]
GraphColor = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=MAX_GRAPH_COLOR_BYTES),
]


def _require_canonical_text(value: str, *, kind: str, max_bytes: int) -> None:
    if not value:
        raise PydanticCustomError(
            "graph.kind_empty_if_unicodedata_normalized_nfc_value",
            f"{kind} must not be empty",
        )
    if not unicodedata.is_normalized("NFC", value):
        raise PydanticCustomError(
            "graph.kind_use_unicode_nfc_if_len_value", f"{kind} must use Unicode NFC"
        )
    _require_unicode_scalar_text(value, kind=kind)
    encoded = value.encode("utf-8")
    if len(encoded) > max_bytes:
        raise PydanticCustomError(
            "graph.kind_use_at_most_max_bytes_utf",
            f"{kind} must use at most {max_bytes} UTF-8 bytes",
        )


def _require_unicode_scalar_text(value: str, *, kind: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PydanticCustomError(
            "graph.kind_must_be_valid_unicode_scalar_text",
            f"{kind} must contain only valid Unicode scalar values",
        ) from exc


class SimpleUndirectedGraph(StrictModel):
    """Immutable canonical value for a finite simple undirected graph."""

    vertices: tuple[str, ...] = Field(
        max_length=MAX_ENCODED_SIMPLE_GRAPH_VERTICES,
        description=(
            "Unique Unicode NFC vertex labels containing valid Unicode scalar "
            "values. Vertex list order is preserved and need not be sorted."
        ),
    )
    edges: tuple[tuple[str, str], ...] = Field(
        max_length=MAX_ENCODED_SIMPLE_GRAPH_EDGES,
        description=(
            "Unique pairs of distinct declared vertices. Each pair must have "
            "left < right in lexicographic label order (Unicode code points, "
            "not positions in vertices). For vertices ['x', 'r'], the edge is "
            "['r', 'x']. Edge list order is preserved and need not be sorted."
        ),
    )

    @model_validator(mode="after")
    def require_canonical_simple_graph(self) -> Self:
        for vertex in self.vertices:
            _require_unicode_scalar_text(vertex, kind="graph vertex")
        if any(
            not unicodedata.is_normalized("NFC", vertex) for vertex in self.vertices
        ):
            raise PydanticCustomError(
                "graph.graph_vertices_must_use_unicode_nfc",
                "graph vertices must use Unicode NFC",
            )
        if len(set(self.vertices)) != len(self.vertices):
            raise PydanticCustomError(
                "graph.graph_vertices_must_be_unique", "graph vertices must be unique"
            )
        vertex_set = set(self.vertices)
        if any(
            left >= right or left not in vertex_set or right not in vertex_set
            for left, right in self.edges
        ):
            raise PydanticCustomError(
                "graph.edges_must_contain_two_declared_vertices_in_orde",
                "edges must contain two distinct declared vertices with left < right "
                "in lexicographic label order (Unicode code points, not positions "
                "in vertices); orient each pair by label, e.g. ['r', 'x']",
            )
        if len(set(self.edges)) != len(self.edges):
            raise PydanticCustomError(
                "graph.graph_edges_must_be_unique", "graph edges must be unique"
            )
        return self


class LoopedSimpleGraph(StrictModel):
    """Finite looped simple graph with an explicit vertex axis.

    ``edges`` contains only off-diagonal edges and is oriented by label;
    ``loops`` lists the vertices with diagonal adjacency bit one.  The vertex
    order is preserved as the matrix axis used by binary graph constructions.
    """

    vertices: tuple[str, ...] = Field(
        max_length=MAX_ENCODED_SIMPLE_GRAPH_VERTICES,
        description="Unique nonempty Unicode NFC labels of at most 64 UTF-8 bytes; axis order is preserved.",
    )
    edges: tuple[tuple[str, str], ...] = Field(
        max_length=MAX_ENCODED_SIMPLE_GRAPH_EDGES,
        description="Unique off-diagonal pairs of declared vertices, oriented left < right by label; list order is preserved.",
    )
    loops: tuple[str, ...] = Field(
        max_length=MAX_ENCODED_SIMPLE_GRAPH_VERTICES,
        description="Unique declared vertex labels with diagonal entry one; labels obey the vertex canonical-label rules.",
    )

    @model_validator(mode="after")
    def require_canonical_looped_graph(self) -> Self:
        for vertex in self.vertices:
            _require_canonical_text(
                vertex, kind="graph vertex labels", max_bytes=MAX_GRAPH_LABEL_BYTES
            )
        if len(set(self.vertices)) != len(self.vertices):
            raise PydanticCustomError(
                "graph.graph_vertices_must_be_unique", "graph vertices must be unique"
            )
        vertex_set = set(self.vertices)
        if any(
            left >= right or left not in vertex_set or right not in vertex_set
            for left, right in self.edges
        ) or len(set(self.edges)) != len(self.edges):
            raise PydanticCustomError(
                "graph.looped_edges_invalid",
                "edges must be unique pairs of distinct declared vertices with left < right",
            )
        if any(vertex not in vertex_set for vertex in self.loops) or len(
            set(self.loops)
        ) != len(self.loops):
            raise PydanticCustomError(
                "graph.looped_vertices_invalid",
                "loops must list unique declared vertices",
            )
        return self


class IndexedSimpleUndirectedGraph(StrictModel):
    """A finite simple undirected graph on the integer axis ``0..n-1``.

    Edges are canonical ordered pairs ``(left, right)`` with
    ``left < right``, matching ``SimpleUndirectedGraph``, so serialized
    equality identifies mathematically identical graphs.  The null graph
    (``vertex_count=0`` with no edges) is a valid canonical value;
    operations admitting only nonempty graphs enforce that envelope in
    their own request validators.
    """

    vertex_count: int = Field(ge=0, le=MAX_INDEXED_SIMPLE_GRAPH_VERTICES)
    edges: tuple[tuple[int, int], ...] = Field(
        max_length=MAX_INDEXED_SIMPLE_GRAPH_EDGES
    )

    @model_validator(mode="after")
    def require_simple_indexed_graph(self) -> Self:
        seen: set[tuple[int, int]] = set()
        for left, right in self.edges:
            if not (0 <= left < self.vertex_count and 0 <= right < self.vertex_count):
                raise PydanticCustomError(
                    "graph.edge_vertices_must_be_in_0_vertex_count_1",
                    "edge vertices must be in 0..vertex_count-1",
                )
            if left == right:
                raise PydanticCustomError(
                    "graph.a_simple_graph_cannot_contain_self_loops",
                    "a simple graph cannot contain self-loops",
                )
            if left > right:
                raise PydanticCustomError(
                    "graph.indexed_edges_must_be_canonical_pairs_with_left",
                    "indexed edges must be canonical pairs with left < right",
                )
            if (left, right) in seen:
                raise PydanticCustomError(
                    "graph.a_simple_graph_cannot_contain_duplicate_edges",
                    "a simple graph cannot contain duplicate edges",
                )
            seen.add((left, right))
        return self


class IndexedSimpleUndirectedGraphConversion(StrictModel):
    """A labelled graph and its source-order integer indexing.

    ``label_to_index`` contains exactly one pair for each source vertex, in
    ``source_graph.vertices`` order.  ``indexed_graph`` is the same graph on
    the integer axis ``0..n-1``; only the representation changes.
    """

    source_graph: SimpleUndirectedGraph
    indexed_graph: IndexedSimpleUndirectedGraph
    label_to_index: tuple[tuple[str, StrictInt], ...] = Field(
        max_length=MAX_INDEXED_SIMPLE_GRAPH_VERTICES,
        description=(
            "One (label, index) pair per source vertex, in source vertex order; "
            "indices are exactly 0..vertex_count-1."
        ),
    )

    @field_validator("source_graph", mode="before")
    @classmethod
    def require_canonical_source_graph(cls, value: object) -> object:
        if not isinstance(value, SimpleUndirectedGraph):
            return value
        try:
            return SimpleUndirectedGraph.model_validate(
                {"vertices": value.vertices, "edges": value.edges}, strict=True
            )
        except (AttributeError, TypeError, ValidationError) as exc:
            raise PydanticCustomError(
                "graph.indexing_map_source_must_be_canonical",
                "source_graph must be a canonical SimpleUndirectedGraph",
            ) from exc

    @field_validator("indexed_graph", mode="before")
    @classmethod
    def require_canonical_indexed_graph(cls, value: object) -> object:
        if not isinstance(value, IndexedSimpleUndirectedGraph):
            return value
        try:
            return IndexedSimpleUndirectedGraph.model_validate(
                {"vertex_count": value.vertex_count, "edges": value.edges}, strict=True
            )
        except (AttributeError, TypeError, ValidationError) as exc:
            raise PydanticCustomError(
                "graph.indexing_map_indexed_graph_must_be_canonical",
                "indexed_graph must be a canonical IndexedSimpleUndirectedGraph",
            ) from exc

    @model_validator(mode="after")
    def require_source_order_indexing(self) -> Self:
        labels = tuple(label for label, _ in self.label_to_index)
        indices = tuple(index for _, index in self.label_to_index)
        if len(labels) != len(self.source_graph.vertices):
            raise PydanticCustomError(
                "graph.indexing_map_must_cover_source_vertices",
                "label_to_index must contain one entry per source vertex",
            )
        if len(set(labels)) != len(labels):
            raise PydanticCustomError(
                "graph.indexing_map_labels_must_be_unique",
                "label_to_index labels must be unique",
            )
        if len(set(indices)) != len(indices):
            raise PydanticCustomError(
                "graph.indexing_map_indices_must_be_unique",
                "label_to_index indices must be unique",
            )
        if any(not 0 <= index < len(labels) for index in indices):
            raise PydanticCustomError(
                "graph.indexing_map_indices_must_be_in_range",
                "label_to_index indices must be in 0..vertex_count-1",
            )
        if labels != self.source_graph.vertices or indices != tuple(range(len(labels))):
            raise PydanticCustomError(
                "graph.indexing_map_must_follow_source_vertex_order",
                "label_to_index must assign indices in source vertex order",
            )
        if self.indexed_graph.vertex_count != len(labels):
            raise PydanticCustomError(
                "graph.indexed_graph_must_match_source_vertex_count",
                "indexed_graph must have one vertex per source vertex",
            )

        index_by_label = dict(self.label_to_index)
        expected_edges = tuple(
            (
                min(index_by_label[left], index_by_label[right]),
                max(index_by_label[left], index_by_label[right]),
            )
            for left, right in self.source_graph.edges
        )
        if self.indexed_graph.edges != expected_edges:
            raise PydanticCustomError(
                "graph.indexed_edges_must_be_exact_source_image",
                "indexed_graph edges must be exactly the source edges under label_to_index",
            )
        return self


class ColoredUndirectedGraph(StrictModel):
    """One materialized finite simple graph with optional total colorings.

    ``vertex_colors[i]`` colors ``graph.vertices[i]`` and ``edge_colors[i]``
    colors ``graph.edges[i]``.  An empty color tuple means that the
    corresponding objects are uncolored; otherwise it must cover the complete
    authoritative axis of the domain-owned ``SimpleUndirectedGraph``.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "A materialized canonical `SimpleUndirectedGraph` plus optional "
                "total colorings. Each color tuple is either empty (uncolored) "
                "or is aligned with the graph's authoritative vertex or edge "
                "axis."
            )
        }
    )

    graph: SimpleUndirectedGraph = Field(
        description=(
            "The domain-owned canonical simple undirected graph. Each vertex "
            "label is preserved exactly, must use Unicode NFC, and may contain "
            "at most 64 UTF-8 bytes."
        ),
    )
    vertex_colors: tuple[GraphColor, ...] = Field(
        default=(),
        description=(
            "Either empty for an uncolored vertex set or one color per vertex, "
            "aligned with `graph.vertices`. Color names are preserved exactly; "
            "each name must use Unicode NFC and at most 64 UTF-8 bytes (the "
            "schema `maxLength` counts characters, not UTF-8 bytes)."
        ),
    )
    edge_colors: tuple[GraphColor, ...] = Field(
        default=(),
        description=(
            "Either empty for an uncolored edge set or one color per edge, "
            "aligned with `graph.edges`. Color names are preserved exactly; "
            "each name must use Unicode NFC and at most 64 UTF-8 bytes (the "
            "schema `maxLength` counts characters, not UTF-8 bytes)."
        ),
    )

    @model_validator(mode="after")
    def require_canonical_colored_graph(self) -> Self:
        for vertex in self.graph.vertices:
            _require_canonical_text(
                vertex,
                kind="graph vertex labels",
                max_bytes=MAX_GRAPH_LABEL_BYTES,
            )

        if self.vertex_colors and len(self.vertex_colors) != len(self.graph.vertices):
            raise PydanticCustomError(
                "graph.vertex_colors_empty_align_one_color_with",
                "vertex_colors must be empty or align one color with every vertex",
            )
        if self.edge_colors and len(self.edge_colors) != len(self.graph.edges):
            raise PydanticCustomError(
                "graph.edge_colors_empty_align_one_color_with",
                "edge_colors must be empty or align one color with every edge",
            )
        for color in (*self.vertex_colors, *self.edge_colors):
            _require_canonical_text(
                color,
                kind="graph colors",
                max_bytes=MAX_GRAPH_COLOR_BYTES,
            )
        return self


__all__ = [
    "MAX_ENCODED_SIMPLE_GRAPH_EDGES",
    "MAX_ENCODED_SIMPLE_GRAPH_VERTICES",
    "MAX_GRAPH_COLOR_BYTES",
    "MAX_GRAPH_LABEL_BYTES",
    "MAX_INDEXED_SIMPLE_GRAPH_EDGES",
    "MAX_INDEXED_SIMPLE_GRAPH_VERTICES",
    "MAX_SIMPLE_GRAPH_EDGES",
    "MAX_SIMPLE_GRAPH_VERTICES",
    "ColoredUndirectedGraph",
    "GraphColor",
    "GraphCompositionOperation",
    "GraphVertexLabel",
    "IndexedSimpleUndirectedGraph",
    "IndexedSimpleUndirectedGraphConversion",
    "LoopedSimpleGraph",
    "SimpleUndirectedGraph",
]
