"""Typed contracts for complete monochromatic uniform-subhypergraph profiles."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import comb
from typing import Annotated, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._models import StrictModel
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    MAX_EDGES,
    MAX_VERTICES,
    FiniteHypergraph,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs.colorings import (
    IndexedHyperedgeColoring,
)

from ._support import color_supports

ColorIndex = Annotated[int, Field(ge=0, lt=MAX_EDGES, strict=True)]
SourceEdgeWitness = Annotated[
    tuple[Annotated[str, Field(max_length=64)], ...],
    Field(max_length=MAX_EDGES),
]


class MonochromaticCompleteSubhypergraphRequest(StrictModel):
    """Request all complete monochromatic target subsets of one source."""

    coloring: IndexedHyperedgeColoring
    source_uniformity: StrictInt = Field(ge=1, le=MAX_VERTICES)
    target_uniformity: StrictInt = Field(ge=1, le=MAX_VERTICES)


class MonochromaticCompleteSubhypergraphProfile(StrictModel):
    """The complete target profile and source-edge witnesses.

    ``hypergraph.edges`` and ``candidate_colors`` are aligned in target-edge
    order.  Each row in ``source_edge_witnesses`` lists the source IDs for the
    target's ``binom(target_uniformity, source_uniformity)`` source subsets in
    lexicographic subset order.  The producer establishes the complete
    monochromatic predicate; this model checks axes and source references.
    """

    coloring: IndexedHyperedgeColoring
    source_uniformity: StrictInt = Field(ge=1, le=MAX_VERTICES)
    target_uniformity: StrictInt = Field(ge=1, le=MAX_VERTICES)
    hypergraph: FiniteHypergraph
    candidate_colors: tuple[ColorIndex, ...] = Field(max_length=MAX_EDGES)
    source_edge_witnesses: tuple[SourceEdgeWitness, ...] = Field(max_length=MAX_EDGES)

    @model_validator(mode="after")
    def require_source_bound_axes(self) -> Self:
        source = self.coloring.hypergraph
        if self.target_uniformity < self.source_uniformity:
            raise ValueError("target uniformity must be at least source uniformity")
        if self.target_uniformity > len(source.vertices):
            raise ValueError("target uniformity cannot exceed the source vertex count")
        if self.hypergraph.vertices != source.vertices:
            raise ValueError("profile must retain the source vertex axis")
        edges = self.hypergraph.edges
        if (
            not len(self.candidate_colors)
            == len(self.source_edge_witnesses)
            == len(edges)
        ):
            raise ValueError(
                "candidate colors and source-edge witnesses must align with target edges"
            )
        source_edges = {members: edge_id for edge_id, members in source.edges}
        if len(source_edges) != len(source.edges) or any(
            len(members) != self.source_uniformity for members in source_edges
        ):
            raise ValueError("source must be a simple uniform hypergraph")
        colors = {row.edge_id: row.color_index for row in self.coloring.assignments}
        if self.target_uniformity == self.source_uniformity and len(edges) != len(
            source.edges
        ):
            raise ValueError("equal uniformities must retain every source edge")
        seen_members: set[frozenset[str]] = set()
        required_witness_size = comb(self.target_uniformity, self.source_uniformity)
        for (_, members), color, witness in zip(
            edges, self.candidate_colors, self.source_edge_witnesses, strict=True
        ):
            if len(members) != self.target_uniformity:
                raise ValueError("profile edges must have the target uniformity")
            member_set = frozenset(members)
            if member_set in seen_members:
                raise ValueError("profile target vertex sets must occur once")
            seen_members.add(member_set)
            if color >= self.coloring.color_count:
                raise ValueError("candidate color must belong to the source palette")
            if len(witness) != required_witness_size:
                raise ValueError("witnesses must cover every source subset")
            for subset, edge_id in zip(
                combinations(members, self.source_uniformity), witness, strict=True
            ):
                if source_edges.get(subset) != edge_id or colors[edge_id] != color:
                    raise ValueError(
                        "witnesses must bind each target subset to a source edge of the claimed color"
                    )
        self._require_exact_color_cardinalities(source_edges, colors)
        return self

    def _require_exact_color_cardinalities(
        self, source_edges: dict[tuple[str, ...], str], colors: dict[str, int]
    ) -> None:
        if self.target_uniformity == self.source_uniformity:
            return
        actual = Counter(self.candidate_colors)
        supports = color_supports(
            (colors[edge_id], members) for members, edge_id in source_edges.items()
        )
        for color, support in supports.items():
            expected = support.target_count(
                self.source_uniformity, self.target_uniformity
            )
            if expected is not None and actual[color] != expected:
                raise ValueError("target count must match the complete color support")


__all__ = [
    "ColorIndex",
    "MonochromaticCompleteSubhypergraphProfile",
    "MonochromaticCompleteSubhypergraphRequest",
    "SourceEdgeWitness",
]
