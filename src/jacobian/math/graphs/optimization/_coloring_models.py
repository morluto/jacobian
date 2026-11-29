"""Contracts for bounded exact graph-coloring exploration."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    Field,
    StrictInt,
    model_validator,
)
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.math.graphs._input import SimpleUndirectedGraphInput
from jacobian.math.graphs.values import GraphVertexLabel as GraphVertex
from jacobian.math.graphs.values import SimpleUndirectedGraph


def _require_chromatic_graph(graph: SimpleUndirectedGraph) -> SimpleUndirectedGraph:
    if len(graph.vertices) > 32:
        raise PydanticCustomError(
            "graph.chromatic_vertex_bound",
            "chromatic-number search supports at most 32 vertices",
        )
    return graph


ChromaticGraph = Annotated[
    SimpleUndirectedGraphInput,
    AfterValidator(_require_chromatic_graph),
]


class ChromaticNumberBudget(StrictModel):
    """Total wall-clock budget for the bounded coloring search."""

    wall_seconds: StrictInt = Field(default=5, ge=1, le=120)


class GraphChromaticNumberRequest(StrictModel):
    """Request one bounded exact chromatic-number exploration."""

    graph: ChromaticGraph
    resource_budget: ChromaticNumberBudget = Field(
        default_factory=ChromaticNumberBudget
    )


class ChromaticSearchStep(StrictModel):
    """One k-colorability decision in the bounded search."""

    colors: StrictInt = Field(ge=1, le=32)
    status: Literal["SATISFIABLE", "UNSATISFIABLE", "UNKNOWN"]


class GraphChromaticNumberOutput(StrictModel):
    """Exact result or bounded non-conclusion with inspectable evidence."""

    status: Literal["EXACT", "UNKNOWN"]
    vertices: tuple[GraphVertex, ...]
    order: StrictInt = Field(ge=0, le=32)
    chromatic_number: StrictInt | None = Field(default=None, ge=0, le=32)
    lower_bound: StrictInt = Field(ge=0, le=32)
    upper_bound: StrictInt = Field(ge=0, le=32)
    coloring: dict[GraphVertex, StrictInt]
    solver_status: Literal["SATISFIABLE", "UNKNOWN", "SPECIAL_CASE"]
    tested: tuple[ChromaticSearchStep, ...] = Field(max_length=32)
    detail: str = Field(min_length=1, max_length=1024)

    @model_validator(mode="after")
    def bind_result_status(self) -> Self:
        if len(set(self.vertices)) != len(self.vertices):
            raise PydanticCustomError(
                "graph.result_vertices_must_be_unique", "result vertices must be unique"
            )
        if self.order != len(self.vertices):
            raise PydanticCustomError(
                "graph.result_order_must_match_the_vertex_list",
                "result order must match the vertex list",
            )
        if not bool(self.order) <= self.lower_bound <= self.upper_bound <= self.order:
            raise PydanticCustomError(
                "graph.chromatic_bounds_must_be_ordered",
                "chromatic bounds must be ordered",
            )
        if set(self.coloring) != set(self.vertices):
            raise PydanticCustomError(
                "graph.coloring_must_assign_every_result_vertex",
                "coloring must assign every result vertex",
            )
        if any(
            color < 0 or color >= self.upper_bound for color in self.coloring.values()
        ):
            raise PydanticCustomError(
                "graph.coloring_values_must_lie_below_the_upper_bound",
                "coloring values must lie below the upper bound",
            )
        if len(set(self.coloring.values())) < self.lower_bound:
            raise PydanticCustomError(
                "graph.coloring_contradicts_lower_bound",
                "a coloring witness cannot use fewer colors than the lower bound",
            )
        self._require_terminal_state()
        return self

    def _require_terminal_state(self) -> None:
        error = PydanticCustomError(
            "graph.chromatic_search_state",
            "chromatic result and search trace must agree on the terminal state",
        )
        if self.status == "EXACT":
            if (
                self.lower_bound != self.chromatic_number
                or self.upper_bound != self.chromatic_number
                or self.solver_status == "UNKNOWN"
            ):
                raise error
            if self.solver_status == "SPECIAL_CASE":
                if self.tested:
                    raise error
                return
            if not self.tested or self.tested[-1].status != "SATISFIABLE":
                raise error
        else:
            if (
                self.chromatic_number is not None
                or self.solver_status != "UNKNOWN"
                or self.order == 0
            ):
                raise error
            if not self.tested:
                return
            if self.tested[-1].status == "SATISFIABLE":
                raise error

        first, last = self.tested[0], self.tested[-1]
        if last.colors + (last.status == "UNSATISFIABLE") != self.lower_bound:
            raise error
        for offset, step in enumerate(self.tested[:-1]):
            if step.status != "UNSATISFIABLE" or step.colors != first.colors + offset:
                raise error
        if last.colors != first.colors + len(self.tested) - 1:
            raise error
