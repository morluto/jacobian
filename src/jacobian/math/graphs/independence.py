"""Provider-independent values for bounded independence-number search."""

from __future__ import annotations

from time import monotonic
from typing import Literal, Self, get_args

from pydantic import Field, StrictInt, model_validator

from jacobian._execution import (
    current_request_execution,
    execution_deadline,
    lease_operation_phases,
    request_execution,
    require_execution_deadline,
)
from jacobian._models import StrictModel
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs._independence_checks import _check_optimality, _Optimality
from jacobian.math.graphs._input import SimpleUndirectedGraphInput
from jacobian.math.graphs.values import SimpleUndirectedGraph

IndependenceSearchStatus = Literal["EXACT", "UNKNOWN"]
_ExactTermination = Literal["OPTIMUM_ESTABLISHED", "SPECIAL_CASE"]
_IncompleteTermination = Literal[
    "WALL_TIME",
    "SOLVER_UNKNOWN",
    "SOLVER_UNSAT",
]
IndependenceTermination = Literal[_ExactTermination, _IncompleteTermination]


class IndependenceNumberBudget(StrictModel):
    """Explicit public limits for one bounded independence-number search."""

    wall_seconds: StrictInt = Field(default=5, ge=1, le=120)
    max_order: StrictInt = Field(default=128, ge=0, le=128)


class IndependenceNumberRequest(StrictModel):
    """One finite simple graph and its operation-owned search budget."""

    graph: SimpleUndirectedGraphInput
    resource_budget: IndependenceNumberBudget = Field(
        default_factory=IndependenceNumberBudget
    )


def _require_admitted_request(
    graph: SimpleUndirectedGraph,
    resource_budget: IndependenceNumberBudget,
) -> None:
    """Admit the mathematical graph order for one bounded kernel call."""

    order = len(graph.vertices)
    if order > resource_budget.max_order:
        raise OperationDomainValidationError(
            location=("resource_budget", "max_order"),
            code="graph.independence_number.max_order_budget",
            message="graph order exceeds the declared max_order budget",
        )
    if order > 128:
        raise OperationDomainValidationError(
            location=("graph",),
            code="graph.independence_number.order_bound",
            message="independence-number search supports order at most 128",
        )


class IndependenceNumberResult(StrictModel):
    """Exact optimum or bounded incumbent and bounds for one supplied graph.

    Retains the canonical source graph and checks structural source binding:
    every witness identifier belongs to the source, no source edge has both
    endpoints in the witness, the incumbent equals the witness cardinality,
    and the reported order matches the source. Producing solvers establish
    optimality. Use `verify_independence_number` to check an authored optimum
    against the source graph.
    Operational ``UNKNOWN`` stays distinct from a mathematical optimum. An
    incomplete outcome reports the graph order as its independently safe
    upper bound, so no unauthenticated incumbent gap survives validation.
    """

    graph: SimpleUndirectedGraph
    status: IndependenceSearchStatus
    order: StrictInt = Field(ge=0, le=128)
    optimum_value: StrictInt | None = Field(default=None, ge=0, le=128)
    incumbent_value: StrictInt = Field(ge=0, le=128)
    lower_bound: StrictInt = Field(ge=0, le=128)
    upper_bound: StrictInt = Field(ge=0, le=128)
    witness_vertices: tuple[str, ...] = Field(max_length=128)
    termination_reason: IndependenceTermination
    detail: str = Field(min_length=1, max_length=1024)
    convention: Literal["MAXIMUM_EDGE_FREE_VERTEX_SUBSET"] = (
        "MAXIMUM_EDGE_FREE_VERTEX_SUBSET"
    )

    @classmethod
    def _from_optimum(
        cls,
        *,
        graph: SimpleUndirectedGraph,
        witness_vertices: tuple[str, ...],
        termination_reason: _ExactTermination,
        detail: str,
    ) -> Self:
        """Project the trusted kernel's established optimum."""

        optimum = len(witness_vertices)
        return cls.model_construct(
            graph=graph,
            status="EXACT",
            order=len(graph.vertices),
            optimum_value=optimum,
            incumbent_value=optimum,
            lower_bound=optimum,
            upper_bound=optimum,
            witness_vertices=witness_vertices,
            termination_reason=termination_reason,
            detail=detail,
        )

    @classmethod
    def _from_incumbent(
        cls,
        *,
        graph: SimpleUndirectedGraph,
        incumbent_vertices: tuple[str, ...],
        termination_reason: _IncompleteTermination,
        detail: str,
    ) -> Self:
        """Project an incomplete search with its independently safe bounds."""

        order = len(graph.vertices)
        incumbent_value = len(incumbent_vertices)
        return cls.model_construct(
            graph=graph,
            status="UNKNOWN",
            order=order,
            optimum_value=None,
            incumbent_value=incumbent_value,
            lower_bound=incumbent_value,
            upper_bound=order,
            witness_vertices=incumbent_vertices,
            termination_reason=termination_reason,
            detail=detail,
        )

    def _require_result_shape(self) -> None:
        if self.order != len(self.graph.vertices):
            raise ValueError("reported order must match the retained source graph")
        vertices = set(self.graph.vertices)
        if any(vertex not in vertices for vertex in self.witness_vertices):
            raise ValueError("every witness vertex must belong to the source graph")
        witness = set(self.witness_vertices)
        if any(
            left in witness and right in witness for left, right in self.graph.edges
        ):
            raise ValueError("witness must not contain both endpoints of a source edge")
        if self.witness_vertices != tuple(sorted(self.witness_vertices)) or len(
            witness
        ) != len(self.witness_vertices):
            raise ValueError("witness vertices must be unique and canonically sorted")
        if self.incumbent_value != len(self.witness_vertices):
            raise ValueError("witness cardinality must match the incumbent")
        if self.lower_bound != self.incumbent_value:
            raise ValueError("a maximum-search incumbent is the lower bound")
        if not self.lower_bound <= self.upper_bound <= self.order:
            raise ValueError("independence-number bounds must lie inside graph order")
        if self.status == "EXACT":
            if self.termination_reason not in get_args(_ExactTermination):
                raise ValueError("exact result requires an exact termination reason")
            if (
                self.optimum_value is None
                or self.optimum_value != self.incumbent_value
                or self.optimum_value != self.upper_bound
            ):
                raise ValueError("exact result must bind one coincident optimum")
        else:
            if self.termination_reason not in get_args(_IncompleteTermination):
                raise ValueError(
                    "incomplete result requires an incomplete termination reason"
                )
            if self.optimum_value is not None:
                raise ValueError("incomplete search cannot claim an optimum")
            if self.upper_bound != self.order:
                raise ValueError(
                    "an incomplete result must report the graph order as its "
                    "independently safe upper bound"
                )

    @model_validator(mode="after")
    def bind_result(self) -> Self:
        self._require_result_shape()
        return self


def _compute_independence_number(
    request: IndependenceNumberRequest,
) -> IndependenceNumberResult:
    """Run the wire-request adapter retained for the catalog and MCP path."""

    return independence_number(request.graph, resource_budget=request.resource_budget)


def independence_number(
    graph: SimpleUndirectedGraph,
    *,
    resource_budget: IndependenceNumberBudget | None = None,
) -> IndependenceNumberResult:
    """Return the bounded independence-number outcome of ``graph``.

    Native callers supply the canonical graph value directly.  The public
    default execution envelope is the same order-128, five-second envelope
    advertised by the catalog; MCP-specific request parsing and transport
    headroom checks remain in the private wire adapter.
    """

    if not isinstance(graph, SimpleUndirectedGraph):
        raise TypeError("independence_number expects a SimpleUndirectedGraph")
    resource_budget = resource_budget or IndependenceNumberBudget()
    _require_admitted_request(graph, resource_budget)

    from jacobian.math.graphs import _independence_z3

    return _independence_z3.solve_independence_number_values(graph, resource_budget)


def verify_independence_number(
    claim: IndependenceNumberResult,
    *,
    resource_budget: IndependenceNumberBudget | None = None,
) -> bool:
    """Check an optimum claim, escalating unresolved components to exact feasibility."""
    if current_request_execution() is None:
        with request_execution(monotonic()):
            return verify_independence_number(claim, resource_budget=resource_budget)

    budget = resource_budget or IndependenceNumberBudget()
    deadline = execution_deadline(budget.wall_seconds)
    try:
        claim._require_result_shape()
    except ValueError:
        require_execution_deadline(deadline)
        return False
    if claim.status != "EXACT" or claim.optimum_value is None:
        require_execution_deadline(deadline)
        return False
    _require_admitted_request(claim.graph, budget)
    evidence = _check_optimality(claim.graph, claim.witness_vertices)
    require_execution_deadline(deadline)
    if evidence is not _Optimality.UNRESOLVED:
        return evidence is _Optimality.ESTABLISHED

    from jacobian.math.graphs._independence_z3 import (
        _verification_stdout_limit,
        _verify_upper_bound,
    )

    stdout_limit = _verification_stdout_limit(claim.graph)
    work_limit = min(16_000_000, 4_000_000 * budget.wall_seconds)
    lease = lease_operation_phases(
        budget.wall_seconds,
        admitted_response_bytes=stdout_limit,
        validation_work=work_limit,
    )
    return _verify_upper_bound(
        claim.graph,
        claim.optimum_value,
        lease=lease,
        wall_seconds=budget.wall_seconds,
        stdout_limit=stdout_limit,
        work_limit=work_limit,
    )


__all__ = [
    "IndependenceNumberResult",
    "IndependenceSearchStatus",
    "IndependenceTermination",
    "independence_number",
    "verify_independence_number",
]
