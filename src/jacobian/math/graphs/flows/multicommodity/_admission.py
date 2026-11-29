"""Native source and witness admission for multicommodity flow."""

from __future__ import annotations

from pydantic_core import PydanticCustomError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.flows._models import CapacitatedEdge, FlowGraph
from jacobian.math.graphs.flows.multicommodity._models import (
    MAX_COMMODITY_VERTEX_CELLS,
    MAX_MULTICOMMODITY_EDGES,
    MAX_SPARSE_FLOW_ENTRIES,
    CommodityDemand,
    CommodityEdgeFlow,
    MinimumCongestionResult,
    MulticommodityFeasibilityResult,
    MulticommodityFlow,
    NetworkFarkasCertificate,
    _require_canonical_commodities,
    _require_canonical_network,
)


def _require_source_shape(
    network: FlowGraph, commodities: tuple[CommodityDemand, ...]
) -> None:
    if (
        type(network) is not FlowGraph
        or type(network.vertex_count) is not int
        or not 2 <= network.vertex_count <= 64
        or type(network.edges) is not tuple
        or len(network.edges) > MAX_MULTICOMMODITY_EDGES
        or type(commodities) is not tuple
        or not 1 <= len(commodities) <= MAX_COMMODITY_VERTEX_CELLS
        or any(type(edge) is not CapacitatedEdge for edge in network.edges)
        or any(type(item) is not CommodityDemand for item in commodities)
    ):
        raise ValueError("invalid canonical flow source")


def _require_flow_shape(flow: MulticommodityFlow) -> None:
    if type(flow) is not MulticommodityFlow:
        raise ValueError("invalid tensor carrier")
    _require_source_shape(flow.network, flow.commodities)
    if (
        type(flow.entries) is not tuple
        or len(flow.entries) > MAX_SPARSE_FLOW_ENTRIES
        or any(type(item) is not CommodityEdgeFlow for item in flow.entries)
    ):
        raise ValueError("invalid canonical flow entries")


def admit_decomposition_flow(flow: object) -> MulticommodityFlow:
    if not isinstance(flow, MulticommodityFlow):
        raise OperationDomainValidationError(
            location=("flow",),
            code="graph.multicommodity_decomposition_requires_canonical_flow",
            message="flow must be a canonical MulticommodityFlow value",
        )
    try:
        _require_flow_shape(flow)
        return MulticommodityFlow.model_validate(
            flow.model_dump(mode="python"), strict=True
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise OperationDomainValidationError(
            location=("flow",),
            code="graph.multicommodity_decomposition_invalid_canonical_flow",
            message="flow does not satisfy its canonical network, axis, and scalar contract",
        ) from exc


def decode_solver_claim[T: (MulticommodityFeasibilityResult, MinimumCongestionResult)](
    claim: T, expected_type: type[T]
) -> T:
    """Bound nested axes before decoding the retained source, witness, and exact scalars together."""
    if type(claim) is not expected_type:
        raise ValueError("unexpected multicommodity claim type")
    _require_source_shape(claim.network, claim.commodities)
    if claim.flow is not None:
        _require_flow_shape(claim.flow)
    certificate = claim.certificate
    if certificate is not None and (
        type(certificate) is not NetworkFarkasCertificate
        or type(certificate.node_potentials) is not tuple
        or len(certificate.node_potentials) != len(claim.commodities)
        or type(certificate.edge_prices) is not tuple
        or len(certificate.edge_prices) != len(claim.network.edges)
        or any(
            type(row) is not tuple or len(row) != claim.network.vertex_count
            for row in certificate.node_potentials
        )
    ):
        raise ValueError("invalid Farkas certificate axes")
    decoded = expected_type.model_validate(claim.model_dump(mode="python"), strict=True)
    if decoded.flow is None:
        admit_flow_contract(decoded.network, decoded.commodities)
    return decoded


def admit_flow_contract(
    network: FlowGraph, commodities: tuple[CommodityDemand, ...]
) -> None:
    """Require the canonical contract shared by the solve-side operations."""

    try:
        _require_canonical_network(network)
        _require_canonical_commodities(network, commodities)
    except PydanticCustomError as error:
        raise OperationDomainValidationError(
            location=(), code=error.type, message=str(error)
        ) from error
    if not commodities:
        raise OperationDomainValidationError(
            location=("commodities",),
            code="graph.multicommodity_contract_needs_a_commodity",
            message="a flow contract needs at least one commodity",
        )
