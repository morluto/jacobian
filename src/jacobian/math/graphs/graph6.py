"""Canonical small-order graph6 decoding."""

from __future__ import annotations

from hashlib import sha256
from typing import Literal, Self

from pydantic import Field, StrictInt, StrictStr, model_validator

from jacobian._digest import Sha256Digest
from jacobian._models import StrictModel
from jacobian.canonical import canonicalize_json


class Graph6Edge(StrictModel):
    first: StrictInt = Field(ge=0, le=62)
    second: StrictInt = Field(ge=0, le=62)

    @model_validator(mode="after")
    def require_canonical_endpoints(self) -> Self:
        if self.first >= self.second:
            raise ValueError("graph6 edge endpoints must be strictly increasing")
        return self


class Graph6DecodeValue(StrictModel):
    graph6: StrictStr = Field(min_length=1, max_length=352)
    order: StrictInt = Field(ge=0, le=62)
    edges: tuple[Graph6Edge, ...] = Field(max_length=1891)
    degrees: tuple[StrictInt, ...] = Field(max_length=62)
    graph_digest: Sha256Digest
    format: Literal["GRAPH6_SMALL_ORDER"] = "GRAPH6_SMALL_ORDER"
    bit_order: Literal["COLUMN_MAJOR_UPPER_TRIANGLE"] = "COLUMN_MAJOR_UPPER_TRIANGLE"

    @model_validator(mode="after")
    def bind_dimensions(self) -> Self:
        if len(self.degrees) != self.order:
            raise ValueError("graph6 degree sequence must match graph order")
        pairs = tuple((edge.first, edge.second) for edge in self.edges)
        if pairs != tuple(sorted(pairs)) or len(pairs) != len(set(pairs)):
            raise ValueError("graph6 edges must be unique and sorted")
        if any(edge.second >= self.order for edge in self.edges):
            raise ValueError("graph6 edge endpoint exceeds graph order")
        expected = [0] * self.order
        for edge in self.edges:
            expected[edge.first] += 1
            expected[edge.second] += 1
        if tuple(expected) != self.degrees:
            raise ValueError("graph6 degree sequence does not match edges")
        return self


def decode_graph6(encoded: str) -> Graph6DecodeValue:
    header_length = 10 if encoded.startswith(">>graph6<<") else 0
    length = len(encoded) - header_length
    if not length or encoded[header_length] in {":", "&"}:
        raise ValueError("only standard graph6 is supported")
    order = ord(encoded[header_length]) - 63
    if not 0 <= order <= 62:
        raise ValueError("graph6 payload is malformed or uses an extended header")
    bit_count = order * (order - 1) // 2
    expected_length = 1 + (bit_count + 5) // 6
    # Check the global small-order ceiling before copying or scanning a native string.
    if length > 1 + (62 * 61 // 2 + 5) // 6:
        raise ValueError("graph6 payload length does not match its order header")
    value = encoded[header_length:]
    if any(not 63 <= ord(character) <= 126 for character in value):
        raise ValueError("graph6 payload is malformed or uses an extended header")
    if length != expected_length:
        raise ValueError("graph6 payload length does not match its order header")
    padding_mask = (1 << (-bit_count % 6)) - 1
    if (ord(value[-1]) - 63) & padding_mask:
        raise ValueError("unused graph6 padding bits must be zero")

    from jacobian.math.graphs import _networkx

    graph = _networkx.graph_from_graph6(value)
    edges = tuple(
        Graph6Edge(first=first, second=second)
        for first, second in sorted(
            (min(left, right), max(left, right)) for left, right in graph.edges
        )
    )
    degrees = tuple(int(graph.degree(vertex)) for vertex in range(order))
    digest_payload = {
        "order": order,
        "edges": [[edge.first, edge.second] for edge in edges],
    }
    return Graph6DecodeValue(
        graph6=value,
        order=order,
        edges=edges,
        degrees=degrees,
        graph_digest="sha256:" + sha256(canonicalize_json(digest_payload)).hexdigest(),
    )


__all__ = ["Graph6DecodeValue", "Graph6Edge", "decode_graph6"]
