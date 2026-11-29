from __future__ import annotations

import tracemalloc
from random import Random

import networkx as nx
import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.graph6 import decode_graph6


@pytest.mark.parametrize("order", range(6))
def test_graph6_decodes_every_small_labeled_graph(order: int) -> None:
    pairs = tuple((left, right) for right in range(order) for left in range(right))
    padding = -len(pairs) % 6
    for mask in range(1 << len(pairs)):
        graph_bits = mask << padding
        encoded = chr(63 + order) + "".join(
            chr(63 + ((graph_bits >> shift) & 63))
            for shift in reversed(range(0, len(pairs) + padding, 6))
        )
        expected = tuple(
            sorted(
                edge
                for index, edge in enumerate(pairs)
                if mask & (1 << (len(pairs) - 1 - index))
            )
        )
        result = decode_graph6(">>graph6<<" + encoded)
        assert result.graph6 == encoded
        assert result.order == order
        assert tuple((edge.first, edge.second) for edge in result.edges) == expected
        if padding and mask == 0:
            for unused in range(1, 1 << padding):
                with pytest.raises(ValueError, match="padding"):
                    decode_graph6(encoded[:-1] + chr(ord(encoded[-1]) + unused))


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (":A", "only standard graph6"),
        ("&A", "only standard graph6"),
        ("~A", "extended header"),
        ("Bw\n", "malformed"),
        ("A@", "padding bits"),
        ("A", "length"),
    ],
)
def test_decode_graph6_rejects_encodings_networkx_would_repair(
    payload: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        decode_graph6(payload)


def test_native_oversized_graph6_is_rejected_before_copying_the_payload() -> None:
    payload = ">>graph6<<A" + "?" * 2_000_000
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="length"):
            decode_graph6(payload)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 256 * 1024


def test_decode_graph6_agrees_with_networkx_for_small_orders() -> None:
    random = Random(1119)
    for order in range(63):
        graph = nx.gnp_random_graph(order, 0.35, seed=random.randrange(10**6))
        payload = nx.to_graph6_bytes(graph, header=False).decode("ascii").rstrip("\n")
        decoded = decode_graph6(payload)
        assert decoded.order == order
        assert [(edge.first, edge.second) for edge in decoded.edges] == sorted(
            (min(left, right), max(left, right)) for left, right in graph.edges
        )
        assert decoded.degrees == tuple(graph.degree(vertex) for vertex in range(order))


def test_graph6_decode_operation_rejects_malformed_payloads() -> None:
    from jacobian.math.graphs._tools import Graph6DecodeRequest, _decode

    for malformed in ("0", "a", ":", "&"):
        request = Graph6DecodeRequest.model_validate({"graph6": malformed})
        with pytest.raises(OperationDomainValidationError) as caught:
            _decode(request)
        (error,) = caught.value.errors()
        assert (error["loc"], error["type"]) == (
            ("graph6",),
            "graph.encoding.graph6.invalid_payload",
        )

    valid = Graph6DecodeRequest.model_validate({"graph6": "Bw"})
    assert _decode(valid).degrees == (2, 2, 2)
