"""Required public API for jacobian.math.topology.finite.open_sets."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.topology.finite import open_sets as finite_topology


def test_required_public_api_symbols() -> None:
    expected = (
        "BeatPointAnalysis",
        "BeatPointWitness",
        "ContinuityAnalysis",
        "FiniteTopology",
        "PointMap",
        "beat_points",
        "closure",
        "connected_components",
        "continuity",
        "interior",
        "is_continuous",
        "is_t0",
        "minimal_open_neighborhoods",
        "specialization_preorder",
        "verify_topology",
    )
    assert_public_exports(finite_topology, expected)
