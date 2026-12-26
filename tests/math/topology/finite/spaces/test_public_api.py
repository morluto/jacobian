"""Required public API for jacobian.math.topology.finite.spaces."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.topology.finite import spaces as finite_topology_spaces


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteTopologicalMap",
        "FiniteTopologicalSpace",
        "FiniteTopologicalSubset",
        "boundary",
        "closure",
        "continuous_check",
        "from_preorder",
        "interior",
        "kolmogorov_quotient",
        "minimal_neighbourhoods",
        "specialization_preorder",
        "verify_boundary",
        "verify_closure",
        "verify_continuity",
        "verify_interior",
        "verify_kolmogorov_quotient",
    )
    assert_public_exports(finite_topology_spaces, expected)
