"""Required public API for jacobian.math.dynamics.arithmetic."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.dynamics import arithmetic as arithmetic_dynamics


def test_required_public_api_symbols() -> None:
    expected = (
        "FunctionalGraph",
        "OrbitComputation",
        "RepeatEvidence",
        "critical_points",
        "cycle_multiplier",
        "dynatomic_polynomial",
        "finite_field_functional_graph",
        "fixed_point_equation",
        "iterate_polynomial",
        "orbit_prefix",
        "polynomial_coefficients",
        "polynomial_from_coefficients",
        "validate_cycle",
        "verify_critical_points",
        "verify_cycle_multiplier",
        "verify_dynatomic_polynomial",
        "verify_finite_field_map",
        "verify_map_iterate",
        "verify_orbit_prefix",
    )
    assert_public_exports(arithmetic_dynamics, expected)
