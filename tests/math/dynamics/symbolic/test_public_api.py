"""Required public API for jacobian.math.dynamics.symbolic."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.dynamics import symbolic as symbolic_dynamics


def test_required_public_api_symbols() -> None:
    expected = (
        "AdjacencyShift",
        "BlockPresentation",
        "ForbiddenBlockShift",
        "LabeledTransition",
        "adjacency_shift",
        "adjacency_shift_from_presentation",
        "artin_mazur_zeta",
        "block_language",
        "finite_type_presentation",
        "higher_block_presentation",
        "normalize_forbidden_blocks",
        "periodic_point_profile",
        "verify_block_presentation",
    )
    assert_public_exports(symbolic_dynamics, expected)
