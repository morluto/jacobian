"""Required public API for jacobian.math.universal_algebra."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math import universal_algebra


def test_required_public_api_symbols() -> None:
    expected = (
        "ApplicationTerm",
        "FiniteAlgebra",
        "FiniteAlgebraCarrierMap",
        "FiniteAlgebraHomomorphism",
        "FlatTerm",
        "MagmaEquation",
        "OperationSymbol",
        "Term",
        "VariableTerm",
        "congruence_check",
        "countermodel_find",
        "equation_profile",
        "evaluate_term",
        "generated_subalgebra",
        "homomorphism_profile",
        "implication_countermodel_check",
        "quotient",
        "verify_congruence",
        "verify_equation_profile",
        "verify_evaluate",
        "verify_generated_subalgebra",
    )
    assert_public_exports(universal_algebra, expected)
