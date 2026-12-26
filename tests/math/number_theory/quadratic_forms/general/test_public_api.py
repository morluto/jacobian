"""Required public API for ``jacobian.math.number_theory.quadratic_forms.general``."""

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.number_theory.quadratic_forms import general as quadratic_forms


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteBoxProfileResult",
        "FiniteGaussSumResult",
        "QuadraticCrossTerm",
        "QuadraticFormDirectSumResult",
        "QuadraticFormRestrictionResult",
        "RationalCoordinateVector",
        "RationalQuadraticForm",
        "ThetaSeriesPrefixResult",
        "bilinear_pairing",
        "coefficient_matrix",
        "coefficient_matrix_entries",
        "evaluate_rational_quadratic_form",
        "finite_box_value_profile",
        "finite_quadratic_gauss_sum",
        "quadratic_form_direct_sum",
        "quadratic_form_restrict_coordinates",
        "require_coefficient_matrix_budget",
        "theta_series_prefix",
    )
    assert_public_exports(quadratic_forms, expected)
