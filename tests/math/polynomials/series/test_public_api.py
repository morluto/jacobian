"""Required public API for jacobian.math.polynomials.series."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.polynomials import series as formal_power_series


def test_required_public_api_symbols() -> None:
    expected = (
        "TruncatedSeries",
        "add",
        "compose",
        "derivative",
        "divide",
        "from_polynomial",
        "identity_check",
        "integral_zero_constant",
        "inverse",
        "multiply",
        "power",
        "reversion",
        "scalar_multiply",
        "subtract",
        "to_polynomial",
        "truncate",
        "verify_divide",
        "verify_inverse",
        "verify_reversion",
    )
    assert_public_exports(formal_power_series, expected)
