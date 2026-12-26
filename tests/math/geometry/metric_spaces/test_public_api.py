"""Required public API for jacobian.math.geometry.metric_spaces."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.geometry import metric_spaces as finite_metric_spaces


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteMetricSpace",
        "ball",
        "gromov_hyperbolicity",
        "metric_profile",
        "verify_ball",
        "verify_gromov_hyperbolicity",
        "verify_metric_profile",
    )
    assert_public_exports(finite_metric_spaces, expected)
