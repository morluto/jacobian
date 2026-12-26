"""Required public API for jacobian.math.probability.stochastic_processes."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.probability import (
    stochastic_processes as finite_stochastic_processes,
)


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteProbabilitySpace",
        "FiniteRandomVariable",
        "FiniteSigmaAlgebra",
        "conditional_expectation",
        "doob_martingale",
        "filtration_natural",
        "poisson_binomial",
        "sigma_algebra_from_observation",
        "sigma_algebra_join",
        "verify_doob_martingale",
        "verify_filtration",
        "verify_poisson_binomial",
    )
    assert_public_exports(finite_stochastic_processes, expected)
