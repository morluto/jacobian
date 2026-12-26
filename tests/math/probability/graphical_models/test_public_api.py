"""Required public API for jacobian.math.probability.graphical_models."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.probability import graphical_models


def test_required_public_api_symbols() -> None:
    expected = (
        "BayesianNetwork",
        "ConditionalProbabilityTable",
        "Factor",
        "bayes_net_joint",
        "construct_bayes_net",
        "d_separation",
        "factor_marginalize",
        "factor_multiply",
        "junction_tree_calibrate",
        "variable_elimination",
        "variable_elimination_trace",
        "verify_d_separation",
    )
    assert_public_exports(graphical_models, expected)
