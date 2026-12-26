"""Required public API for jacobian.math.probability."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math import probability
from jacobian.math.probability import operations as probability_operations


def test_required_public_api_symbols() -> None:
    expected = (
        "AllTerminalReliabilityResult",
        "AsymmetricLocalLemmaInequality",
        "AsymmetricLocalLemmaWitness",
        "AsymmetricLocalLemmaWitnessCheckResult",
        "CompoundPoissonCumulantResult",
        "CompoundPoissonCumulantSource",
        "FiniteJointTable",
        "GraphConnectionProbabilityResult",
        "GraphReliabilityEdgeProbability",
        "GraphReliabilitySource",
        "GraphReliabilityState",
        "MutualInformationLogRepresentation",
        "MutualInformationResult",
        "MutualInformationTerm",
        "all_terminal_reliability",
        "check_asymmetric_local_lemma_witness",
        "compound_poisson_cumulant_prefix",
        "compute_graph_connection_probability",
        "condition",
        "convolution",
        "convolution_peak",
        "convolution_power",
        "event_probability",
        "gaussian_polynomial_moment",
        "mutual_information",
        "pushforward",
        "raw_moment",
        "verify_graph_connection_probability",
    )
    assert_public_exports(probability, expected)


def test_required_operations_module_exports() -> None:
    """Native operations.py __all__ publishes the finite-distribution kernels."""
    expected = (
        "compound_poisson_cumulant_prefix",
        "condition",
        "convolution",
        "convolution_peak",
        "convolution_power",
        "event_probability",
        "gaussian_polynomial_moment",
        "pushforward",
        "raw_moment",
    )
    assert_public_exports(probability_operations, expected)
    assert probability_operations.convolution_peak is probability.convolution_peak
    assert probability_operations.convolution_power is probability.convolution_power
