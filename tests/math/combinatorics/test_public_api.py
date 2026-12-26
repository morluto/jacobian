"""Required public API for jacobian.math.combinatorics."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math import combinatorics


def test_required_public_api_symbols() -> None:
    expected = (
        "ExactCoverItemMultiplicity",
        "ExactCoverRow",
        "ExactCoverSearchStatus",
        "GeneralizedExactCoverInstance",
        "GeneralizedExactCoverResult",
        "IncreasingPartsObstruction",
        "IndexedRecurrenceResidual",
        "MinimumExactCoverStatus",
        "MinimumGeneralizedExactCoverResult",
        "NonpositivePartObstruction",
        "PartitionCheckResult",
        "PartitionFound",
        "PartitionRejected",
        "PolynomialCoefficientRecurrenceTableResult",
        "bell_number",
        "bernoulli_number",
        "binomial",
        "catalan_number",
        "central_binomial",
        "check_integer_partition",
        "compositions",
        "derangement_number",
        "double_factorial",
        "evaluate_linear_recurrence",
        "evaluate_polynomial_coefficient_recurrence",
        "factorial",
        "fibonacci_number",
        "find_generalized_exact_cover",
        "integer_partitions",
        "lucas_number",
        "minimum_generalized_exact_cover",
        "motzkin_number",
        "multinomial",
        "partition_number",
        "permutations",
        "progression_hypergraph",
        "rational_generating_function_coefficients",
        "recurrence_table_residuals",
        "stirling_first",
        "stirling_second",
        "verify_generalized_exact_cover",
        "verify_rational_generating_function_coefficients",
    )
    assert_public_exports(combinatorics, expected)
