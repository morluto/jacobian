"""Provider-independent exact combinatorics values and functions."""

from importlib import import_module
from typing import TYPE_CHECKING

# Importing a solver submodule should not initialize unrelated recurrence
# models and polynomial operations inside its wall-clock allowance.
if TYPE_CHECKING:
    from jacobian.math.combinatorics._partition_models import (
        IncreasingPartsObstruction,
        NonpositivePartObstruction,
        PartitionCheckResult,
        PartitionFound,
        PartitionRejected,
    )
    from jacobian.math.combinatorics.exact_cover import (
        ExactCoverItemMultiplicity,
        ExactCoverRow,
        ExactCoverSearchStatus,
        GeneralizedExactCoverInstance,
        GeneralizedExactCoverResult,
        MinimumExactCoverStatus,
        MinimumGeneralizedExactCoverResult,
        find_generalized_exact_cover,
        minimum_generalized_exact_cover,
        verify_generalized_exact_cover,
    )
    from jacobian.math.combinatorics.operations import (
        bell_number,
        bernoulli_number,
        binomial,
        catalan_number,
        central_binomial,
        compositions,
        derangement_number,
        double_factorial,
        evaluate_linear_recurrence,
        evaluate_polynomial_coefficient_recurrence,
        factorial,
        fibonacci_number,
        integer_partitions,
        lucas_number,
        motzkin_number,
        multinomial,
        partition_number,
        permutations,
        progression_hypergraph,
        rational_generating_function_coefficients,
        stirling_first,
        stirling_second,
        verify_rational_generating_function_coefficients,
    )
    from jacobian.math.combinatorics.partition_check import check_integer_partition
    from jacobian.math.combinatorics.recurrence_tables import (
        IndexedRecurrenceResidual,
        PolynomialCoefficientRecurrenceTableResult,
        recurrence_table_residuals,
    )

__all__ = [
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
]

_OWNER_MODULES = {
    "ExactCoverItemMultiplicity": "exact_cover",
    "ExactCoverRow": "exact_cover",
    "ExactCoverSearchStatus": "exact_cover",
    "GeneralizedExactCoverInstance": "exact_cover",
    "GeneralizedExactCoverResult": "exact_cover",
    "IncreasingPartsObstruction": "_partition_models",
    "IndexedRecurrenceResidual": "recurrence_tables",
    "MinimumExactCoverStatus": "exact_cover",
    "MinimumGeneralizedExactCoverResult": "exact_cover",
    "NonpositivePartObstruction": "_partition_models",
    "PartitionCheckResult": "_partition_models",
    "PartitionFound": "_partition_models",
    "PartitionRejected": "_partition_models",
    "PolynomialCoefficientRecurrenceTableResult": "recurrence_tables",
    "check_integer_partition": "partition_check",
    "find_generalized_exact_cover": "exact_cover",
    "minimum_generalized_exact_cover": "exact_cover",
    "recurrence_table_residuals": "recurrence_tables",
    "verify_generalized_exact_cover": "exact_cover",
}


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    owner = _OWNER_MODULES.get(name, "operations")
    value = getattr(import_module(f"{__name__}.{owner}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
