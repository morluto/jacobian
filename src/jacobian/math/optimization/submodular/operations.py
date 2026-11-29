"""Domain-owned submodular optimization operations."""

from __future__ import annotations

from fractions import Fraction

from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian._execution import request_checkpoint
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.optimization.submodular._models import (
    MAX_SUBMODULAR_SCAN_VALUE_DIGITS,
    MonotonicityCheckResult,
    MonotonicityViolation,
    SetFunction,
    SetFunctionEvalResult,
    SubmodularityCheckResult,
    SubmodularityViolation,
    _require_source_subset,
    _subset_mask,
)


def _subset_label(mask: int, size: int) -> tuple[int, ...]:
    return tuple(index for index in range(size) if mask & (1 << index))


def _admit_table(function: SetFunction) -> dict[int, int]:
    try:
        return function._require_complete_entries()
    except PydanticCustomError as error:
        raise OperationDomainValidationError(
            location=("function", "entries"), code=error.type, message=error.message()
        ) from error


def _scan_table(function: SetFunction) -> tuple[Fraction, ...]:
    order = _admit_table(function)
    table: list[Fraction] = []
    for mask in range(len(order)):
        value = _admit_value(function, order[mask])
        try:
            require_bounded_rational(
                value,
                max_digits=MAX_SUBMODULAR_SCAN_VALUE_DIGITS,
                label="set-function scan value",
            )
        except ValueError as error:
            raise OperationDomainValidationError(
                location=("function", "entries"),
                code="submodular_opt.scan_value_height_exceeded",
                message=str(error),
            ) from error
        table.append(value.as_fraction())
    return tuple(table)


def _admit_value(function: SetFunction, index: int) -> CanonicalRational:
    try:
        return function._validated_entry_value(index)
    except PydanticCustomError as error:
        raise OperationDomainValidationError(
            location=("function", "entries", index, "value"),
            code=error.type,
            message=error.message(),
        ) from error


def evaluate_set_function(
    function: SetFunction,
    subset: tuple[int, ...],
) -> SetFunctionEvalResult:
    """Evaluate f(S) by table lookup."""
    try:
        _require_source_subset(subset, function.ground_set_size)
    except PydanticCustomError as error:
        raise OperationDomainValidationError(
            location=("subset",), code=error.type, message=error.message()
        ) from error
    index = _admit_table(function)[_subset_mask(subset)]
    return SetFunctionEvalResult.model_construct(
        function=function, subset=subset, value=_admit_value(function, index)
    )


def check_monotonicity(function: SetFunction) -> MonotonicityCheckResult:
    """Check if a set function is monotone non-decreasing.

    f is monotone iff every covering relation preserves order: for each S
    and each i not in S, f(S) <= f(S | {i}).  This is O(n * 2^n) covering
    checks; violating any one covering relation violates some comparable
    pair, so the local scan is exact.
    """
    table = _scan_table(function)
    size = function.ground_set_size

    for mask in range(1 << size):
        if mask % 256 == 0:
            request_checkpoint("during set-function scan")
        value_mask = table[mask]
        for index in range(size):
            bit = 1 << index
            if mask & bit:
                continue
            supersets_value = table[mask | bit]
            if value_mask > supersets_value:
                return MonotonicityCheckResult.model_construct(
                    function=function,
                    is_monotone=False,
                    violation=MonotonicityViolation(
                        subset=_subset_label(mask, size),
                        added_element=index,
                        lower_value=CanonicalRational.from_fraction(value_mask),
                        upper_value=CanonicalRational.from_fraction(supersets_value),
                    ),
                )
    return MonotonicityCheckResult.model_construct(function=function, is_monotone=True)


def check_submodularity(function: SetFunction) -> SubmodularityCheckResult:
    """Check if a set function is submodular.

    Exact local characterization: f is submodular iff for every S and every
    two distinct i, j outside S,

        f(S | {i}) + f(S | {j}) >= f(S) + f(S | {i, j}).

    This needs C(n,2) checks per subset instead of the O(4^n) all-pairs
    scan, and it is complete: any violated inequality anywhere in 2^N has a
    violated local instance (take S minimal inside the differing part).
    """
    table = _scan_table(function)
    size = function.ground_set_size

    full_mask = (1 << size) - 1
    complement_pairs = [
        (1 << i, 1 << j) for i in range(size) for j in range(i + 1, size)
    ]
    for mask in range(1 << size):
        if mask % 256 == 0:
            request_checkpoint("during set-function scan")
        base_value = table[mask]
        remaining = full_mask & ~mask
        for bit_i, bit_j in complement_pairs:
            if (bit_i | bit_j) & ~remaining:
                continue
            lhs = table[mask | bit_i] + table[mask | bit_j]
            rhs = base_value + table[mask | bit_i | bit_j]
            if lhs < rhs:
                return SubmodularityCheckResult.model_construct(
                    function=function,
                    is_submodular=False,
                    violation=SubmodularityViolation(
                        subset=_subset_label(mask, size),
                        first_element=bit_i.bit_length() - 1,
                        second_element=bit_j.bit_length() - 1,
                        left_sum=CanonicalRational.from_fraction(lhs),
                        right_sum=CanonicalRational.from_fraction(rhs),
                    ),
                )
    return SubmodularityCheckResult.model_construct(
        function=function, is_submodular=True
    )


def verify_monotonicity(claim: MonotonicityCheckResult) -> bool:
    """Check a retained monotonicity claim against its source function."""

    try:
        return check_monotonicity(claim.function) == claim
    except OperationDomainValidationError:
        return False


def verify_set_function_evaluation(claim: SetFunctionEvalResult) -> bool:
    """Verify a source-bound table lookup claim."""

    try:
        return evaluate_set_function(claim.function, claim.subset).value == claim.value
    except OperationDomainValidationError:
        return False


def verify_submodularity(claim: SubmodularityCheckResult) -> bool:
    """Check a retained submodularity claim against its source function."""

    try:
        return check_submodularity(claim.function) == claim
    except OperationDomainValidationError:
        return False


__all__ = [
    "check_monotonicity",
    "check_submodularity",
    "evaluate_set_function",
    "verify_monotonicity",
    "verify_set_function_evaluation",
    "verify_submodularity",
]
