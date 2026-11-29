"""Typed wire contracts for submodular optimization operations."""

from __future__ import annotations

from typing import Self

from pydantic import Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel

# The checks run the local characterizations: monotonicity scans n*2^n
# covering relations and submodularity C(n,2)*2^n local pairs, both with
# early exit.  A ground set of size 16 keeps the complete table at 65,536
# entries and the worst-case full scan at about 8M exact pair checks.
#
# Scan work also scales with coefficient height: every inequality subtracts
# and compares exact Fractions.  The two check requests therefore bound each
# value to 128 numerator/denominator digits, keeping every one of the ~8M
# comparisons on small big-ints so the documented seconds-scale envelope
# holds.  This is scan-specific admission: the shared entry type stays at
# the canonical ceiling so the single-lookup evaluator can return any exact
# representable value.
MAX_GROUND_SET = 16
MAX_SUBMODULAR_SCAN_VALUE_DIGITS = 128


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable validation error owned by submodular-opt contracts."""

    return PydanticCustomError(f"submodular_opt.{reason}", message)


def _require_source_subset(
    subset: tuple[int, ...], ground_set_size: int, field: str = "subset"
) -> None:
    """Require a canonical subset of a retained finite ground set."""

    if any(type(element) is not int for element in subset):
        raise _validation_error(
            f"{field}_element_type", f"{field} elements must be integers"
        )
    if len(subset) != len(set(subset)):
        raise _validation_error(
            f"{field}_elements_not_unique", f"{field} elements must be unique"
        )
    if any(not 0 <= elem < ground_set_size for elem in subset):
        raise _validation_error(
            f"{field}_element_out_of_range",
            f"{field} elements must be in 0..ground_set_size-1",
        )


def _subset_mask(subset: tuple[int, ...]) -> int:
    return sum(1 << element for element in subset)


class SetFunctionEntry(StrictModel):
    """One set-function value: f(S) for a subset S of the ground set."""

    subset: tuple[int, ...] = Field(
        default=(),
        description=(
            "A subset of {0, ..., ground_set_size - 1}, with no repeated elements. "
            "Element order is irrelevant; [] denotes the empty subset."
        ),
    )
    value: CanonicalRational


class SetFunction(StrictModel):
    """A rational-valued function on every subset of {0, ..., n - 1}.

    Its complete table has exactly 2^n entries, covering every subset exactly
    once, including the empty subset. Table rows and subset elements may appear
    in any order; reordered elements still denote the same subset.
    """

    ground_set_size: int = Field(
        ge=0,
        le=MAX_GROUND_SET,
        description=(
            "Size n of the ground set {0, ..., n - 1}. The table must contain "
            "exactly 2^n entries; n=0 requires one entry for the empty subset."
        ),
    )
    entries: tuple[SetFunctionEntry, ...] = Field(
        min_length=1,
        max_length=1 << MAX_GROUND_SET,
        description=(
            "Exactly 2^ground_set_size entries, one for every subset of the ground "
            "set, including []. Each subset must appear exactly once, regardless "
            "of its element order. Rows may appear in any order."
        ),
        examples=[
            [
                {"subset": [], "value": {"num": "0", "den": "1"}},
                {"subset": [0], "value": {"num": "1", "den": "1"}},
            ]
        ],
    )

    @model_validator(mode="after")
    def require_complete_table(self) -> Self:
        # Keep after-model validation: nested existing native values must still
        # recheck the table invariant, including model_copy-authored claims.
        try:
            self._require_complete_entries()
        except PydanticCustomError as error:
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [{"type": error, "loc": ("entries",), "input": self.entries}],
            ) from error
        return self

    def _require_complete_entries(self) -> dict[int, int]:
        entries = self.entries
        ground_set_size = self.ground_set_size
        if (
            type(ground_set_size) is not int
            or not 0 <= ground_set_size <= MAX_GROUND_SET
        ):
            raise _validation_error(
                "ground_set_size_out_of_range",
                "ground set size must be within the admitted range",
            )
        expected = 1 << ground_set_size
        if len(entries) != expected:
            raise _validation_error(
                "table_entry_count_mismatch",
                f"expected {expected} entries for ground_set_size={ground_set_size}, "
                f"received {len(entries)}; include exactly one value for every subset",
            )
        seen: dict[int, int] = {}
        duplicate: tuple[int, int] | None = None
        for index, entry in enumerate(entries):
            if not isinstance(entry, SetFunctionEntry):
                raise _validation_error(
                    "table_entry_type", f"entries[{index}] must be a set-function entry"
                )
            if any(type(element) is not int for element in entry.subset):
                raise _validation_error(
                    "subset_element_type",
                    f"entries[{index}].subset elements must be integers",
                )
            if len(entry.subset) != len(set(entry.subset)):
                raise _validation_error(
                    "subset_elements_not_unique",
                    f"entries[{index}].subset elements must be unique",
                )
            if any(not 0 <= elem < ground_set_size for elem in entry.subset):
                raise _validation_error(
                    "subset_element_out_of_range",
                    f"entries[{index}].subset elements must be in 0..ground_set_size-1",
                )
            mask = _subset_mask(entry.subset)
            if mask in seen:
                if duplicate is None:
                    duplicate = (seen[mask], index)
            else:
                seen[mask] = index
        if duplicate is not None:
            # A duplicate in a correctly sized table guarantees a missing subset.
            # Report one bounded concrete correction, without guessing its value.
            missing_mask = next(mask for mask in range(expected) if mask not in seen)
            missing = [
                elem for elem in range(ground_set_size) if missing_mask & (1 << elem)
            ]
            first, repeated = duplicate
            raise _validation_error(
                "table_subsets_not_unique",
                f"entries[{repeated}] repeats the subset in entries[{first}]; "
                f"supply a value for missing subset {missing} instead of a duplicate. "
                "Every subset must appear exactly once",
            )

        return seen

    def _validated_entry_value(self, index: int) -> CanonicalRational:
        value = self.entries[index].value
        try:
            if (
                not isinstance(value, CanonicalRational)
                or type(value.num) is not int
                or type(value.den) is not int
            ):
                raise ValueError("expected a canonical rational")
            return CanonicalRational.model_validate(value)
        except ValueError as error:
            raise _validation_error(
                "table_entry_value",
                f"entries[{index}].value must be a canonical rational",
            ) from error

    def _values_at_masks(self, masks: tuple[int, ...]) -> tuple[CanonicalRational, ...]:
        missing = set(masks)
        values: dict[int, CanonicalRational] = {}
        for index, entry in enumerate(self.entries):
            mask = _subset_mask(entry.subset)
            if mask in missing:
                values[mask] = self._validated_entry_value(index)
                missing.remove(mask)
                if not missing:
                    return tuple(values[mask] for mask in masks)
        raise _validation_error(
            "table_subset_missing", "source table is missing a queried subset"
        )


class SetFunctionEvalRequest(StrictModel):
    """Evaluate a set function at a given subset."""

    function: SetFunction
    subset: tuple[int, ...] = Field(default=())

    @model_validator(mode="after")
    def require_valid_subset(self) -> Self:
        _require_source_subset(self.subset, self.function.ground_set_size)
        return self


class SetFunctionEvalResult(StrictModel):
    """Exact canonical value of ``f(S)`` bound to its source and query."""

    function: SetFunction
    subset: tuple[int, ...] = Field(default=())
    value: CanonicalRational

    @model_validator(mode="after")
    def bind_subset_to_source(self) -> Self:
        _require_source_subset(self.subset, self.function.ground_set_size)
        (expected,) = self.function._values_at_masks((_subset_mask(self.subset),))
        if self.value != expected:
            raise _validation_error(
                "lookup_value_mismatch", "result must equal the source table value"
            )
        return self


class MonotonicityViolation(StrictModel):
    """One source-bound covering inequality that fails monotonicity."""

    subset: tuple[int, ...] = Field(default=())
    added_element: int = Field(ge=0, le=MAX_GROUND_SET - 1)
    lower_value: CanonicalRational
    upper_value: CanonicalRational


class MonotonicityCheckRequest(StrictModel):
    """Check if a set function is monotone non-decreasing."""

    function: SetFunction


class SubmodularityViolation(StrictModel):
    """One source-bound local submodular inequality that fails."""

    subset: tuple[int, ...] = Field(default=())
    first_element: int = Field(ge=0, le=MAX_GROUND_SET - 1)
    second_element: int = Field(ge=0, le=MAX_GROUND_SET - 1)
    left_sum: CanonicalRational
    right_sum: CanonicalRational


class MonotonicityCheckResult(StrictModel):
    """Whether the function is monotone non-decreasing."""

    function: SetFunction
    is_monotone: bool
    violation: MonotonicityViolation | None = None

    @model_validator(mode="after")
    def bind_violation_to_source(self) -> Self:
        witness = self.violation
        if self.is_monotone != (witness is None):
            raise _validation_error(
                "monotonicity_decision_mismatch",
                "a monotonicity violation is required exactly when the decision is false",
            )
        if witness is None:
            return self
        _require_source_subset(witness.subset, self.function.ground_set_size)
        added = witness.added_element
        if not 0 <= added < self.function.ground_set_size or added in witness.subset:
            raise _validation_error(
                "monotonicity_witness_out_of_range",
                "the added element must be a new element of the source ground set",
            )
        mask = _subset_mask(witness.subset)
        lower, upper = self.function._values_at_masks((mask, mask | (1 << added)))
        if (lower, upper) != (
            witness.lower_value,
            witness.upper_value,
        ) or lower.as_fraction() <= upper.as_fraction():
            raise _validation_error(
                "monotonicity_witness_value_mismatch",
                "monotonicity witness must be a strict decrease in the source table",
            )
        return self


class SubmodularityCheckRequest(StrictModel):
    """Check if a set function is submodular."""

    function: SetFunction


class SubmodularityCheckResult(StrictModel):
    """Whether the function is submodular."""

    function: SetFunction
    is_submodular: bool
    violation: SubmodularityViolation | None = None

    @model_validator(mode="after")
    def bind_violation_to_source(self) -> Self:
        witness = self.violation
        if self.is_submodular != (witness is None):
            raise _validation_error(
                "submodularity_decision_mismatch",
                "a submodularity violation is required exactly when the decision is false",
            )
        if witness is None:
            return self
        _require_source_subset(witness.subset, self.function.ground_set_size)
        first, second = witness.first_element, witness.second_element
        size = self.function.ground_set_size
        if (
            not 0 <= first < size
            or not 0 <= second < size
            or first == second
            or first in witness.subset
            or second in witness.subset
        ):
            raise _validation_error(
                "submodularity_witness_out_of_range",
                "witness elements must be distinct new elements of the source ground set",
            )
        mask = _subset_mask(witness.subset)
        first_bit, second_bit = 1 << first, 1 << second
        base, left, right, union = self.function._values_at_masks(
            (mask, mask | first_bit, mask | second_bit, mask | first_bit | second_bit)
        )
        left_sum = left.as_fraction() + right.as_fraction()
        right_sum = base.as_fraction() + union.as_fraction()
        if (
            left_sum >= right_sum
            or left_sum != witness.left_sum.as_fraction()
            or right_sum != witness.right_sum.as_fraction()
        ):
            raise _validation_error(
                "submodularity_witness_value_mismatch",
                "submodularity witness must be a strict violation in the source table",
            )
        return self


__all__ = [
    "MonotonicityCheckRequest",
    "MonotonicityCheckResult",
    "MonotonicityViolation",
    "SetFunction",
    "SetFunctionEntry",
    "SetFunctionEvalRequest",
    "SetFunctionEvalResult",
    "SubmodularityCheckRequest",
    "SubmodularityCheckResult",
    "SubmodularityViolation",
]
