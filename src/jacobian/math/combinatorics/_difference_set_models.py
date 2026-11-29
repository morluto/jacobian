"""Typed contracts for finite difference-set operations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import DecimalIntegerEncoding
from jacobian._models import StrictModel
from jacobian.math.combinatorics._difference_set_extension import (
    MAX_CYCLIC_DIFFERENCE_SET_MODULUS,
    MAX_DIFFERENCE_SET_ADDITIONAL_ELEMENTS,
    MAX_DIFFERENCE_SET_EXTENSION_CANDIDATES,
    _ExtensionSearch,
)

# An ``AdditiveInteger`` canonical string is at most
# ``MAX_ADDITIVE_INTEGER_LENGTH`` characters: a positive value may use every
# character for digits, while a negative value spends one character on the
# leading ``-``. The widest ordered difference ``minuend - subtrahend`` pairs
# the largest accepted positive value with the most-negative accepted value
# (or vice versa), so its magnitude reaches ``(10**L - 1) + (10**(L - 1) - 1)``,
# which carries one extra digit; the negative sign then adds one more
# character. The result bound is therefore the input bound plus two.
MAX_ADDITIVE_INTEGER_LENGTH = 128
MAX_ADDITIVE_DIFFERENCE_INTEGER_LENGTH = MAX_ADDITIVE_INTEGER_LENGTH + 2


def _require_signed_character_bound(value: int, maximum_characters: int) -> int:
    """Retain the historical sign-inclusive character envelope."""
    digit_limit = maximum_characters - int(value < 0)
    if abs(value) >= 10**digit_limit:
        raise PydanticCustomError(
            "combinatorics.integer_bound",
            f"integer exceeds the {maximum_characters}-character bound",
        )
    return value


AdditiveInteger = Annotated[
    int,
    DecimalIntegerEncoding(max_digits=MAX_ADDITIVE_INTEGER_LENGTH),
    AfterValidator(
        partial(
            _require_signed_character_bound,
            maximum_characters=MAX_ADDITIVE_INTEGER_LENGTH,
        )
    ),
    Field(json_schema_extra={"maxLength": MAX_ADDITIVE_INTEGER_LENGTH}),
]
AdditiveDifferenceInteger = Annotated[
    int,
    DecimalIntegerEncoding(max_digits=MAX_ADDITIVE_DIFFERENCE_INTEGER_LENGTH),
    AfterValidator(
        partial(
            _require_signed_character_bound,
            maximum_characters=MAX_ADDITIVE_DIFFERENCE_INTEGER_LENGTH,
        )
    ),
    Field(json_schema_extra={"maxLength": MAX_ADDITIVE_DIFFERENCE_INTEGER_LENGTH}),
]

MAX_SIDON_SET_SIZE = 435
MAX_SIDON_ORDERED_DIFFERENCES = MAX_SIDON_SET_SIZE * (MAX_SIDON_SET_SIZE - 1)


@dataclass(frozen=True, slots=True)
class _IntegerSidonAdmissionPlan:
    """Request-scoped Sidon wires reused by trusted result construction."""

    normalized_elements: tuple[int, ...]
    differences: tuple[tuple[int, int, int], ...]
    is_sidon: bool


def _integer_sidon_profile(elements: tuple[int, ...]) -> _IntegerSidonAdmissionPlan:
    """Traverse one ordered-difference ledger and retain its canonical wires."""

    normalized_elements = elements
    differences: list[tuple[int, int, int]] = []
    seen_differences: set[int] = set()
    for left in elements:
        for right in elements:
            if left == right:
                continue
            difference = left - right
            differences.append((left, right, difference))
            seen_differences.add(difference)
    pair_count = len(differences)
    return _IntegerSidonAdmissionPlan(
        normalized_elements=normalized_elements,
        differences=tuple(differences),
        is_sidon=len(seen_differences) == pair_count,
    )


def _difference_set_validation_error(code: str, message: str) -> PydanticCustomError:
    """Return one explicit stable error owned by this operation family."""

    return PydanticCustomError(code, message, {})


class IntegerSidonRequest(StrictModel):
    """One bounded finite integer set for an ordered-difference profile."""

    elements: tuple[AdditiveInteger, ...] = Field(
        max_length=MAX_SIDON_SET_SIZE,
    )

    @model_validator(mode="after")
    def require_unique_elements(self) -> Self:
        if len(set(self.elements)) != len(self.elements):
            raise _difference_set_validation_error(
                "combinatorics.sidon_invariant", "Sidon input elements must be unique"
            )
        return self


class OrderedIntegerDifference(StrictModel):
    minuend: AdditiveInteger
    subtrahend: AdditiveInteger
    difference: AdditiveDifferenceInteger

    @classmethod
    def _from_kernel(cls, minuend: int, subtrahend: int, difference: int) -> Self:
        return cls.model_construct(
            minuend=minuend,
            subtrahend=subtrahend,
            difference=difference,
        )


class IntegerSidonResult(StrictModel):
    """Complete ordered-difference profile and exact Sidon decision."""

    normalized_elements: tuple[AdditiveInteger, ...] = Field(
        max_length=MAX_SIDON_SET_SIZE,
    )
    ordered_differences: tuple[OrderedIntegerDifference, ...] = Field(
        max_length=MAX_SIDON_ORDERED_DIFFERENCES
    )
    is_sidon: StrictBool

    @model_validator(mode="after")
    def require_canonical_profile_shape(self) -> Self:
        values = self.normalized_elements
        if values != tuple(sorted(set(values))):
            raise _difference_set_validation_error(
                "combinatorics.sidon_invariant",
                "normalized Sidon elements must be sorted and unique",
            )
        if len(self.ordered_differences) != len(values) * (len(values) - 1):
            raise _difference_set_validation_error(
                "combinatorics.sidon_invariant",
                "ordered-difference profile has the wrong cardinality",
            )
        seen_differences: set[int] = set()
        for record, (left, right) in zip(
            self.ordered_differences,
            ((left, right) for left in values for right in values if left != right),
            strict=True,
        ):
            difference = left - right
            if (
                record.minuend != left
                or record.subtrahend != right
                or record.difference != difference
            ):
                raise _difference_set_validation_error(
                    "combinatorics.sidon_invariant",
                    "ordered-difference rows must be the canonical source pairs",
                )
            seen_differences.add(difference)
        if self.is_sidon != (len(seen_differences) == len(self.ordered_differences)):
            raise _difference_set_validation_error(
                "combinatorics.sidon_invariant",
                "is_sidon must match the ordered-difference multiplicities",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        normalized_elements: tuple[AdditiveInteger, ...],
        ordered_differences: tuple[OrderedIntegerDifference, ...],
        is_sidon: bool,
    ) -> Self:
        return cls.model_construct(
            normalized_elements=normalized_elements,
            ordered_differences=ordered_differences,
            is_sidon=is_sidon,
        )


class CyclicPerfectDifferenceSetRequest(StrictModel):
    """One canonical residue set and modulus for exact PDS decision."""

    modulus: StrictInt = Field(ge=2, le=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)
    residues: tuple[StrictInt, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def require_canonical_residue_set(self) -> Self:
        if len(set(self.residues)) != len(self.residues):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant", "PDS residues must be unique"
            )
        if any(residue < 0 or residue >= self.modulus for residue in self.residues):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "PDS residues must be canonical modulo the modulus",
            )
        return self


def _difference_counts(residues: tuple[int, ...], modulus: int) -> Counter[int]:
    return Counter(
        (left - right) % modulus
        for left in residues
        for right in residues
        if left != right
    )


class CyclicDifferenceMultiplicity(StrictModel):
    residue: StrictInt = Field(ge=1, lt=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)
    multiplicity: StrictInt = Field(ge=0, le=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)


class CyclicPerfectDifferenceSetResult(StrictModel):
    """Complete nonzero cyclic difference profile and exact PDS decision."""

    modulus: StrictInt = Field(ge=2, le=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)
    normalized_residues: tuple[StrictInt, ...] = Field(min_length=1, max_length=64)
    order: StrictInt = Field(ge=1, le=64)
    expected_modulus: StrictInt = Field(ge=1, le=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)
    difference_multiplicities: tuple[CyclicDifferenceMultiplicity, ...] = Field(
        min_length=1,
        max_length=MAX_CYCLIC_DIFFERENCE_SET_MODULUS - 1,
    )
    missing_residues: tuple[StrictInt, ...] = Field(
        max_length=MAX_CYCLIC_DIFFERENCE_SET_MODULUS - 1
    )
    repeated_residues: tuple[StrictInt, ...] = Field(
        max_length=MAX_CYCLIC_DIFFERENCE_SET_MODULUS - 1
    )
    is_perfect: StrictBool

    @model_validator(mode="after")
    def bind_cyclic_difference_profile(self) -> Self:
        residues = self.normalized_residues
        if residues != tuple(sorted(set(residues))):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "normalized PDS residues must be sorted and unique",
            )
        if any(residue < 0 or residue >= self.modulus for residue in residues):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "normalized PDS residues must lie in the modulus",
            )
        if self.order != len(residues):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "PDS order must equal the residue-set cardinality",
            )
        if self.expected_modulus != self.order * (self.order - 1) + 1:
            raise _difference_set_validation_error(
                "combinatorics.invariant", "expected_modulus must equal k(k-1)+1"
            )
        profile = self.difference_multiplicities
        if tuple(item.residue for item in profile) != tuple(range(1, self.modulus)):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "cyclic difference profile must cover every nonzero residue",
            )
        counts = _difference_counts(residues, self.modulus)
        if any(item.multiplicity != counts[item.residue] for item in profile):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "cyclic difference multiplicities must match the source residues",
            )
        expected_missing = tuple(
            item.residue for item in profile if item.multiplicity == 0
        )
        expected_repeated = tuple(
            item.residue for item in profile if item.multiplicity > 1
        )
        if (
            self.missing_residues != expected_missing
            or self.repeated_residues != expected_repeated
        ):
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "cyclic difference exceptions must match the complete profile",
            )
        expected_perfect = (
            self.modulus == self.expected_modulus
            and not expected_missing
            and not expected_repeated
        )
        if self.is_perfect != expected_perfect:
            raise _difference_set_validation_error(
                "combinatorics.difference_set_invariant",
                "perfect-difference-set decision must match the complete profile",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        modulus: int,
        normalized_residues: tuple[int, ...],
        order: int,
        expected_modulus: int,
        difference_multiplicities: tuple[CyclicDifferenceMultiplicity, ...],
        missing_residues: tuple[int, ...],
        repeated_residues: tuple[int, ...],
        is_perfect: bool,
    ) -> Self:
        return cls.model_construct(
            modulus=modulus,
            normalized_residues=normalized_residues,
            order=order,
            expected_modulus=expected_modulus,
            difference_multiplicities=difference_multiplicities,
            missing_residues=missing_residues,
            repeated_residues=repeated_residues,
            is_perfect=is_perfect,
        )


class CyclicDifferenceSetExtensionRequest(StrictModel):
    """A fixed-order direct-containment question in the derived cyclic group."""

    base_elements: tuple[AdditiveInteger, ...] = Field(min_length=1, max_length=64)
    target_order: StrictInt = Field(ge=2, le=64)

    @model_validator(mode="after")
    def require_bounded_complete_candidate_space(self) -> Self:
        if len(set(self.base_elements)) != len(self.base_elements):
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "extension base elements must be unique",
            )
        return self


class CyclicDifferenceSetExtensionResult(StrictModel):
    """A witness or complete negative decision for one fixed PDS order."""

    target_order: StrictInt = Field(ge=2, le=64)
    modulus: StrictInt = Field(ge=2, le=MAX_CYCLIC_DIFFERENCE_SET_MODULUS)
    base_residues: tuple[StrictInt, ...] = Field(min_length=1, max_length=64)
    candidate_space_size: StrictInt = Field(
        ge=1, le=MAX_DIFFERENCE_SET_EXTENSION_CANDIDATES
    )
    decision: Literal["EXTENDS", "DOES_NOT_EXTEND"]
    extension: tuple[StrictInt, ...] = Field(max_length=64)
    coverage: Literal["WITNESS", "ALL_CANDIDATES"]

    @model_validator(mode="after")
    def bind_extension_claim(self) -> Self:
        search = _ExtensionSearch(self.base_residues, self.target_order)
        if self.modulus != search.modulus:
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "extension modulus must equal k(k-1)+1",
            )
        if self.base_residues != tuple(sorted(set(self.base_residues))) or any(
            residue < 0 or residue >= self.modulus for residue in self.base_residues
        ):
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "extension base residues must be canonical",
            )
        if not 0 <= search.additional <= MAX_DIFFERENCE_SET_ADDITIONAL_ELEMENTS:
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "extension target order must contain the base within the added-element bound",
            )
        if self.candidate_space_size != search.candidate_count:
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "extension candidate-space size must match the retained source",
            )
        if self.decision == "EXTENDS":
            if (
                self.coverage != "WITNESS"
                or len(self.extension) != self.target_order
                or self.extension != tuple(sorted(set(self.extension)))
                or not set(self.base_residues) <= set(self.extension)
                or any(
                    residue < 0 or residue >= self.modulus for residue in self.extension
                )
            ):
                raise _difference_set_validation_error(
                    "combinatorics.extension_invariant",
                    "extension witness must be canonical and retain the base residues",
                )
            # A set of order k has k(k-1) ordered distinct-element pairs.
            # Here the modulus has exactly that many nonzero residues.
            if (
                len(_difference_counts(self.extension, self.modulus))
                != self.modulus - 1
            ):
                raise _difference_set_validation_error(
                    "combinatorics.extension_invariant",
                    "extension witness must have perfect differences",
                )
        elif self.coverage != "ALL_CANDIDATES" or self.extension:
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "negative extension decisions cannot carry a witness",
            )
        elif search.find() is not None:
            raise _difference_set_validation_error(
                "combinatorics.extension_invariant",
                "retained source admits a perfect extension",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        target_order: int,
        modulus: int,
        base_residues: tuple[int, ...],
        candidate_space_size: int,
        extension: tuple[int, ...] | None,
    ) -> Self:
        return cls.model_construct(
            target_order=target_order,
            modulus=modulus,
            base_residues=base_residues,
            candidate_space_size=candidate_space_size,
            decision="EXTENDS" if extension is not None else "DOES_NOT_EXTEND",
            extension=extension or (),
            coverage="WITNESS" if extension is not None else "ALL_CANDIDATES",
        )
