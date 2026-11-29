"""Typed wire contracts for integer multiplicative normal-form operations."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import ExactInteger
from jacobian._models import StrictModel

# Public bounds
MAX_K_VALUE = 1_000


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable validation error owned by multiplicative arithmetic."""

    return PydanticCustomError(f"arithmetic.{reason}", message)


class IntegerRequest(StrictModel):
    """One canonical integer for a multiplicative normal-form operation."""

    value: ExactInteger


class IntegerKRequest(IntegerRequest):
    """One canonical integer and a free parameter k >= 2."""

    k: int = Field(ge=2, le=MAX_K_VALUE)


class NonnegativeIntegerRequest(IntegerRequest):
    """One canonical nonnegative integer."""

    @model_validator(mode="after")
    def require_nonnegative(self) -> Self:
        if self.value < 0:
            raise _validation_error(
                "value_must_be_nonnegative", "value must be nonnegative"
            )
        return self


class PrimeExponentRow(StrictModel):
    """One prime base and its exponent in a prime factorization."""

    prime: ExactInteger
    power: int = Field(ge=1)


def _require_factor_profile(
    kind: str, factors: tuple[PrimeExponentRow, ...], reconstruction: int | None
) -> None:
    if kind != "NONUNIT":
        if reconstruction is not None:
            raise _validation_error(
                "unexpected_reconstruction",
                f"{kind} must not carry a nonunit reconstruction",
            )
        return
    if reconstruction is None or abs(reconstruction) < 2 or not factors:
        raise _validation_error(
            "nonunit_factorization",
            "a nonunit requires a nonunit reconstruction and prime factors",
        )
    previous = 1
    for row in factors:
        if row.prime <= previous:
            raise _validation_error(
                "factor_order",
                "prime bases must be at least two and strictly increasing",
            )
        previous = row.prime


class PerfectPowerProfileResult(StrictModel):
    """The maximal perfect-power profile of one integer."""

    kind: Literal["ZERO", "POSITIVE_UNIT", "NEGATIVE_UNIT", "NONUNIT"]
    base: ExactInteger | None = None
    exponent: int | None = None
    is_nontrivial_perfect_power: bool = False
    factors: tuple[PrimeExponentRow, ...] = ()
    reconstruction: ExactInteger | None = None

    @model_validator(mode="after")
    def require_consistent_fields(self) -> Self:
        if self.kind == "NONUNIT":
            if (
                self.base is None
                or self.exponent is None
                or self.reconstruction is None
            ):
                raise _validation_error(
                    "perfect_power_missing_fields",
                    "NONUNIT requires base, exponent, and reconstruction",
                )
            if self.exponent < 1:
                raise _validation_error(
                    "perfect_power_exponent_invalid", "NONUNIT exponent must be >= 1"
                )
            if self.is_nontrivial_perfect_power != (self.exponent > 1):
                raise _validation_error(
                    "perfect_power_nontrivial",
                    "nontrivial perfect powers have exponent greater than one",
                )
        else:
            # ZERO, POSITIVE_UNIT, NEGATIVE_UNIT must not carry NONUNIT fields
            if self.base is not None or self.exponent is not None:
                raise _validation_error(
                    "perfect_power_unexpected_base_exponent",
                    f"{self.kind} must not carry base or exponent",
                )
            if self.factors:
                raise _validation_error(
                    "perfect_power_unexpected_factors",
                    f"{self.kind} must not carry factors",
                )
            if self.is_nontrivial_perfect_power:
                raise _validation_error(
                    "perfect_power_unexpected_claim",
                    f"{self.kind} must not claim a nontrivial perfect power",
                )
        _require_factor_profile(self.kind, self.factors, self.reconstruction)
        return self


class KFreeDecompositionResult(StrictModel):
    """The unique decomposition n = a^k * c with c k-th-power-free."""

    kind: Literal["ZERO", "UNIT", "NONUNIT"]
    base: ExactInteger | None = None
    cofactor: ExactInteger | None = None
    factors: tuple[PrimeExponentRow, ...] = ()
    reconstruction: ExactInteger | None = None

    @model_validator(mode="after")
    def require_consistent_fields(self) -> Self:
        if self.kind == "NONUNIT":
            if (
                self.base is None
                or self.cofactor is None
                or self.reconstruction is None
            ):
                raise _validation_error(
                    "k_free_missing_fields",
                    "NONUNIT requires base, cofactor, and reconstruction",
                )
        else:
            if self.base is not None or self.cofactor is not None:
                raise _validation_error(
                    "k_free_unexpected_base_cofactor",
                    f"{self.kind} must not carry base or cofactor",
                )
            if self.factors:
                raise _validation_error(
                    "k_free_unexpected_factors", f"{self.kind} must not carry factors"
                )
        _require_factor_profile(self.kind, self.factors, self.reconstruction)
        return self


class SquarefreeDecompositionResult(StrictModel):
    """The unique decomposition n = s^2 * d with |d| squarefree."""

    kind: Literal["ZERO", "UNIT", "NONUNIT"]
    square_factor: ExactInteger | None = None
    squarefree_part: ExactInteger | None = None
    factors: tuple[PrimeExponentRow, ...] = ()
    reconstruction: ExactInteger | None = None

    @model_validator(mode="after")
    def require_consistent_fields(self) -> Self:
        if self.kind == "NONUNIT":
            if (
                self.square_factor is None
                or self.squarefree_part is None
                or self.reconstruction is None
            ):
                raise _validation_error(
                    "squarefree_missing_fields",
                    "NONUNIT requires square_factor, squarefree_part, and reconstruction",
                )
        else:
            if self.square_factor is not None or self.squarefree_part is not None:
                raise _validation_error(
                    "squarefree_unexpected_parts",
                    f"{self.kind} must not carry square_factor or squarefree_part",
                )
            if self.factors:
                raise _validation_error(
                    "squarefree_unexpected_factors",
                    f"{self.kind} must not carry factors",
                )
        _require_factor_profile(self.kind, self.factors, self.reconstruction)
        return self


class NormalizedQuadraticRadicalResult(StrictModel):
    """The canonical positive sqrt(n) = s * sqrt(d) with d squarefree."""

    kind: Literal["ZERO", "RATIONAL_INTEGER", "IRRATIONAL_QUADRATIC"]
    coefficient: ExactInteger
    radicand: ExactInteger
    reconstruction: ExactInteger
