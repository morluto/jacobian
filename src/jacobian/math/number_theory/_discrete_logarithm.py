"""Direct bounded discrete-logarithm operation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._models import StrictModel
from jacobian.catalog.models import (
    MathTool,
    OperationDomainValidationError,
    OperationExample,
)
from jacobian.math.number_theory._models import _validation_error
from jacobian.math.number_theory._modular_basic_models import MAX_MODULUS


class DiscreteLogarithmRequest(StrictModel):
    """One bounded modular discrete-logarithm problem."""

    base: StrictInt = Field(ge=0, le=MAX_MODULUS)
    target: StrictInt = Field(ge=0, le=MAX_MODULUS)
    modulus: StrictInt = Field(ge=2, le=MAX_MODULUS)


class DiscreteLogarithmResult(StrictModel):
    """The exact result of one bounded discrete-logarithm computation."""

    status: Literal["SOLVED", "UNSOLVABLE"]
    base: StrictInt = Field(ge=0, le=MAX_MODULUS)
    target: StrictInt = Field(ge=0, le=MAX_MODULUS)
    modulus: StrictInt = Field(ge=2, le=MAX_MODULUS)
    discrete_log: StrictInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def bind_conclusion(self) -> Self:
        if self.base >= self.modulus or self.target >= self.modulus:
            raise _validation_error(
                "discrete_logarithm_residue_range",
                "base and target must be residues below the modulus",
            )
        if self.status == "SOLVED":
            if self.discrete_log is None:
                raise _validation_error(
                    "solved_discrete_logarithm_requires_an_exponent",
                    "solved discrete logarithm requires an exponent",
                )
            if (
                self.discrete_log >= self.modulus
                or pow(self.base, self.discrete_log, self.modulus) != self.target
            ):
                raise _validation_error(
                    "discrete_logarithm_invalid_witness",
                    "exponent must be below the modulus and produce the target residue",
                )
        elif self.discrete_log is not None:
            raise _validation_error(
                "unsolvable_discrete_logarithm_cannot_carry_an_exponent",
                "unsolvable discrete logarithm cannot carry an exponent",
            )
        return self


def _power_orbit(base: int, modulus: int) -> Iterator[int]:
    """Visit consecutive powers until every reachable residue has been seen."""
    value = checkpoint = 1
    next_checkpoint = 1
    for exponent in range(modulus):
        yield value
        value = value * base % modulus
        if value == checkpoint:
            # Multiplication is deterministic, so every later residue has
            # already occurred since this checkpoint, including for nonunits.
            break
        if exponent + 1 == next_checkpoint:
            # Doubling the window eventually spans the entire periodic tail.
            checkpoint = value
            next_checkpoint = 2 * next_checkpoint + 1


def _compute(request: DiscreteLogarithmRequest) -> DiscreteLogarithmResult:
    """Solve base^x ≡ target (mod modulus) by brute-force search.

    Unlike the group-theoretic SymPy ``discrete_log``, this works for any
    modular equation, including cases where base is not a unit modulo modulus.
    """
    if request.base >= request.modulus or request.target >= request.modulus:
        raise OperationDomainValidationError(
            location=("base", "target"),
            code="number_theory.base_and_target_must_be_less_than_the_modulus",
            message="base and target must be less than the modulus",
        )
    exponent = next(
        (
            index
            for index, value in enumerate(_power_orbit(request.base, request.modulus))
            if value == request.target
        ),
        None,
    )
    return DiscreteLogarithmResult(
        status="UNSOLVABLE" if exponent is None else "SOLVED",
        base=request.base,
        target=request.target,
        modulus=request.modulus,
        discrete_log=exponent,
    )


DISCRETE_LOGARITHM_OPERATION = MathTool(
    operation_id="modular.compute.discrete_logarithm",
    title="Compute a bounded discrete logarithm",
    description="Find the least nonnegative exponent in the modular power orbit or report that the target is absent.",
    request_type=DiscreteLogarithmRequest,
    result_type=DiscreteLogarithmResult,
    run=_compute,
    tags=("number-theory", "modular", "discrete-logarithm", "bounded", "brute-force"),
    examples=(
        OperationExample(
            name="two_to_one_mod_three",
            description="Solve 2^x = 1 modulo 3.",
            input={"base": 2, "target": 1, "modulus": 3},
        ),
        OperationExample(
            name="three_to_two_mod_five",
            description="Solve 3^x = 2 modulo 5; base and target must each be less than the modulus.",
            input={"base": 3, "target": 2, "modulus": 5},
        ),
    ),
)
