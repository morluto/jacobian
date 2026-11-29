"""Contracts and kernel for bounded prime-affine local admissibility."""

from __future__ import annotations

from math import gcd
from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._models import StrictModel
from jacobian.math.number_theory._prime_sieve import primes_through
from jacobian.math.number_theory.prime_affine_forms._local_factors import local_summary
from jacobian.math.number_theory.prime_affine_forms._models import (
    PrimeTupleLocalSummary,
    _run_admission,
    _validation_error,
)
from jacobian.math.number_theory.prime_affine_forms.values import (
    MAX_AFFINE_FORMS,
    PrimeAffineTuple,
)

MAX_ADMISSIBILITY_CUTOFF = MAX_AFFINE_FORMS
MAX_ADMISSIBILITY_PRIME_ROWS = 128
MAX_ADMISSIBILITY_ROOT_CELLS = 200_000


class PrimeTupleAdmissibilityRequest(StrictModel):
    """Decide local admissibility by checking exactly the primes at most k."""

    source: PrimeAffineTuple


def _admit_primitive_tuple(source: PrimeAffineTuple) -> None:
    """Admit the primitive, nonconstant domain of the prime-affine API."""
    if not 1 <= source.form_count <= MAX_AFFINE_FORMS:
        raise _validation_error(
            f"affine tuple must have one to {MAX_AFFINE_FORMS} forms"
        )
    for form in source.forms:
        coefficient = form.coefficient
        constant = form.constant
        if coefficient == 0:
            raise _validation_error("primitive affine form coefficient must be nonzero")
        if gcd(abs(coefficient), abs(constant)) != 1:
            raise _validation_error("affine coefficient and constant must be coprime")


def _admit_local_admissibility(source: PrimeAffineTuple) -> tuple[int, ...]:
    _admit_primitive_tuple(source)
    cutoff = source.form_count
    checked = primes_through(cutoff)
    prime_rows = len(checked)
    if prime_rows > MAX_ADMISSIBILITY_PRIME_ROWS:
        raise _validation_error(
            f"admissibility needs {prime_rows} prime rows, exceeding "
            f"{MAX_ADMISSIBILITY_PRIME_ROWS}"
        )
    root_cells = source.form_count * prime_rows
    total_root_cells = 4 * root_cells
    if total_root_cells > MAX_ADMISSIBILITY_ROOT_CELLS:
        raise _validation_error(
            "admissibility computation may require "
            f"{total_root_cells} root cells, exceeding {MAX_ADMISSIBILITY_ROOT_CELLS}"
        )

    return checked


class PrimeTupleAdmissibilityResult(StrictModel):
    """Closed decision: every p<=k is checked and every p>k has nu_p<=k<p."""

    source: PrimeAffineTuple
    cutoff: StrictInt = Field(ge=1, le=MAX_ADMISSIBILITY_CUTOFF)
    checked_primes: tuple[StrictInt, ...] = Field(
        max_length=MAX_ADMISSIBILITY_PRIME_ROWS
    )
    local_rows: tuple[PrimeTupleLocalSummary, ...] = Field(
        max_length=MAX_ADMISSIBILITY_PRIME_ROWS
    )
    status: Literal["LOCALLY_ADMISSIBLE", "LOCALLY_OBSTRUCTED"]
    least_obstructing_prime: StrictInt | None = None
    large_prime_lower_bound: StrictInt = Field(ge=2)
    maximum_large_prime_bad_residues: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def bind_cutoff_decision(self) -> Self:
        expected_cutoff = self.source.form_count
        if self.cutoff != expected_cutoff:
            raise _validation_error("cutoff must equal the source form count")
        if self.checked_primes != _admit_local_admissibility(self.source):
            raise _validation_error(
                "checked primes must cover every prime through the cutoff"
            )
        if tuple(row.prime for row in self.local_rows) != self.checked_primes:
            raise _validation_error("local rows must align with checked primes")
        for row in self.local_rows:
            # Each invertible coefficient has one root modulo this prime.
            # Check the supplied incidence by substitution, without solving again.
            roots = {
                name: group.residue
                for group in row.bad_residues
                for name in group.form_ids
            }
            if len(roots) != sum(len(group.form_ids) for group in row.bad_residues):
                raise _validation_error(
                    "residue groups must assign each form at most once"
                )
            for form in self.source.forms:
                residue = roots.pop(form.form_id, None)
                if form.coefficient % row.prime == 0:
                    valid = residue is None
                else:
                    valid = (
                        residue is not None
                        and (form.coefficient * residue + form.constant) % row.prime
                        == 0
                    )
                if not valid:
                    raise _validation_error(
                        "residue groups must match the source affine forms"
                    )
            if roots:
                raise _validation_error("residue groups contain unknown source forms")
        expected_first = next(
            (row.prime for row in self.local_rows if row.valid_count == 0), None
        )
        expected_status = (
            "LOCALLY_OBSTRUCTED" if expected_first is not None else "LOCALLY_ADMISSIBLE"
        )
        if self.status != expected_status:
            raise _validation_error(
                "admissibility status does not match the local rows"
            )
        if self.least_obstructing_prime != expected_first:
            raise _validation_error(
                "least obstructing prime does not match the local rows"
            )
        if (
            self.large_prime_lower_bound != expected_cutoff + 1
            or self.maximum_large_prime_bad_residues != self.source.form_count
        ):
            raise _validation_error(
                "large-prime cutoff evidence does not match the source"
            )
        return self


def local_admissibility(
    source: PrimeAffineTuple,
) -> PrimeTupleAdmissibilityResult:
    """Decide whether every prime-affine local factor has a valid residue."""

    checked_primes = _run_admission(lambda: _admit_local_admissibility(source))
    cutoff = source.form_count
    rows = tuple(local_summary(source, prime) for prime in checked_primes)
    first = next((row.prime for row in rows if row.valid_count == 0), None)
    return PrimeTupleAdmissibilityResult.model_construct(
        source=source,
        cutoff=cutoff,
        checked_primes=checked_primes,
        local_rows=rows,
        status="LOCALLY_OBSTRUCTED" if first is not None else "LOCALLY_ADMISSIBLE",
        least_obstructing_prime=first,
        large_prime_lower_bound=cutoff + 1,
        maximum_large_prime_bad_residues=source.form_count,
    )


__all__ = [
    "PrimeTupleAdmissibilityRequest",
    "PrimeTupleAdmissibilityResult",
    "local_admissibility",
]
