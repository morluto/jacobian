"""Domain-owned coalgebra operations."""

from __future__ import annotations

from itertools import product

from pydantic_core import PydanticCustomError

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.coalgebras._models import (
    GROUP_LIKE_SCAN_WORK_BUDGET,
    Coalgebra,
    GroupLikeElement,
    group_like_scan_work,
    require_coalgebra_admission,
)
from jacobian.math.matrices.finite_fields.linear_algebra import PrimeFieldMatrix


def _admit_coalgebra(coalgebra: Coalgebra) -> None:
    """Translate owner admission diagnostics to the execution contract."""
    try:
        require_coalgebra_admission(coalgebra)
    except PydanticCustomError as exc:
        error_type = (
            OperationResourceAdmissionError
            if exc.type
            in {"coalgebra.prime_digits_exceeded", "coalgebra.tensor_budget_exceeded"}
            else OperationDomainValidationError
        )
        raise error_type(
            location=("coalgebra",),
            code=exc.type,
            message=str(exc),
        ) from exc


def _admit_element_index(coalgebra: Coalgebra, element_index: int) -> None:
    if type(element_index) is not int or not 0 <= element_index < coalgebra.dimension:
        raise OperationDomainValidationError(
            location=("element_index",),
            code="coalgebra.element_index_out_of_range",
            message="element_index must be an integer in 0..dimension-1",
        )


def comultiplication(coalgebra: Coalgebra, element_index: int) -> PrimeFieldMatrix:
    """Compute Delta(c_i) for a basis element of a coalgebra.

    Returns the comultiplication as a dimension x dimension matrix of coefficients
    over GF(p), where entry (j, k) is the coefficient of c_j ⊗ c_k.
    """
    _admit_element_index(coalgebra, element_index)
    _admit_coalgebra(coalgebra)
    matrix = coalgebra.comultiplication[element_index]
    axis = range(coalgebra.dimension)
    return PrimeFieldMatrix(
        prime=coalgebra.prime,
        entries=tuple(
            tuple(matrix[j][k] % coalgebra.prime for k in axis) for j in axis
        ),
        columns=coalgebra.dimension,
    )


def counit(coalgebra: Coalgebra, element_index: int) -> int:
    """Compute epsilon(c_i) for a basis element of a coalgebra."""
    _admit_coalgebra(coalgebra)
    _admit_element_index(coalgebra, element_index)
    return coalgebra.counit[element_index] % coalgebra.prime


def _group_like_coefficients(
    ca: Coalgebra,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate every group-like coefficient vector of a coalgebra.

    An element g = sum a_i c_i is group-like when epsilon(g) = 1 and
    Delta(g) = g (x) g modulo p. The request model bounds the derived scan
    work -- candidates times per-candidate reconstruction -- within the
    documented budget, so this scan is exhaustive and deterministic; the
    Delta(g) = g (x) g is decided row by row so a mismatching row skips the
    remaining rows.
    """
    n = ca.dimension
    p = ca.prime

    comult = tuple(
        tuple(
            tuple(ca.comultiplication[i][j][k] % p for k in range(n)) for j in range(n)
        )
        for i in range(n)
    )
    counit = tuple(ca.counit[i] % p for i in range(n))

    found: list[tuple[int, ...]] = []
    for coeffs in product(range(p), repeat=n):
        if sum(coeffs[i] * counit[i] for i in range(n)) % p != 1:
            continue

        group_like = True
        for j in range(n):
            delta_row = tuple(
                sum(coeffs[i] * comult[i][j][k] for i in range(n)) % p for k in range(n)
            )
            coefficient_j = coeffs[j]
            tensor_row = tuple(coefficient_j * coeffs[k] % p for k in range(n))
            if delta_row != tensor_row:
                group_like = False
                break
        if group_like:
            found.append(coeffs)
    return tuple(found)


def group_like_elements(coalgebra: Coalgebra) -> tuple[GroupLikeElement, ...]:
    """Find all group-like elements g in a coalgebra over GF(p).

    An element g is group-like if Delta(g) = g ⊗ g and epsilon(g) = 1.
    Writing g = sum a_i c_i, the defining conditions are:

    1. epsilon(g) = sum a_i * epsilon(c_i) = 1 (mod p)
    2. Delta(g) = sum_{i,j,k} a_i d_i^{jk} c_j ⊗ c_k equals
       g ⊗ g = sum_{j,k} a_j a_k c_j ⊗ c_k

    The request model admits only coalgebras whose derived scan work --
    every candidate's counit filter plus each surviving candidate's
    reconstruction -- fits the documented budget, so this scan is
    exhaustive and the result lists every group-like element.
    """
    _admit_coalgebra(coalgebra)
    work = group_like_scan_work(coalgebra.prime, coalgebra.dimension)
    if work > GROUP_LIKE_SCAN_WORK_BUDGET:
        raise OperationDomainValidationError(
            location=("coalgebra",),
            code="coalgebra.scan_work_budget_exceeded",
            message="group-like enumeration scan work exceeds the documented budget",
        )
    found = _group_like_coefficients(coalgebra)
    return tuple(GroupLikeElement(coefficients=coeffs) for coeffs in found)


def verify_group_like_element(coalgebra: Coalgebra, element: GroupLikeElement) -> bool:
    """Verify one group-like coefficient vector against a coalgebra."""

    try:
        _admit_coalgebra(coalgebra)
        if not isinstance(element, GroupLikeElement):
            return False
        coefficients = element.coefficients
        dimension = coalgebra.dimension
        prime = coalgebra.prime
        if (
            type(coefficients) is not tuple
            or len(coefficients) != dimension
            or any(
                type(coefficient) is not int or not 0 <= coefficient < prime
                for coefficient in coefficients
            )
        ):
            return False
        if (
            sum(
                coefficients[index] * coalgebra.counit[index]
                for index in range(dimension)
            )
            % prime
            != 1
        ):
            return False
        return all(
            sum(
                coefficients[index] * coalgebra.comultiplication[index][row][column]
                for index in range(dimension)
            )
            % prime
            == coefficients[row] * coefficients[column] % prime
            for row in range(dimension)
            for column in range(dimension)
        )
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


__all__ = [
    "comultiplication",
    "counit",
    "group_like_elements",
    "verify_group_like_element",
]
