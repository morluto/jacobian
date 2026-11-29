"""Private python-flint kernels for exact finite-frame arithmetic."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flint import fmpz_mat


def _canonical_rows(matrix: fmpz_mat) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(matrix[row, column]) for column in range(matrix.ncols()))
        for row in range(matrix.nrows())
    )


def integer_rank(vectors: tuple[tuple[int, ...], ...]) -> int:
    """Return the exact rank of the integer vector family."""

    from flint import fmpz_mat

    return int(fmpz_mat(vectors).rank())


def integer_gram(
    vectors: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """Return the exact row Gram matrix ``V V^T``."""

    from flint import fmpz_mat

    source = fmpz_mat(vectors)
    return _canonical_rows(source * source.transpose())


def _spanning_matrix(vectors: tuple[tuple[int, ...], ...], dimension: int) -> fmpz_mat:
    from flint import fmpz_mat

    from jacobian.catalog.models import OperationDomainValidationError

    source = fmpz_mat(vectors)
    if source.rank() != dimension:
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.frame_does_not_span",
            message="a finite frame must span its ambient space",
        )
    return source


def spanning_gram(
    vectors: tuple[tuple[int, ...], ...], dimension: int
) -> tuple[tuple[int, ...], ...]:
    source = _spanning_matrix(vectors, dimension)
    return _canonical_rows(source * source.transpose())


def spanning_frame_potential(
    vectors: tuple[tuple[int, ...], ...], dimension: int
) -> int:
    source = _spanning_matrix(vectors, dimension)
    # trace((VVᵀ)²) = trace((VᵀV)²). A spanning family has at least d rows.
    operator = source.transpose() * source
    return sum(int(entry) ** 2 for entry in operator.entries())
