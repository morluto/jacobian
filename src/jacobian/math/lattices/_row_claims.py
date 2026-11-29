"""Replay bounded row reductions using their supplied exact transformation."""

from pydantic_core import PydanticCustomError

from jacobian._execution import request_checkpoint
from jacobian.math.matrices.values import IntegerMatrix

_MAX_REPLAY_INTERMEDIATE_BITS = 524_288
_MAX_REPLAY_PRODUCT_BITS = 24_000_000_000


def _row_height(row: tuple[int, ...]) -> int:
    count = sum(value != 0 for value in row)
    return max(value.bit_length() for value in row) + max(0, count - 1).bit_length()


def _require_reconstruction(
    source: IntegerMatrix,
    target: IntegerMatrix,
    transformation: IntegerMatrix,
    operation: str,
) -> None:
    """Authenticate the exact row-lattice change before checking its normal form."""
    request_checkpoint("before row transformation replay")
    # The product of row L1 norms bounds the minors. For HNF's wider row
    # envelope, reserve two such factors and a subtraction. LLL's 32 rows
    # and the canonical scalar cap already bound its determinant operands.
    # The largest transformation row norm times a source entry bound
    # controls multiplication's dense output.
    transform_heights = tuple(_row_height(row) for row in transformation.entries)
    source_height = max(_row_height(row) for row in source.entries)
    product_height = max(transform_heights) + source_height
    if (
        (
            operation == "hnf"
            and 2 * sum(transform_heights) + 1 > _MAX_REPLAY_INTERMEDIATE_BITS
        )
        or target.row_count * target.column_count * product_height
        > _MAX_REPLAY_PRODUCT_BITS
    ):
        raise PydanticCustomError(
            f"lattice.{operation}_replay_height",
            "row transformation replay exceeds the admitted exact height",
        )

    from flint import fmpz_mat

    left = fmpz_mat(transformation.entries)
    if left * fmpz_mat(source.entries) != fmpz_mat(target.entries):
        raise PydanticCustomError(
            f"lattice.{operation}_reconstruction",
            "row transformation does not reconstruct the retained result",
        )
    request_checkpoint("before row transformation determinant")
    if abs(left.det()) != 1:
        raise PydanticCustomError(
            f"lattice.{operation}_unimodular",
            "row transformation must be unimodular",
        )
    request_checkpoint("after row transformation determinant")


def require_hermite_row_claim(
    source: IntegerMatrix,
    target: IntegerMatrix,
    transformation: IntegerMatrix,
) -> None:
    _require_reconstruction(source, target, transformation, "hnf")

    previous = -1
    zero_seen = False
    for index, row in enumerate(target.entries):
        pivot = next((j for j, value in enumerate(row) if value), None)
        if pivot is None:
            zero_seen = True
            continue
        if (
            zero_seen
            or pivot <= previous
            or row[pivot] < 0
            or any(
                not 0 <= upper[pivot] < row[pivot] for upper in target.entries[:index]
            )
        ):
            raise PydanticCustomError(
                "lattice.hnf_canonical",
                "retained result is not in row Hermite normal form",
            )
        previous = pivot


def require_lll_row_claim(
    source: IntegerMatrix,
    target: IntegerMatrix,
    transformation: IntegerMatrix,
) -> None:
    _require_reconstruction(source, target, transformation, "lll")
    rows = [row for row in target.entries if any(row)]
    # A squared row L1 norm bounds the squared Euclidean norm. Hadamard
    # then bounds every Gram minor by the product of those squared norms.
    # The fraction-free update forms two products and a subtraction.
    # Comparisons can multiply that bound by 100.
    if 4 * sum(_row_height(row) for row in rows) + 8 > _MAX_REPLAY_INTERMEDIATE_BITS:
        raise PydanticCustomError(
            "lattice.lll_replay_height",
            "LLL Gram replay exceeds the admitted exact height",
        )
    gram = [
        [sum(a * b for a, b in zip(left, right, strict=True)) for right in rows]
        for left in rows
    ]
    previous = 1
    for column, diagonal in enumerate(gram):
        request_checkpoint("during exact LLL Gram replay")
        pivot = diagonal[column]
        if pivot <= 0:
            raise PydanticCustomError(
                "lattice.lll_dependent", "nonzero reduced rows must be independent"
            )
        following = range(column + 1, len(rows))
        if any(100 * abs(gram[i][column]) > 51 * pivot for i in following):
            raise PydanticCustomError(
                "lattice.lll_size_reduction", "reduced rows violate the LLL size bound"
            )
        if column + 1 < len(rows):
            numerator = gram[column + 1][column]
            for i in following:
                for j in following:
                    gram[i][j] = (
                        pivot * gram[i][j] - gram[i][column] * diagonal[j]
                    ) // previous
            # The consecutive orthogonal squared lengths are
            # pivot / previous and next_pivot / pivot. Clear denominators
            # in the Lovasz inequality with delta=99/100.
            next_pivot = gram[column + 1][column + 1]
            if 99 * pivot**2 > 100 * (next_pivot * previous + numerator**2):
                raise PydanticCustomError(
                    "lattice.lll_lovasz", "reduced rows violate the LLL Lovasz bound"
                )
        previous = pivot
