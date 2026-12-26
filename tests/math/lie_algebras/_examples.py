"""Exact rational Lie algebra examples shared by native operation tests."""

from collections.abc import Sequence

from jacobian.math.lie_algebras._models import FiniteDimensionalLieAlgebra


def algebra(
    basis: Sequence[str],
    constants: Sequence[tuple[int, int, int, int]],
) -> FiniteDimensionalLieAlgebra:
    return FiniteDimensionalLieAlgebra.model_validate(
        {
            "basis": list(basis),
            "structure_constants": [
                {"i": i, "j": j, "k": k, "coefficient": {"num": value, "den": 1}}
                for i, j, k, value in constants
            ],
        }
    )


SL2 = algebra(("e", "f", "h"), ((0, 1, 2, 1), (0, 2, 0, -2), (1, 2, 1, 2)))
JACOBI_VIOLATOR = algebra(("e", "f", "h"), ((0, 1, 2, 1), (0, 2, 0, 1), (1, 2, 0, 1)))
HEISENBERG = algebra(("x", "y", "z"), ((0, 1, 2, 1),))
GL2 = algebra(
    ("a", "b", "c", "d"),
    (
        (0, 1, 1, 1),
        (0, 2, 2, -1),
        (1, 2, 0, 1),
        (1, 2, 3, -1),
        (1, 3, 1, 1),
        (2, 3, 2, -1),
    ),
)
AFFINE = algebra(("a", "b"), ((0, 1, 1, 1),))
ABELIAN_2 = algebra(("a", "b"), ())
