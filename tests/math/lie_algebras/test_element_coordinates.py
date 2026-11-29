"""Native Lie operations share the coordinate axis of each supplied element."""

from collections.abc import Callable
from functools import partial

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.lie_algebras._models import (
    FiniteDimensionalLieAlgebra,
    LieAlgebraElement,
)
from jacobian.math.lie_algebras.operations import (
    lie_adjoint,
    lie_bracket,
    lie_generated_ideal,
    lie_generated_subalgebra,
    lie_subalgebra_centralizer,
)


@pytest.mark.parametrize("dimension", range(9))
def test_coordinate_count_matches_the_axis_at_every_native_consumer(
    dimension: int,
) -> None:
    basis = tuple(f"x{i}" for i in range(dimension))
    algebra = FiniteDimensionalLieAlgebra(basis=basis, structure_constants=())
    zero = CanonicalRational(num=0, den=1)
    valid = LieAlgebraElement(basis=basis, coordinates=(zero,) * dimension)
    for count in range(10):
        if count == dimension:
            assert lie_bracket(algebra, valid, valid).bracket == valid
            continue
        element = valid.model_copy(update={"coordinates": (zero,) * count})
        cases: list[tuple[Callable[[], object], tuple[str | int, ...]]] = [
            (partial(lie_bracket, algebra, element, valid), ("left", "coordinates")),
            (partial(lie_bracket, algebra, valid, element), ("right", "coordinates")),
            (partial(lie_adjoint, algebra, element), ("element", "coordinates")),
            (
                partial(lie_generated_ideal, algebra, [element]),
                ("generators", 0, "coordinates"),
            ),
            (
                partial(lie_generated_subalgebra, algebra, [element]),
                ("generators", 0, "coordinates"),
            ),
        ]
        if dimension:
            cases.append(
                (
                    partial(lie_subalgebra_centralizer, algebra, [element]),
                    ("elements", 0, "coordinates"),
                )
            )
        for compute, location in cases:
            with pytest.raises(OperationDomainValidationError) as exc_info:
                compute()
            error = exc_info.value.errors()[0]
            assert (error["type"], error["loc"]) == (
                "lie_algebra.coordinate_shape",
                location,
            )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        1,
        CanonicalRational.model_construct(num=True, den=1),
        CanonicalRational.model_construct(num=1, den=0),
        CanonicalRational.model_construct(num=2, den=4),
        CanonicalRational.model_construct(den=1),
    ],
)
def test_bracket_rejects_noncanonical_native_scalar_at_its_coordinate(
    bad: object,
) -> None:
    algebra = FiniteDimensionalLieAlgebra(basis=("x",), structure_constants=())
    valid = LieAlgebraElement(
        basis=algebra.basis, coordinates=(CanonicalRational(num=1, den=1),)
    )
    invalid = valid.model_copy(update={"coordinates": (bad,)})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        lie_bracket(algebra, valid, invalid)
    assert exc_info.value.errors()[0]["loc"] == ("right", "coordinates", 0)
