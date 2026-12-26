import json
from fractions import Fraction

import pytest
from pydantic import ValidationError
from tests.math.lie_algebras._examples import HEISENBERG, SL2
from tests.math.lie_algebras._examples import algebra as _algebra

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.lie_algebras._models import (
    LieAlgebraElement,
    LieSubalgebra,
)
from jacobian.math.lie_algebras.operations import (
    check_subalgebra,
    lie_generated_subalgebra,
)


def _v(*coordinates: int) -> LieAlgebraElement:
    return LieAlgebraElement.model_validate(
        {
            "basis": HEISENBERG.basis,
            "coordinates": [{"num": value, "den": 1} for value in coordinates],
        }
    )


def _rows(value: LieSubalgebra) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(entry.as_fraction() for entry in row) for row in value.generators.entries
    )


def test_heisenberg_generators_close_to_full_algebra_and_compose() -> None:
    generated = lie_generated_subalgebra(HEISENBERG, [_v(1, 0, 0), _v(0, 1, 0)])

    assert generated.algebra == HEISENBERG
    assert generated.basis == HEISENBERG.basis
    assert _rows(generated) == (
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1)),
    )
    assert check_subalgebra(HEISENBERG, generated).is_subalgebra
    assert LieSubalgebra.model_validate(generated.model_dump()) == generated


def test_empty_and_single_generator_cases() -> None:
    assert _rows(lie_generated_subalgebra(HEISENBERG, [])) == ()
    assert _rows(lie_generated_subalgebra(HEISENBERG, [_v(2, 0, 3)])) == (
        (Fraction(1), Fraction(0), Fraction(3, 2)),
    )


def test_request_rejects_vectors_on_a_different_axis() -> None:
    alien = LieAlgebraElement.model_validate(
        {"basis": ["u", "v", "w"], "coordinates": [{"num": 1, "den": 1}] * 3}
    )
    from jacobian.math.lie_algebras._models import LieGeneratedSubalgebraRequest

    with pytest.raises(ValidationError) as exc_info:
        LieGeneratedSubalgebraRequest(algebra=HEISENBERG, generators=(alien,))
    assert (
        exc_info.value.errors()[0]["type"]
        == "lie_algebra.generated_subalgebra_generator_basis"
    )


def test_subalgebra_model_rejects_forged_ambient_axis() -> None:
    with pytest.raises(ValidationError) as exc_info:
        LieSubalgebra.model_validate(
            {
                "algebra": HEISENBERG.model_dump(),
                "basis": ["y", "x", "z"],
                "generators": {
                    "domain": "QQ",
                    "row_count": 0,
                    "column_count": 3,
                    "entries": [],
                },
            }
        )
    assert exc_info.value.errors()[0]["type"] == "lie_algebra.subalgebra_source_axis"


def test_large_input_height_is_rejected_by_iterated_growth_preflight() -> None:
    large = 10**63
    algebra = _algebra(HEISENBERG.basis, [(0, 1, 2, large)])
    generators = [_v(large, 1, 0), _v(1, large, 0)]
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        lie_generated_subalgebra(algebra, generators)
    assert (
        exc_info.value.errors()[0]["type"]
        == "lie_algebra.generated_subalgebra_height_bound"
    )


@pytest.mark.parametrize(("dimension", "coefficient"), [(2, 10**7), (4, 1)])
def test_full_rank_basis_generators_admit_without_iterated_blowup(
    dimension: int, coefficient: int
) -> None:
    algebra = _algebra(tuple("abcd"[:dimension]), [(0, 1, 1, coefficient)])
    identity = tuple(
        tuple(Fraction(i == j) for i in range(dimension)) for j in range(dimension)
    )
    generators = [
        LieAlgebraElement.model_validate(
            {
                "basis": algebra.basis,
                "coordinates": [{"num": int(value), "den": 1} for value in row],
            }
        )
        for row in identity
    ]
    generated = lie_generated_subalgebra(algebra, generators)
    assert _rows(generated) == identity
    assert check_subalgebra(algebra, generated).is_subalgebra


def test_operation_rejects_generators_on_a_different_axis() -> None:
    alien = LieAlgebraElement.model_validate(
        {"basis": ["u", "v", "w"], "coordinates": [{"num": 1, "den": 1}] * 3}
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        lie_generated_subalgebra(HEISENBERG, [alien])
    assert (
        exc_info.value.errors()[0]["type"]
        == "lie_algebra.generated_subalgebra_generator_basis"
    )


def test_catalog_declares_constructive_subalgebra_operation() -> None:
    from jacobian.math.lie_algebras._tools import TOOLS

    operation = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "lie_algebra.subalgebra.generated.compute"
    )
    assert operation.result_type is LieSubalgebra
    request = operation.request_type.model_validate_json(
        json.dumps(operation.examples[0].input)
    )
    result = operation.run(request)
    assert result.algebra == SL2
    assert _rows(result) == tuple(
        tuple(Fraction(i == j) for i in range(3)) for j in range(3)
    )
