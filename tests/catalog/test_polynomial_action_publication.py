"""Exact examples and discovery for published polynomial actions."""

from typing import Any

import pytest

from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import (
    OperationMatchRequest,
    OperationResourceAdmissionError,
)
from jacobian.dispatch import invoke_operation
from jacobian.math.polynomials.derivations._models import GaActionRequest
from jacobian.math.polynomials.derivations._weight_models import (
    PolynomialWeightSubrepresentationRequest,
    PolynomialWeightSubrepresentationResult,
)
from jacobian.math.polynomials.derivations._weight_operations import (
    gm_generated_subrepresentation,
)
from jacobian.math.polynomials.values import RationalPolynomial


def test_ga_action_catalog_example_and_request_are_publishable() -> None:
    catalog = Catalog.open()
    tool = catalog.operation("algebraic_group.ga.action_from_derivation.compute")
    assert tool is not None
    request = tool.request_type.model_validate_json(
        encode_strict_json(tool.examples[0].input), strict=True
    )
    result = tool.run(request)
    assert result.generator_images[0].variables == ("x", "y", "t")
    assert GaActionRequest.model_validate(request.model_dump()) == request

    assert result.parameter == "t"
    assert [
        (term.coefficient.num, term.coefficient.den, term.exponents)
        for term in result.generator_images[0].polynomial.terms
    ] == [(1, 1, (1, 0, 0)), (1, 1, (0, 1, 1))]
    invocation = invoke_operation(tool.operation_id, tool.examples[0].input, catalog)
    assert invocation.output["parameter"] == "t"
    assert invocation.output["generator_images"][0]["polynomial"]["terms"] == [
        {"coefficient": {"num": "1", "den": "1"}, "exponents": [1, 0, 0]},
        {"coefficient": {"num": "1", "den": "1"}, "exponents": [0, 1, 1]},
    ]


def _poly(
    variables: tuple[str, ...], *terms: tuple[int, tuple[int, ...]]
) -> RationalPolynomial:
    return RationalPolynomial.model_validate(
        {
            "variables": variables,
            "polynomial": {
                "terms": [
                    {
                        "coefficient": {"num": coefficient, "den": 1},
                        "exponents": exponents,
                    }
                    for coefficient, exponents in sorted(
                        terms, key=lambda item: item[1], reverse=True
                    )
                ]
            },
        }
    )


def test_support_is_admitted_before_projection_and_catalog_publishes_operation() -> (
    None
):
    terms = tuple((1, (degree,)) for degree in range(64, 0, -1))
    with pytest.raises(OperationResourceAdmissionError):
        gm_generated_subrepresentation(
            {"variables": ["x"], "weights": [1]},
            [_poly(("x",), *terms) for _ in range(5)],
        )

    operation = Catalog.open().operation(
        "algebraic_group.gm.finite_subrepresentation.compute"
    )
    assert operation is not None
    assert operation.request_type is PolynomialWeightSubrepresentationRequest
    assert operation.result_type is PolynomialWeightSubrepresentationResult
    parsed = PolynomialWeightSubrepresentationRequest.model_validate(
        {
            "action": {"variables": ["x"], "weights": [3]},
            "generators": [_poly(("x",), (1, (1,)))],
        }
    )
    assert operation.run(parsed).weights == (3,)


def _discovered_example(operation_id: str, need: str) -> Any:
    catalog = Catalog.open()
    found = catalog.match(OperationMatchRequest(need=need))
    assert operation_id in {item.operation_id for item in found.matches}
    tool = catalog.operation(operation_id)
    assert tool is not None
    request = tool.request_type.model_validate_json(
        encode_strict_json(tool.examples[0].input), strict=True
    )
    return tool.run(request)


def test_weight_action_keeps_only_xyz_fixed() -> None:
    result = _discovered_example(
        "algebraic_group.gm.diagonal_weight_action.compute", "diagonal integer weights"
    )
    assert result.weight_zero == _poly(("x", "y", "z"), (1, (1, 1, 1)))


def test_opposite_weights_include_the_degree_four_invariant() -> None:
    result = _discovered_example(
        "algebraic_group.gm.invariants_through_degree.compute",
        "weight zero polynomial basis by degree",
    )
    assert result.dimension == 3
    assert [row.dimension for row in result.hilbert_prefix] == [1, 0, 1, 0, 1]
