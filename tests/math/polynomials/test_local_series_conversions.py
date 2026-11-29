from __future__ import annotations

import json
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.polynomials.local_series import (
    TruncatedLaurentWindow,
    from_power_series,
    to_power_series,
)
from jacobian.math.polynomials.local_series._tools import TOOLS
from jacobian.math.polynomials.local_series.arithmetic_models import (
    LaurentToPowerSeriesResult,
)
from jacobian.math.polynomials.series._models import TruncatedSeries


def _q(value: int) -> CanonicalRational:
    return CanonicalRational(num=value, den=1)


def test_power_series_roundtrips_through_normalized_laurent_window() -> None:
    source = TruncatedSeries(
        variable="x",
        truncation_order=4,
        coefficients=(_q(0), _q(2), _q(3), _q(0)),
    )

    laurent = from_power_series(source)
    assert (laurent.place, laurent.center) == ("FINITE", _q(0))
    assert (laurent.valuation_lower, laurent.precision) == (1, 4)
    assert laurent.coefficients == (_q(2), _q(3), _q(0))

    converted = to_power_series(laurent)
    assert converted.status == "CONVERTED"
    assert converted.result == source
    assert converted.first_negative_exponent is None
    assert type(converted).model_validate_json(converted.model_dump_json()) == converted


def test_conversion_projects_the_nonnegative_support_or_reports_the_least_pole() -> (
    None
):
    for lower in range(-2, 3):
        for coefficients in product((-1, 0, 2), repeat=3 - lower):
            source = TruncatedLaurentWindow(
                variable="x",
                valuation_lower=lower,
                precision=3,
                coefficients=tuple(map(_q, coefficients)),
            )
            support = {
                power: value for power, value in enumerate(coefficients, lower) if value
            }
            poles = [power for power in support if power < 0]
            converted = to_power_series(source)
            assert converted.source == source
            if poles:
                assert converted.status == "HAS_NEGATIVE_EXPONENTS"
                assert converted.first_negative_exponent == min(poles)
                assert converted.result is None
            else:
                assert converted.status == "CONVERTED"
                assert converted.first_negative_exponent is None
                expected = TruncatedSeries(
                    variable="x",
                    truncation_order=3,
                    coefficients=tuple(_q(support.get(k, 0)) for k in range(3)),
                )
                assert converted.result == expected
                if not support:
                    assert from_power_series(expected).valuation_lower == 0
            assert (
                LaurentToPowerSeriesResult.model_validate_json(
                    converted.model_dump_json()
                )
                == converted
            )


@pytest.mark.parametrize("precision,leading", [(-1, 1), (0, 1), (513, 1), (1, 10**256)])
def test_known_poles_do_not_require_a_representable_power_series(
    precision: int, leading: int
) -> None:
    lower = min(-1, precision - 1)
    source = TruncatedLaurentWindow(
        valuation_lower=lower,
        precision=precision,
        coefficients=(_q(leading),) + (_q(0),) * (precision - lower - 1),
    )
    outcome = to_power_series(source)
    assert outcome.status == "HAS_NEGATIVE_EXPONENTS"
    assert outcome.first_negative_exponent == lower
    assert (
        LaurentToPowerSeriesResult.model_validate_json(outcome.model_dump_json())
        == outcome
    )


def test_decoded_projection_and_pole_are_bound_to_their_source() -> None:
    regular = TruncatedLaurentWindow(
        valuation_lower=1, precision=3, coefficients=(_q(2), _q(3))
    )
    pole = TruncatedLaurentWindow(
        valuation_lower=-2, precision=1, coefficients=(_q(0), _q(-2), _q(3))
    )
    projection = to_power_series(regular).model_dump(mode="json")
    obstruction = to_power_series(pole).model_dump(mode="json")
    result = projection["result"]
    for raw in (
        projection | {"result": result | {"variable": "y"}},
        projection
        | {
            "result": result
            | {"truncation_order": 2, "coefficients": result["coefficients"][:2]}
        },
        projection
        | {"result": result | {"coefficients": list(reversed(result["coefficients"]))}},
        projection
        | {
            "result": result
            | {
                "coefficients": [
                    *result["coefficients"][:2],
                    _q(5).model_dump(mode="json"),
                ]
            }
        },
        projection | {"source": obstruction["source"]},
        obstruction | {"source": projection["source"]},
        obstruction | {"first_negative_exponent": -2},
        obstruction | {"source": obstruction["source"] | {"place": "INFINITY"}},
    ):
        with pytest.raises(ValidationError):
            LaurentToPowerSeriesResult.model_validate_json(json.dumps(raw))


def test_conversion_requires_origin_parent_and_power_series_envelopes() -> None:
    nonzero_center = TruncatedLaurentWindow(
        variable="x",
        center=_q(1),
        valuation_lower=0,
        precision=1,
        coefficients=(_q(1),),
    )
    with pytest.raises(OperationDomainValidationError):
        to_power_series(nonzero_center)

    at_infinity = TruncatedLaurentWindow(
        variable="x",
        place="INFINITY",
        center=_q(0),
        valuation_lower=0,
        precision=1,
        coefficients=(_q(1),),
    )
    with pytest.raises(OperationDomainValidationError):
        to_power_series(at_infinity)

    too_wide = TruncatedSeries(
        variable="x",
        truncation_order=513,
        coefficients=tuple(_q(0) for _ in range(513)),
    )
    with pytest.raises(OperationResourceAdmissionError):
        from_power_series(too_wide)

    with pytest.raises(OperationDomainValidationError):
        from_power_series(TruncatedSeries.model_construct())


def test_conversion_operations_are_published_and_examples_execute() -> None:
    operations = {
        item.operation_id: item
        for item in TOOLS
        if item.operation_id
        in {
            "local_series.from_power_series.compute",
            "local_series.to_power_series.compute",
        }
    }
    assert set(operations) == {
        "local_series.from_power_series.compute",
        "local_series.to_power_series.compute",
    }
    for operation in operations.values():
        request = operation.request_type.model_validate_json(
            json.dumps(operation.examples[0].input)
        )
        operation.run(request)
