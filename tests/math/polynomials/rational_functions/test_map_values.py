"""Shared representation and parse-work admission for rational coordinate maps."""

import json

import pytest
from pydantic import ValidationError

from jacobian.math.polynomials.rational_functions.values import (
    MAX_RATIONAL_MAP_SOURCE_BITS,
    MAX_RATIONAL_MAP_SOURCE_TERMS,
    RationalFunctionMap,
)
from jacobian.math.polynomials.values import MAX_POLYNOMIAL_TERMS


def test_per_polynomial_source_terms_are_capped_before_coefficient_scan() -> None:
    term = {"coefficient": {"num": "1", "den": "1"}, "exponents": [0]}
    with pytest.raises(ValidationError, match=f"{MAX_POLYNOMIAL_TERMS:,}-term"):
        RationalFunctionMap.model_validate(
            {
                "source_variables": ["x"],
                "target_coordinates": ["y"],
                "components": [
                    {
                        "variables": ["x"],
                        "numerator": {"terms": [term] * (MAX_POLYNOMIAL_TERMS + 1)},
                        "denominator": {
                            "terms": [
                                {
                                    "coefficient": {"num": "1", "den": "1"},
                                    "exponents": [0],
                                }
                            ]
                        },
                    }
                ],
            }
        )
    term = {"coefficient": {"num": "1", "den": "1"}, "exponents": [0]}
    component = {
        "variables": ["x"],
        "numerator": {"terms": [term] * 256},
        "denominator": {"terms": [term] * 256},
    }
    with pytest.raises(
        ValidationError, match=f"{MAX_RATIONAL_MAP_SOURCE_TERMS:,}-term"
    ):
        RationalFunctionMap.model_validate(
            {
                "source_variables": ["x"],
                "target_coordinates": [f"y{i}" for i in range(200)],
                "components": [component] * 200,
            }
        )


def test_aggregate_source_digits_are_capped_before_component_parse() -> None:
    coefficient = {"num": "1" + "0" * 199, "den": "1"}
    term = {"coefficient": coefficient, "exponents": [0]}
    component = {
        "variables": ["x"],
        "numerator": {"terms": [term] * 256},
        "denominator": {
            "terms": [{"coefficient": {"num": "1", "den": "1"}, "exponents": [0]}]
        },
    }
    with pytest.raises(ValidationError, match=f"{MAX_RATIONAL_MAP_SOURCE_BITS:,}-bit"):
        RationalFunctionMap.model_validate(
            {
                "source_variables": ["x"],
                "target_coordinates": [f"y{i}" for i in range(65)],
                "components": [component] * 65,
            }
        )


@pytest.mark.parametrize("digits", (128, 129, 5001))
def test_rational_map_individual_coefficient_height(digits: int) -> None:
    source = {
        "source_variables": ["x"],
        "target_coordinates": ["y"],
        "components": [
            {
                "variables": ["x"],
                "numerator": {
                    "terms": [
                        {
                            "coefficient": {
                                "num": "1" + "0" * (digits - 1),
                                "den": "1",
                            },
                            "exponents": [1],
                        },
                    ]
                },
                "denominator": {
                    "terms": [
                        {"coefficient": {"num": "1", "den": "1"}, "exponents": [0]},
                    ]
                },
            },
        ],
    }
    if digits == 128:
        restored = RationalFunctionMap.model_validate_json(
            json.dumps(source), strict=True
        )
        (coefficient,) = (
            term.coefficient for term in restored.components[0].numerator.terms
        )
        assert coefficient.as_integer_ratio() == (10**127, 1)
    else:
        with pytest.raises(ValidationError, match="128-digit bound"):
            RationalFunctionMap.model_validate_json(json.dumps(source), strict=True)


def test_map_preflight_stops_parsing_coefficients_when_aggregate_work_is_exhausted() -> (
    None
):
    term = {"coefficient": {"num": "1" + "0" * 32767, "den": "1"}, "exponents": [0]}
    unsupported = {"coefficient": {"num": "invalid", "den": "1"}, "exponents": [0]}
    unit = {"coefficient": {"num": "1", "den": "1"}, "exponents": [0]}
    source = {
        "source_variables": ["x"],
        "target_coordinates": ["y"],
        "components": [
            {
                "variables": ["x"],
                "numerator": {"terms": [term] * 100 + [unsupported]},
                "denominator": {"terms": [unit]},
            }
        ],
    }
    with pytest.raises(ValidationError, match=f"{MAX_RATIONAL_MAP_SOURCE_BITS:,}-bit"):
        RationalFunctionMap.model_validate(source)
