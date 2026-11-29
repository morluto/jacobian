"""Bound and decode retained native source fields before root-box claim replay."""

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.analysis.intervals import ClosedRationalInterval, RationalBox
from jacobian.math.polynomials._retained_fields import (
    RetainedValueLimitError,
    rational_fields,
    sparse_fields,
)
from jacobian.math.polynomials.maps.values import (
    MAX_MAP_COEFFICIENT_DIGITS,
    RationalPolynomialMap,
)
from jacobian.math.polynomials.values import (
    RationalPolynomial,
)

from ._models import (
    MAX_ROOT_BOX_AGGREGATE_TERMS,
    MAX_ROOT_BOX_COMPONENT_TERMS,
    MAX_ROOT_BOX_DIMENSION,
    MAX_ROOT_BOX_ENDPOINT_DIGITS,
    MAX_ROOT_BOX_TOTAL_DEGREE,
)


def _refusal(message: str) -> OperationResourceAdmissionError:
    return OperationResourceAdmissionError(
        location=("polynomial_map", "box"),
        code="polynomial.root_box_admission",
        message=message,
    )


def _valid_axis(axis: tuple[str, ...], order: int) -> bool:
    return (
        type(axis) is tuple
        and len(axis) == order
        and all(type(name) is str and len(name) <= 32 for name in axis)
    )


def _polynomial_fields(
    polynomial: RationalPolynomial, axis: tuple[str, ...], remaining_terms: int
) -> dict[str, object]:
    if (
        type(polynomial) is not RationalPolynomial
        or type(polynomial.domain) is not str
        or polynomial.domain != "QQ"
        or not _valid_axis(polynomial.variables, len(axis))
        or polynomial.variables != axis
    ):
        raise ValueError("invalid retained polynomial ring")
    return {
        "domain": "QQ",
        "variables": axis,
        "polynomial": sparse_fields(
            polynomial.polynomial,
            arity=len(axis),
            max_terms=min(remaining_terms, MAX_ROOT_BOX_COMPONENT_TERMS),
            max_degree=MAX_ROOT_BOX_TOTAL_DEGREE,
            magnitude_limit=10**MAX_MAP_COEFFICIENT_DIGITS,
        ),
    }


def root_box_verification_source(
    system: RationalPolynomialMap, box: RationalBox
) -> tuple[RationalPolynomialMap, RationalBox] | None:
    """Rebuild the supplied fields without letting nested model instances bypass validation."""
    try:
        if type(system) is not RationalPolynomialMap or type(box) is not RationalBox:
            return None
        axis = system.input_variables
        if type(axis) is not tuple:
            return None
        order = len(axis)
        if order > MAX_ROOT_BOX_DIMENSION:
            raise _refusal("retained root-box system exceeds the dimension bound")
        if (
            not _valid_axis(axis, order)
            or type(system.output_polynomials) is not tuple
            or len(system.output_polynomials) != order
        ):
            return None
        if (
            type(box.domain) is not str
            or box.domain != "QQ"
            or not _valid_axis(box.variables, order)
            or box.variables != axis
            or type(box.intervals) is not tuple
            or len(box.intervals) != order
        ):
            return None
        total_terms = 0
        equations = []
        for equation in system.output_polynomials:
            fields = _polynomial_fields(
                equation, axis, MAX_ROOT_BOX_AGGREGATE_TERMS - total_terms
            )
            total_terms += len(equation.polynomial.terms)
            equations.append(fields)
        intervals = []
        for interval in box.intervals:
            if type(interval) is not ClosedRationalInterval:
                return None
            intervals.append(
                {
                    "lower": rational_fields(
                        interval.lower, 10**MAX_ROOT_BOX_ENDPOINT_DIGITS
                    ),
                    "upper": rational_fields(
                        interval.upper, 10**MAX_ROOT_BOX_ENDPOINT_DIGITS
                    ),
                }
            )
        return (
            RationalPolynomialMap.model_validate(
                {"input_variables": axis, "output_polynomials": tuple(equations)},
                strict=True,
            ),
            RationalBox.model_validate(
                {"domain": "QQ", "variables": axis, "intervals": tuple(intervals)},
                strict=True,
            ),
        )
    except RetainedValueLimitError as exc:
        raise _refusal(str(exc)) from exc
    except OperationResourceAdmissionError:
        raise
    except (AttributeError, ValueError):
        return None
