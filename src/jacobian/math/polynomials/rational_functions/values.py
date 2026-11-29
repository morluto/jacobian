"""Canonical coordinate maps over the rational-function field."""

from collections.abc import Iterator
from typing import Literal, Self

from pydantic import Field, model_validator

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS
from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.canonical import parse_canonical_integer
from jacobian.math.polynomials._retained_fields import sparse_fields
from jacobian.math.polynomials.values import (
    MAX_POLYNOMIAL_TERMS,
    MAX_POLYNOMIAL_VARIABLES,
    MAX_RATIONAL_FUNCTION_COEFFICIENT_DIGITS,
    MAX_RATIONAL_FUNCTION_REPRESENTATION_EXPONENT,
    MAX_RATIONAL_FUNCTION_TERMS,
    PolynomialVariable,
    RationalFunction,
)

MAX_RATIONAL_MAP_COMPONENTS = 4096
MAX_RATIONAL_MAP_SOURCE_TERMS = 65_536
MAX_RATIONAL_MAP_SOURCE_BITS = 8_388_608


def _raw_coefficient_bits(coefficient: object) -> int:
    if isinstance(coefficient, dict):
        bits = 0
        for key in ("num", "den"):
            component = coefficient.get(key)
            if isinstance(component, str):
                # Aggregate admission precedes validation of each fraction.
                # The shared codec can price decimals beyond the host's int limit.
                if len(component.removeprefix("-")) > MAX_CANONICAL_RATIONAL_DIGITS:
                    raise ValueError(
                        "rational-map coefficient exceeds the exact scalar codec"
                    )
                bits += abs(parse_canonical_integer(component)).bit_length() or 1
            elif type(component) is int:
                bits += max(1, abs(component).bit_length())
        return bits
    if hasattr(coefficient, "num") and hasattr(coefficient, "den"):
        numerator = coefficient.num
        denominator = coefficient.den
        if type(numerator) is int and type(denominator) is int:
            return abs(numerator).bit_length() + denominator.bit_length()
        return 0
    return 0


def _raw_polynomial_terms(polynomial: object) -> object:
    if isinstance(polynomial, dict):
        return polynomial.get("terms")
    if hasattr(polynomial, "terms"):
        return polynomial.terms
    return None


def _raw_polynomial_coefficient_bits(polynomial: object) -> Iterator[int]:
    terms = _raw_polynomial_terms(polynomial)
    if not isinstance(terms, (list, tuple)):
        return
    for term in terms:
        if isinstance(term, dict):
            yield _raw_coefficient_bits(term.get("coefficient"))
        elif hasattr(term, "coefficient"):
            yield _raw_coefficient_bits(term.coefficient)


def _reject_oversize_polynomial_terms(count: int) -> None:
    if count > MAX_POLYNOMIAL_TERMS:
        raise ValueError(
            "rational-map component polynomial exceeds the "
            f"{MAX_POLYNOMIAL_TERMS:,}-term source envelope"
        )


def _reject_oversize_aggregate_terms(total: int) -> None:
    if total > MAX_RATIONAL_MAP_SOURCE_TERMS:
        raise ValueError(
            "rational-map components exceed the 65,536-term source envelope"
        )


def _reject_oversize_map_components(components: object) -> None:
    if not isinstance(components, (list, tuple)):
        return
    if len(components) > MAX_RATIONAL_MAP_COMPONENTS:
        raise ValueError("rational map exceeds the component limit")
    total = 0
    bits = 0
    for component in components:
        polynomials: tuple[object, ...]
        if isinstance(component, RationalFunction):
            polynomials = (component.numerator, component.denominator)
        elif isinstance(component, dict):
            polynomials = (component.get("numerator"), component.get("denominator"))
        else:
            polynomials = ()
        for polynomial in polynomials:
            terms = _raw_polynomial_terms(polynomial)
            count = len(terms) if isinstance(terms, (list, tuple)) else 0
            _reject_oversize_polynomial_terms(count)
            total += count
            _reject_oversize_aggregate_terms(total)
        for polynomial in polynomials:
            for coefficient_bits in _raw_polynomial_coefficient_bits(polynomial):
                bits += coefficient_bits
                if bits > MAX_RATIONAL_MAP_SOURCE_BITS:
                    raise ValueError(
                        "rational-map components exceed the 8,388,608-bit source envelope"
                    )


class RationalFunctionMap(StrictModel):
    """A rational coordinate map on its common denominator-nonzero locus.

    Components correspond to the ordered target coordinates, and every
    component uses the complete ordered source axis. The common regular
    locus requires every supplied component denominator to be nonzero.
    This states no real-domain, injectivity or inverse-map claim. A future
    composition may retain a stricter construction locus separately from
    its normalized composite map.

    Parsing checks axes and structural field presentations. Consumers own
    admitted exact coprimality recognition of authored components.
    """

    source_variables: tuple[PolynomialVariable, ...] = Field(
        max_length=MAX_POLYNOMIAL_VARIABLES
    )
    target_coordinates: tuple[PolynomialVariable, ...] = Field(
        max_length=MAX_RATIONAL_MAP_COMPONENTS
    )
    components: tuple[RationalFunction, ...] = Field(
        max_length=MAX_RATIONAL_MAP_COMPONENTS,
        description=(
            "One rational function per target coordinate. Across all "
            "components the map has at most "
            f"{MAX_RATIONAL_MAP_SOURCE_TERMS:,} polynomial terms and "
            f"{MAX_RATIONAL_MAP_SOURCE_BITS:,} coefficient bits."
        ),
    )
    domain: Literal["COMMON_REGULAR_LOCUS"] = "COMMON_REGULAR_LOCUS"

    @model_validator(mode="before")
    @classmethod
    def require_aggregate_component_terms(cls, data: object) -> object:
        """Cap nested polynomial terms before constructing each component."""

        if isinstance(data, dict):
            _reject_oversize_map_components(data.get("components"))
        return canonicalize_json_containers(data)

    @model_validator(mode="after")
    def require_coordinate_axes(self) -> Self:
        if len(set(self.source_variables)) != len(self.source_variables):
            raise ValueError("rational-map source variables must be distinct")
        if len(set(self.target_coordinates)) != len(self.target_coordinates):
            raise ValueError("rational-map target coordinates must be distinct")
        if len(self.components) != len(self.target_coordinates):
            raise ValueError(
                "rational maps require one component per target coordinate"
            )
        if any(value.variables != self.source_variables for value in self.components):
            raise ValueError(
                "every rational-map component must retain the ordered source axis"
            )
        return self


def require_native_map(source: RationalFunctionMap) -> None:
    """Check retained structure without algebraic recognition or backend work."""
    if any(
        type(field) is not tuple
        for field in (
            source.source_variables,
            source.target_coordinates,
            source.components,
        )
    ):
        raise ValueError("rational-map axes and components must be canonical tuples")
    arity = len(source.source_variables)
    if (
        arity > MAX_POLYNOMIAL_VARIABLES
        or len(source.target_coordinates) > MAX_RATIONAL_MAP_COMPONENTS
    ):
        raise ValueError("rational-map axes exceed the representation bound")
    _reject_oversize_map_components(source.components)
    components = []
    for value in source.components:
        if (
            type(value) is not RationalFunction
            or type(value.variables) is not tuple
            or value.variables != source.source_variables
        ):
            raise ValueError(
                "rational-map components must be canonical rational functions on the source axis"
            )
        parts = {
            side: sparse_fields(
                polynomial,
                arity=arity,
                max_terms=MAX_RATIONAL_FUNCTION_TERMS,
                # The carrier separately bounds each coordinate's exponent.
                max_degree=arity * MAX_RATIONAL_FUNCTION_REPRESENTATION_EXPONENT,
                magnitude_limit=10**MAX_RATIONAL_FUNCTION_COEFFICIENT_DIGITS,
            )
            for side, polynomial in (
                ("numerator", value.numerator),
                ("denominator", value.denominator),
            )
        }
        components.append({**dict(value), **parts})
    RationalFunctionMap.model_validate(
        {**dict(source), "components": tuple(components)}, strict=True
    )


__all__ = ["RationalFunctionMap"]
