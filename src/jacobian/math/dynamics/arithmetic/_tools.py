"""Arithmetic dynamics operation declarations."""

from typing import Any, NoReturn

from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    MathTool,
    OperationDomainValidationError,
    OperationExample,
    OperationResourceAdmissionError,
)
from jacobian.math.dynamics.arithmetic._models import (
    MAX_DEGREE,
    CriticalPointsRequest,
    CriticalPointsResult,
    CycleMultiplierRequest,
    CycleMultiplierResult,
    DynatomicPolynomialRequest,
    DynatomicPolynomialResult,
    FiniteFieldMapRequest,
    FiniteFieldMapResult,
    MapIterateRequest,
    MapIterateResult,
    OrbitPrefixRequest,
    OrbitPrefixResult,
    OrbitRepeatEvidence,
    _ArithmeticInputError,
    _ArithmeticResourceError,
    _validation_code,
)
from jacobian.math.dynamics.arithmetic.operations import (
    critical_points,
    cycle_multiplier,
    dynatomic_polynomial,
    finite_field_functional_graph,
    iterate_polynomial,
    orbit_prefix,
    polynomial_from_coefficients,
)
from jacobian.math.finite_fields.operations import (
    finite_polynomial,
    finite_polynomial_map,
)
from jacobian.math.finite_fields.values import (
    FiniteFieldElement,
    FiniteFieldPresentation,
)


def _translate_value_error(
    exc: ValueError, location: tuple[str | int, ...]
) -> NoReturn:
    error_type = (
        OperationResourceAdmissionError
        if isinstance(exc, _ArithmeticResourceError)
        else OperationDomainValidationError
    )
    raise error_type(
        location=location,
        code=f"arithmetic_dynamics.{_validation_code(str(exc))}",
        message=str(exc),
    ) from exc


def _polynomial_example(coefficients: tuple[int, ...]) -> dict[str, Any]:
    return polynomial_from_coefficients(coefficients).model_dump(mode="json")


def _finite_map_example(prime: int, coefficients: tuple[int, ...]) -> dict[str, Any]:
    presentation = FiniteFieldPresentation(
        characteristic=prime, modulus_coefficients=(0, 1), generator="x"
    )
    polynomial = finite_polynomial(
        presentation,
        tuple(
            FiniteFieldElement(
                presentation=presentation, coordinates=(coefficient % prime,)
            )
            for coefficient in coefficients
        ),
        variable="x",
    )
    return finite_polynomial_map(polynomial).model_dump(mode="json")


def compute_map_iterate(request: MapIterateRequest) -> MapIterateResult:
    try:
        result = iterate_polynomial(request.polynomial, request.n)
    except _ArithmeticInputError as exc:
        location = ("polynomial",) if "polynomial" in str(exc) else ("n",)
        _translate_value_error(exc, location)
    return MapIterateResult._from_kernel(
        source_polynomial=request.polynomial,
        n=request.n,
        polynomial=result,
        degree=0
        if not result.polynomial.terms
        else max(term.exponents[0] for term in result.polynomial.terms),
    )


def compute_orbit_prefix(request: OrbitPrefixRequest) -> OrbitPrefixResult:
    try:
        result = orbit_prefix(request.polynomial, request.start, request.max_steps)
    except _ArithmeticInputError as exc:
        location = ("start",) if "orbit start" in str(exc) else ("polynomial",)
        _translate_value_error(exc, location)
    evidence = result.repeat
    repeat = (
        None
        if evidence is None
        else OrbitRepeatEvidence(
            first_seen_index=evidence.first_seen_index,
            repeated_at_index=evidence.repeated_at_index,
            preperiod=evidence.preperiod,
            period=evidence.period,
        )
    )
    return OrbitPrefixResult._from_kernel(
        source_polynomial=request.polynomial,
        start=request.start,
        requested_steps=result.requested_steps,
        orbit=tuple(CanonicalRational.from_fraction(value) for value in result.orbit),
        termination=result.termination,
        repeat=repeat,
    )


def compute_dynatomic_polynomial(
    request: DynatomicPolynomialRequest,
) -> DynatomicPolynomialResult:
    try:
        result = dynatomic_polynomial(request.polynomial, request.n)
    except _ArithmeticInputError as exc:
        location = ("polynomial",) if "polynomial" in str(exc) else ("n",)
        _translate_value_error(exc, location)
    return DynatomicPolynomialResult._from_kernel(
        source_polynomial=request.polynomial,
        n=request.n,
        polynomial=result,
        degree=0
        if not result.polynomial.terms
        else max(term.exponents[0] for term in result.polynomial.terms),
    )


def compute_cycle_multiplier(
    request: CycleMultiplierRequest,
) -> CycleMultiplierResult:
    try:
        multiplier = cycle_multiplier(request.polynomial, request.cycle)
    except _ArithmeticInputError as exc:
        location = ("cycle",) if "cycle" in str(exc) else ("polynomial",)
        _translate_value_error(exc, location)
    return CycleMultiplierResult._from_kernel(
        source_polynomial=request.polynomial,
        cycle=request.cycle,
        multiplier=multiplier,
    )


def compute_critical_points(
    request: CriticalPointsRequest,
) -> CriticalPointsResult:
    try:
        return critical_points(request.polynomial)
    except _ArithmeticInputError as exc:
        _translate_value_error(exc, ("polynomial",))


def compute_finite_field_map(request: FiniteFieldMapRequest) -> FiniteFieldMapResult:
    polynomial_map = request.polynomial_map
    if (
        polynomial_map.domain != polynomial_map.codomain
        or polynomial_map.polynomial.variable != "x"
        or polynomial_map.domain.degree != 1
    ):
        _translate_value_error(
            ValueError("finite-field map must be a prime-field univariate map"),
            ("polynomial_map",),
        )
    if len(polynomial_map.polynomial.coefficients) > MAX_DEGREE + 1:
        _translate_value_error(
            ValueError("polynomial must have between 1 and 31 coefficients"),
            ("polynomial_map",),
        )
    values: list[int] = []
    for coefficient in polynomial_map.polynomial.coefficients:
        values.append(coefficient.coordinates[0])
    try:
        graph = finite_field_functional_graph(
            tuple(values), polynomial_map.domain.characteristic
        )
    except _ArithmeticInputError as exc:
        _translate_value_error(exc, ("polynomial_map",))
    return FiniteFieldMapResult._from_kernel(
        polynomial_map=polynomial_map,
        edges=graph.edges,
        cycles=graph.cycles,
        tail_lengths=graph.tail_lengths,
    )


def verify_finite_field_map(claim: FiniteFieldMapResult) -> bool:
    try:
        expected = compute_finite_field_map(
            FiniteFieldMapRequest(polynomial_map=claim.polynomial_map)
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


def verify_map_iterate(claim: MapIterateResult) -> bool:
    try:
        expected = compute_map_iterate(
            MapIterateRequest(polynomial=claim.source_polynomial, n=claim.n)
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


def verify_orbit_prefix(claim: OrbitPrefixResult) -> bool:
    try:
        expected = compute_orbit_prefix(
            OrbitPrefixRequest(
                polynomial=claim.source_polynomial,
                start=claim.start,
                max_steps=claim.requested_steps,
            )
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


def verify_dynatomic_polynomial(claim: DynatomicPolynomialResult) -> bool:
    try:
        expected = compute_dynatomic_polynomial(
            DynatomicPolynomialRequest(polynomial=claim.source_polynomial, n=claim.n)
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


def verify_cycle_multiplier(claim: CycleMultiplierResult) -> bool:
    try:
        expected = compute_cycle_multiplier(
            CycleMultiplierRequest(
                polynomial=claim.source_polynomial, cycle=claim.cycle
            )
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


def verify_critical_points(claim: CriticalPointsResult) -> bool:
    try:
        expected = compute_critical_points(
            CriticalPointsRequest(polynomial=claim.source_polynomial)
        )
    except OperationResourceAdmissionError:
        raise
    except (ValidationError, OperationDomainValidationError):
        return False
    return claim == expected


TOOLS: tuple[MathTool[Any, Any], ...] = (
    MathTool(
        operation_id="arithmetic_dynamics.map.iterate.compute",
        title="Compute the n-th iterate of a polynomial map",
        description="Compute phi^n by exact polynomial composition. "
        "Phi^0 is the identity; coefficients are low-to-high.",
        request_type=MapIterateRequest,
        result_type=MapIterateResult,
        run=compute_map_iterate,
        tags=("arithmetic-dynamics", "polynomial", "exact"),
        examples=(
            OperationExample(
                name="f_x_squared_plus_1_iterate_2",
                description="Compute f^2 for f(x)=x^2+1; n must be non-negative.",
                input={
                    "polynomial": _polynomial_example((1, 0, 1)),
                    "n": 2,
                },
            ),
        ),
    ),
    MathTool(
        operation_id="arithmetic_dynamics.point.orbit.compute",
        title="Compute orbit prefix of a point",
        description="Compute P, f(P), ..., f^N(P) for a polynomial map and detect "
        "the first repeat if one occurs within the prefix. A repeat includes "
        "typed preperiod/period evidence; exhausting a step or output bound is "
        "explicitly truncated and makes no eventual-behavior claim.",
        request_type=OrbitPrefixRequest,
        result_type=OrbitPrefixResult,
        run=compute_orbit_prefix,
        tags=("arithmetic-dynamics", "orbit", "exact"),
        examples=(
            OperationExample(
                name="orbit_of_0_under_x2",
                description="Orbit of 0 under f(x)=x^2 for 5 steps; "
                "start must be a rational number.",
                input={
                    "polynomial": _polynomial_example((0, 0, 1)),
                    "start": {"num": "0", "den": "1"},
                    "max_steps": 5,
                },
            ),
        ),
    ),
    MathTool(
        operation_id="arithmetic_dynamics.dynatomic_polynomial.compute",
        title="Compute the n-th dynatomic polynomial",
        description="Compute the Mobius-normalized formal-period polynomial "
        "Phi*_n(x) = product_{d|n} (f^d(x)-x)^{mu(n/d)} for a "
        "degree-at-least-two map, using exact polynomial division.",
        request_type=DynatomicPolynomialRequest,
        result_type=DynatomicPolynomialResult,
        run=compute_dynatomic_polynomial,
        tags=("arithmetic-dynamics", "dynatomic", "exact"),
        examples=(
            OperationExample(
                name="dynatomic_n1_x2",
                description="Dynatomic polynomial for n=1 of f(x)=x^2; n must be at least 1.",
                input={
                    "polynomial": _polynomial_example((0, 0, 1)),
                    "n": 1,
                },
            ),
        ),
    ),
    MathTool(
        operation_id="arithmetic_dynamics.cycle.multiplier.compute",
        title="Compute the multiplier of a periodic cycle",
        description="Compute the product of f'(P_i) over all cycle points, "
        "giving the exact multiplier of a periodic cycle. The request is "
        "accepted only when the distinct points follow the map in order.",
        request_type=CycleMultiplierRequest,
        result_type=CycleMultiplierResult,
        run=compute_cycle_multiplier,
        tags=("arithmetic-dynamics", "cycle", "multiplier", "exact"),
        examples=(
            OperationExample(
                name="multiplier_fixed_0_x2",
                description="Multiplier of the fixed point 0 under f(x)=x^2; "
                "cycle points must be rational.",
                input={
                    "polynomial": _polynomial_example((0, 0, 1)),
                    "cycle": [{"num": "0", "den": "1"}],
                },
            ),
        ),
    ),
    MathTool(
        operation_id="arithmetic_dynamics.critical_points.compute",
        title="Compute the exact finite critical divisor of a polynomial map",
        description=(
            "Factor f' exactly over QQ into monic irreducible factors with "
            "multiplicities and exact degree data. The result carries the "
            "derivative, the factorization profile, the multiplicity total "
            "deg f' = d - 1, the exact finite critical multiplier f'(c) = 0, and "
            "a flag that infinity is critical exactly when d >= 2. This is an "
            "exact factorization profile, not approximate algebraic roots."
        ),
        request_type=CriticalPointsRequest,
        result_type=CriticalPointsResult,
        run=compute_critical_points,
        tags=("arithmetic-dynamics", "critical-points", "exact"),
        discovery_terms=("critical points", "ramification", "critical divisor"),
        examples=(
            OperationExample(
                name="cubic_two_critical_points",
                description=(
                    "Critical points of f(x)=x^3-3x; f'=3(x-1)(x+1) has two "
                    "distinct roots, each of multiplicity one."
                ),
                input={"polynomial": _polynomial_example((0, -3, 0, 1))},
            ),
        ),
    ),
    MathTool(
        operation_id="arithmetic_dynamics.finite_field.functional_graph.compute",
        title="Compute functional graph of a polynomial map over GF(p)",
        description="Compute the complete functional graph of a polynomial map "
        "over a finite field, including cycles, tail lengths, and "
        "all edges.",
        request_type=FiniteFieldMapRequest,
        result_type=FiniteFieldMapResult,
        run=compute_finite_field_map,
        tags=("arithmetic-dynamics", "finite-field", "exact"),
        examples=(
            OperationExample(
                name="x2_mod_5",
                description="Functional graph of x^2 over GF(5); prime must be a prime number.",
                input={"polynomial_map": _finite_map_example(5, (0, 0, 1))},
            ),
        ),
    ),
)


__all__ = [
    "TOOLS",
    "compute_critical_points",
    "compute_cycle_multiplier",
    "compute_dynatomic_polynomial",
    "compute_finite_field_map",
    "compute_map_iterate",
    "compute_orbit_prefix",
    "verify_critical_points",
    "verify_cycle_multiplier",
    "verify_dynatomic_polynomial",
    "verify_finite_field_map",
    "verify_map_iterate",
    "verify_orbit_prefix",
]
