"""Exact local real-root certification for rational polynomial systems."""

from __future__ import annotations

from fractions import Fraction

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._claim_comparison import matches_computed_value
from jacobian.math.analysis.intervals import ClosedRationalInterval, RationalBox
from jacobian.math.matrices.values import rational_matrix_from_fractions
from jacobian.math.polynomials.intervals._kernel import natural_interval_extension
from jacobian.math.polynomials.intervals._models import (
    _require_enclosure_preflight,
)
from jacobian.math.polynomials.maps._models import VariablePoint
from jacobian.math.polynomials.maps.operations import jacobian_matrix
from jacobian.math.polynomials.maps.values import RationalPolynomialMap
from jacobian.math.polynomials.values import RationalPolynomial

from ._kernel import (
    ComponentExclusionKernelResult,
    KrawczykKernelData,
    KrawczykKernelResult,
    MidpointKernelData,
    RootBoxKernelBudgetError,
    SingularMidpointKernelResult,
    certify_root_box_kernel,
)
from ._models import (
    MAX_ROOT_BOX_AGGREGATE_TERMS,
    MAX_ROOT_BOX_COMPONENT_TERMS,
    MAX_ROOT_BOX_DIMENSION,
    MAX_ROOT_BOX_ENCLOSURE_DIGITS,
    MAX_ROOT_BOX_ENDPOINT_DIGITS,
    MAX_ROOT_BOX_INTERMEDIATE_DIGITS,
    MAX_ROOT_BOX_POINT_VALUE_DIGITS,
    MAX_ROOT_BOX_TOTAL_DEGREE,
    PolynomialSystemRootBoxResult,
    RootBoxCertifiedUniqueNonsingular,
    RootBoxComponentExclusion,
    RootBoxConclusion,
    RootBoxInconclusiveKrawczykAttempt,
    RootBoxJacobianEnclosure,
    RootBoxKrawczykDisjointness,
    RootBoxKrawczykEvidence,
    RootBoxMidpointData,
    RootBoxNoRoot,
    RootBoxSingularMidpointAttempt,
    RootBoxUnknown,
)
from ._source import root_box_verification_source

type _PreparedRootBox = ComponentExclusionKernelResult | MidpointKernelData


def _domain_error(message: str) -> OperationDomainValidationError:
    return OperationDomainValidationError(
        location=("polynomial_map", "box"),
        code="polynomial.root_box_admission",
        message=message,
    )


def _resource_error(message: str) -> OperationResourceAdmissionError:
    return OperationResourceAdmissionError(
        location=("polynomial_map", "box"),
        code="polynomial.root_box_admission",
        message=message,
    )


def _total_degree(polynomial: RationalPolynomial) -> int:
    return max(
        (sum(term.exponents) for term in polynomial.polynomial.terms),
        default=0,
    )


def _center_values(box: RationalBox) -> tuple[Fraction, ...]:
    return tuple(
        (interval.lower.as_fraction() + interval.upper.as_fraction()) / 2
        for interval in box.intervals
    )


def _point_box(box: RationalBox, point: tuple[Fraction, ...]) -> RationalBox:
    return RationalBox(
        domain=box.domain,
        variables=box.variables,
        intervals=tuple(
            ClosedRationalInterval(
                lower=CanonicalRational.from_fraction(value),
                upper=CanonicalRational.from_fraction(value),
            )
            for value in point
        ),
    )


def _admit_source_shape(
    polynomial_map: RationalPolynomialMap, box: RationalBox
) -> None:
    order = len(polynomial_map.input_variables)
    if order > MAX_ROOT_BOX_DIMENSION:
        raise _resource_error(
            f"root-box systems are limited to dimension {MAX_ROOT_BOX_DIMENSION}"
        )
    if len(polynomial_map.output_polynomials) != order:
        raise _domain_error("root-box certification requires a square system")
    if box.domain != "QQ" or box.variables != polynomial_map.input_variables:
        raise _domain_error(
            "root box must use the polynomial system's complete ordered axis and QQ parent"
        )
    aggregate_terms = sum(
        len(polynomial.polynomial.terms)
        for polynomial in polynomial_map.output_polynomials
    )
    if aggregate_terms > MAX_ROOT_BOX_AGGREGATE_TERMS:
        raise _resource_error(
            "root-box system exceeds the "
            f"{MAX_ROOT_BOX_AGGREGATE_TERMS}-term aggregate budget"
        )
    for polynomial in polynomial_map.output_polynomials:
        if polynomial.domain != box.domain or polynomial.variables != box.variables:
            raise _domain_error(
                "all system components must use the retained ordered axis and QQ parent"
            )
        if len(polynomial.polynomial.terms) > MAX_ROOT_BOX_COMPONENT_TERMS:
            raise _resource_error(
                "root-box component exceeds the "
                f"{MAX_ROOT_BOX_COMPONENT_TERMS}-term budget"
            )
        if _total_degree(polynomial) > MAX_ROOT_BOX_TOTAL_DEGREE:
            raise _resource_error(
                f"root-box component exceeds total degree {MAX_ROOT_BOX_TOTAL_DEGREE}"
            )
    for variable, interval in zip(box.variables, box.intervals, strict=True):
        for endpoint in (interval.lower, interval.upper):
            try:
                require_bounded_rational(
                    endpoint,
                    max_digits=MAX_ROOT_BOX_ENDPOINT_DIGITS,
                    label=f"root-box {variable} endpoint",
                )
            except ValueError as exc:
                raise _resource_error(str(exc)) from exc


def _admitted_enclosure(
    polynomial: RationalPolynomial,
    box: RationalBox,
    *,
    label: str,
    result_digits: int,
) -> tuple[Fraction, Fraction]:
    # The shared preflight now checks only size and exact arithmetic growth.
    try:
        growth = _require_enclosure_preflight(polynomial, box)
    except ValueError as exc:
        raise _resource_error(str(exc)) from exc
    if max(growth.result_numerator_digits, growth.result_denominator_digits) > (
        result_digits
    ):
        raise _resource_error(
            f"{label} interval enclosure exceeds the "
            f"{result_digits:,}-digit result bound"
        )
    if growth.intermediate_digits > MAX_ROOT_BOX_INTERMEDIATE_DIGITS:
        raise _resource_error(
            f"{label} interval enclosure exceeds the "
            f"{MAX_ROOT_BOX_INTERMEDIATE_DIGITS:,}-digit intermediate bound"
        )
    enclosure = natural_interval_extension(polynomial, box)
    return enclosure.lower.as_fraction(), enclosure.upper.as_fraction()


def _bounded_component_exclusion(
    polynomial_map: RationalPolynomialMap,
    box: RationalBox,
) -> ComponentExclusionKernelResult | None:
    """Return any cheap exact component exclusion without making it mandatory."""

    for component_index, polynomial in enumerate(polynomial_map.output_polynomials):
        try:
            enclosure = _admitted_enclosure(
                polynomial,
                box,
                label="system component",
                result_digits=MAX_ROOT_BOX_ENCLOSURE_DIGITS,
            )
        except OperationResourceAdmissionError:
            # A component range is only a presolve. The Krawczyk attempt does
            # not need F(X), so an expensive range must not reject an otherwise
            # admissible midpoint/Jacobian computation.
            continue
        if enclosure[1] < 0 or enclosure[0] > 0:
            return ComponentExclusionKernelResult(
                component_index=component_index,
                enclosure=enclosure,
            )
    return None


def _prepare_root_box(
    polynomial_map: RationalPolynomialMap, box: RationalBox
) -> _PreparedRootBox:
    _admit_source_shape(polynomial_map, box)
    component_exclusion = _bounded_component_exclusion(polynomial_map, box)
    if component_exclusion is not None:
        return component_exclusion

    jacobian = jacobian_matrix(polynomial_map)
    center = _center_values(box)
    center_box = _point_box(box, center)
    value_at_center = tuple(
        _admitted_enclosure(
            polynomial,
            center_box,
            label="system component midpoint value",
            result_digits=MAX_ROOT_BOX_POINT_VALUE_DIGITS,
        )[0]
        for polynomial in polynomial_map.output_polynomials
    )
    jacobian_at_center_flat = tuple(
        _admitted_enclosure(
            polynomial,
            center_box,
            label="Jacobian midpoint value",
            result_digits=MAX_ROOT_BOX_POINT_VALUE_DIGITS,
        )[0]
        for row in jacobian.matrix.entries
        for polynomial in row
    )
    jacobian_enclosure_flat = tuple(
        _admitted_enclosure(
            polynomial,
            box,
            label="Jacobian entry",
            result_digits=MAX_ROOT_BOX_ENCLOSURE_DIGITS,
        )
        for row in jacobian.matrix.entries
        for polynomial in row
    )
    order = len(polynomial_map.input_variables)
    output_count = len(polynomial_map.output_polynomials)
    jacobian_at_center = tuple(
        jacobian_at_center_flat[row * order : (row + 1) * order]
        for row in range(output_count)
    )
    return MidpointKernelData(
        center=center,
        value_at_center=value_at_center,
        jacobian_at_center=jacobian_at_center,
        jacobian_enclosure=tuple(
            jacobian_enclosure_flat[row * order : (row + 1) * order]
            for row in range(output_count)
        ),
    )


def _wire_interval(interval: tuple[Fraction, Fraction]) -> ClosedRationalInterval:
    return ClosedRationalInterval(
        lower=CanonicalRational.from_fraction(interval[0]),
        upper=CanonicalRational.from_fraction(interval[1]),
    )


def _wire_midpoint_data(
    variables: tuple[str, ...],
    data: MidpointKernelData,
) -> RootBoxMidpointData:
    return RootBoxMidpointData(
        center=VariablePoint(
            variables=variables,
            values=tuple(
                CanonicalRational.from_fraction(value) for value in data.center
            ),
        ),
        value_at_center=tuple(
            CanonicalRational.from_fraction(value) for value in data.value_at_center
        ),
        jacobian_at_center=rational_matrix_from_fractions(data.jacobian_at_center),
        jacobian_enclosure=RootBoxJacobianEnclosure(
            entries=tuple(
                tuple(_wire_interval(interval) for interval in row)
                for row in data.jacobian_enclosure
            )
        ),
    )


def _wire_krawczyk_evidence(
    variables: tuple[str, ...],
    data: KrawczykKernelData,
) -> RootBoxKrawczykEvidence:
    midpoint = _wire_midpoint_data(variables, data)
    return RootBoxKrawczykEvidence(
        center=midpoint.center,
        value_at_center=midpoint.value_at_center,
        jacobian_at_center=midpoint.jacobian_at_center,
        jacobian_enclosure=midpoint.jacobian_enclosure,
        preconditioner=rational_matrix_from_fractions(data.preconditioner),
        krawczyk_image=RationalBox(
            variables=variables,
            intervals=tuple(
                _wire_interval(interval) for interval in data.krawczyk_image
            ),
        ),
    )


def certify_real_root_box(
    polynomial_map: RationalPolynomialMap,
    box: RationalBox,
) -> PolynomialSystemRootBoxResult:
    """Certify a unique nonsingular real zero, exclusion, or non-conclusion."""
    prepared = _prepare_root_box(polynomial_map, box)
    try:
        kernel_result = certify_root_box_kernel(
            box,
            prepared,
        )
    except RootBoxKernelBudgetError as exc:
        raise OperationResourceAdmissionError(
            location=("polynomial_map", "box"),
            code="polynomial.root_box_intermediate_bound",
            message=str(exc),
        ) from exc

    variables = polynomial_map.input_variables
    conclusion: RootBoxConclusion
    if isinstance(kernel_result, ComponentExclusionKernelResult):
        conclusion = RootBoxNoRoot(
            evidence=RootBoxComponentExclusion(
                component_index=kernel_result.component_index,
                enclosure=_wire_interval(kernel_result.enclosure),
            )
        )
    elif isinstance(kernel_result, SingularMidpointKernelResult):
        conclusion = RootBoxUnknown(
            attempt=RootBoxSingularMidpointAttempt(
                data=_wire_midpoint_data(variables, kernel_result.data)
            )
        )
    elif isinstance(kernel_result, KrawczykKernelResult):
        evidence = _wire_krawczyk_evidence(variables, kernel_result.evidence)
        if kernel_result.status == "CERTIFIED_UNIQUE_NONSINGULAR":
            conclusion = RootBoxCertifiedUniqueNonsingular(evidence=evidence)
        elif kernel_result.status == "NO_ROOT_KRAWCZYK":
            conclusion = RootBoxNoRoot(
                evidence=RootBoxKrawczykDisjointness(evidence=evidence)
            )
        else:
            conclusion = RootBoxUnknown(
                attempt=RootBoxInconclusiveKrawczykAttempt(evidence=evidence)
            )
    else:
        raise RuntimeError("unknown root-box kernel outcome")
    return PolynomialSystemRootBoxResult._from_kernel(
        polynomial_map=polynomial_map,
        box=box,
        conclusion=conclusion,
    )


def verify_real_root_box(claim: PolynomialSystemRootBoxResult) -> bool:
    """Recompute and verify the retained root-box conclusion."""

    if (
        type(claim) is not PolynomialSystemRootBoxResult
        or not {"polynomial_map", "box", "conclusion"} <= vars(claim).keys()
    ):
        return False
    source = root_box_verification_source(claim.polynomial_map, claim.box)
    if source is None:
        return False
    try:
        expected = certify_real_root_box(*source)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False
    return matches_computed_value(expected.conclusion, claim.conclusion)


__all__ = ["certify_real_root_box", "verify_real_root_box"]
