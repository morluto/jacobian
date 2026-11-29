"""Native exact operations for affine maps of standard real tori."""

from __future__ import annotations

from fractions import Fraction
from math import gcd

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry.affine_tori._bounds import (
    begin_affine_torus_deadline,
    build_affine_torus_plan,
    require_affine_torus_deadline,
)
from jacobian.math.geometry.affine_tori._flint_process import compute_fixed_locus_kernel
from jacobian.math.geometry.affine_tori._kernel_types import (
    EmptyFixedLocusKernel,
    NonemptyFixedLocusKernel,
)
from jacobian.math.geometry.affine_tori._models import (
    AffineTorusFixedLocusResult,
    EmptyAffineTorusFixedLocus,
    NonemptyAffineTorusFixedLocus,
)
from jacobian.math.geometry.affine_tori.values import (
    MAX_AFFINE_TORUS_DIMENSION,
    ConnectedSubtorusParameterization,
    FiniteTorusComponentPresentation,
    IntegralTorusCharacter,
    RationalAffineTorusMap,
    RationalTorusCosetFamily,
    RationalTorusPoint,
    StandardRealTorus,
)
from jacobian.math.matrices.values import IntegerMatrix


def verify_integral_torus_character(character: IntegralTorusCharacter) -> bool:
    """Verify the primitive-domain claim of a source-bound character."""
    try:
        values = character.coefficients
        if (
            type(character) is not IntegralTorusCharacter
            or type(character.torus) is not StandardRealTorus
            or type(character.torus.dimension) is not int
            or not 0 <= character.torus.dimension <= MAX_AFFINE_TORUS_DIMENSION
            or type(values) is not tuple
            or len(values) != character.torus.dimension
        ):
            return False
        divisor = 0
        for value in values:
            if type(value) is not int:
                return False
            divisor = gcd(divisor, abs(value))
        return divisor == 1
    except (AttributeError, TypeError, ValueError):
        return False


def _integer_matrix(
    entries: tuple[tuple[int, ...], ...], *, rows: int, columns: int
) -> IntegerMatrix:
    return IntegerMatrix(
        row_count=rows,
        column_count=columns,
        entries=entries,
    )


def _point(
    source: RationalAffineTorusMap, coordinates: tuple[Fraction, ...]
) -> RationalTorusPoint:
    return RationalTorusPoint(
        torus=source.torus,
        coordinates=tuple(
            CanonicalRational.from_fraction(coordinate) for coordinate in coordinates
        ),
    )


def _nonempty_result(
    source: RationalAffineTorusMap, kernel: NonemptyFixedLocusKernel
) -> AffineTorusFixedLocusResult:
    dimension = source.torus.dimension
    identity_dimension = (
        len(kernel.identity_embedding[0]) if kernel.identity_embedding else 0
    )
    generator_count = len(kernel.component_generators)
    family = RationalTorusCosetFamily.model_construct(
        ambient_torus=source.torus,
        base_point=_point(source, kernel.base_point),
        identity_component=ConnectedSubtorusParameterization.model_construct(
            ambient_torus=source.torus,
            parameter_dimension=identity_dimension,
            embedding=_integer_matrix(
                kernel.identity_embedding,
                rows=dimension,
                columns=identity_dimension,
            ),
        ),
        component_generators=tuple(
            _point(source, coordinates) for coordinates in kernel.component_generators
        ),
        finite_components=FiniteTorusComponentPresentation.model_construct(
            generator_count=generator_count,
            relation_matrix=_integer_matrix(
                kernel.relation_matrix,
                rows=generator_count,
                columns=generator_count,
            ),
            generator_orders=kernel.generator_orders,
            invariant_factors=kernel.invariant_factors,
            component_count=kernel.component_count,
        ),
    )
    return AffineTorusFixedLocusResult(
        source=source,
        outcome=NonemptyAffineTorusFixedLocus(fixed_locus=family),
    )


def _empty_result(
    source: RationalAffineTorusMap, kernel: EmptyFixedLocusKernel
) -> AffineTorusFixedLocusResult:
    character = kernel.character
    candidate = IntegralTorusCharacter.model_construct(
        torus=source.torus,
        coefficients=character,
    )
    if not verify_integral_torus_character(candidate):
        raise RuntimeError("fixed-locus kernel returned a nonprimitive character")
    return AffineTorusFixedLocusResult(
        source=source,
        outcome=EmptyAffineTorusFixedLocus(
            obstruction=candidate,
            obstruction_pairing=CanonicalRational.from_fraction(kernel.pairing),
        ),
    )


def affine_torus_fixed_locus(
    source: RationalAffineTorusMap,
) -> AffineTorusFixedLocusResult:
    """Return the exact fixed locus of ``x |-> A x + b`` on ``R^n/Z^n``.

    A nonempty result presents all components as a base point, one primitive
    connected subtorus, and the finite group ``Z^r/CZ^r`` of rational
    translates.  An empty result returns a primitive invariant character
    whose nonzero pairing with ``b`` proves inconsistency.
    """

    deadline = begin_affine_torus_deadline()
    try:
        coordinates = source.translation.coordinates
        if (
            type(coordinates) is not tuple
            or len(coordinates) > MAX_AFFINE_TORUS_DIMENSION
        ):
            raise ValueError("invalid torus point coordinates")
        source = RationalAffineTorusMap.model_validate(
            {
                "torus": dict(source.torus),
                "linear_part": dict(source.linear_part),
                "translation": {
                    "torus": dict(source.translation.torus),
                    "coordinates": tuple(
                        dict(coordinate) for coordinate in coordinates
                    ),
                },
            },
            strict=True,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise OperationDomainValidationError(
            location=("source",),
            code="affine_torus.source",
            message="invalid native affine torus map",
        ) from exc
    plan = build_affine_torus_plan(source, deadline=deadline)
    kernel = compute_fixed_locus_kernel(source, plan)
    require_affine_torus_deadline(deadline, "before result construction")
    result = (
        _empty_result(source, kernel)
        if isinstance(kernel, EmptyFixedLocusKernel)
        else _nonempty_result(source, kernel)
    )
    # Dispatch owns the one canonical serialization. The source-derived plan
    # has already proved this result shape fits that concrete transport limit.
    require_affine_torus_deadline(deadline, "before result handoff")
    return result


__all__ = ["affine_torus_fixed_locus", "verify_integral_torus_character"]
