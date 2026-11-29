"""Native operations on canonical finite vector-family values."""

from __future__ import annotations

from fractions import Fraction
from math import gcd
from typing import cast

from jacobian._exact import (
    MAX_CANONICAL_RATIONAL_DIGITS,
    CanonicalRational,
    require_bounded_rational,
)
from jacobian.canonical import decimal_digit_width
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._rational_height import RationalHeight, sum_heights
from jacobian.math.matrices.values import IntegerMatrix
from jacobian.math.number_theory.number_fields import GaussianRational
from jacobian.math.number_theory.number_fields.values import (
    MAX_GAUSSIAN_RATIONAL_COMPONENT_DIGITS,
)
from jacobian.math.topology.frames._flint import integer_gram, integer_gram_and_rank
from jacobian.math.topology.frames._models import (
    CoherenceResult,
    ComplexFrameProfileResult,
    CyclotomicSicPovmResult,
    CyclotomicSicResult,
    FramePotentialResult,
    GramResult,
    MutuallyUnbiasedBasesResult,
    ProjectiveDesignResult,
    SicProfileResult,
    SphericalDesignResult,
    TightEquiangularProfileResult,
)
from jacobian.math.topology.frames.values import (
    _MAX_VECTOR_ENTRY,
    MAX_COMPLEX_BASIS_COUNT,
    MAX_COMPLEX_BASIS_PAIRS,
    MAX_COMPLEX_FRAME_CELLS,
    MAX_COMPLEX_INNER_PRODUCT_WORK,
    MAX_COMPLEX_PROFILE_CELLS,
    MAX_CYCLOTOMIC_COMPONENT_DIGITS,
    MAX_DIM,
    MAX_VECTOR_CELLS,
    ComplexFrame,
    CyclotomicFrame,
    CyclotomicScalar,
    VectorFamily,
    euler_phi,
)

__all__ = [
    "coherence",
    "complex_frame_profile",
    "cyclotomic_sic_povm",
    "cyclotomic_sic_profile",
    "frame_potential",
    "gram",
    "mutually_unbiased_bases",
    "projective_design_profile",
    "sic_profile",
    "spherical_design_verify",
    "tight_equiangular_profile",
    "verify_gram",
]


MAX_FRAME_GRAM_ENTRIES = 2_097_152
MAX_FRAME_GRAM_MULTIPLY_ADDS = 536_870_912
# ``tight_equiangular_profile`` evaluates the raw frame operator
# ``sum_i v_i v_i^T`` in addition to the Gram matrix.  Charge that pass from
# the same envelope so a dense spanning family cannot execute roughly twice
# the declared multiply-add work: the Gram pass is ``n * d**2`` multiply-adds
# for ``n = len(vectors)`` and ``d = dimension``, and the operator pass costs
# the same, so together they may use at most ``MAX_FRAME_GRAM_MULTIPLY_ADDS``.
MAX_FRAME_PROFILE_MULTIPLY_ADDS = MAX_FRAME_GRAM_MULTIPLY_ADDS // 2
# A normalized operator pass derives ``|z_i|^2`` for every vector and then
# divides retained entries by it.  Each derived norm stays a modest exact
# value, and the later divisions and reductions are charged from the declared
# profile work envelope, but the estimate must be bounded before any of that
# arithmetic runs.  The bound admits high-but-cancelling coordinates (for
# example ``10**2048``, whose squared norm is 4097 digits) while refusing
# families of pairwise-coprime denominators whose norm estimate would otherwise
# reach hundreds of thousands of digits.
MAX_COMPLEX_NORMALIZED_NORM_DIGITS = 8_192


def _admit_canonical_component(
    component: object, *, location: tuple[str | int, ...]
) -> None:
    if type(component) is not CanonicalRational:
        raise OperationDomainValidationError(
            location=location,
            code="frames.complex_scalar_component_type",
            message="Gaussian-rational components must be canonical rationals",
        )
    canonical_component = component
    numerator = getattr(canonical_component, "num", None)
    denominator = getattr(canonical_component, "den", None)
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise OperationDomainValidationError(
            location=location,
            code="frames.complex_scalar_component",
            message="Gaussian-rational components must be canonical rationals",
        )
    try:
        require_bounded_rational(
            canonical_component,
            max_digits=MAX_GAUSSIAN_RATIONAL_COMPONENT_DIGITS,
            label="Gaussian-rational component",
        )
    except ValueError:
        raise OperationResourceAdmissionError(
            location=location,
            code="frames.complex_scalar_height",
            message="Gaussian-rational components exceed the admitted height",
        ) from None
    if (numerator == 0 and denominator != 1) or gcd(abs(numerator), denominator) != 1:
        raise OperationDomainValidationError(
            location=location,
            code="frames.complex_scalar_component",
            message="Gaussian-rational components must be canonical rationals",
        )


def _admit_complex_frame(
    frame: object, *, location: tuple[str | int, ...] = ("frame",)
) -> None:
    """Recheck the runtime shape of a complex frame at native boundaries.

    ``model_construct`` is intentionally available to trusted producers and
    therefore bypasses Pydantic validators.  Native callers can still provide
    such a value, so every operation that indexes complex coordinates must
    establish the frame's carrier, axes, and scalar shape before doing work.
    """

    if type(frame) is not ComplexFrame:
        raise OperationDomainValidationError(
            location=location,
            code="frames.complex_frame_type",
            message="complex frame must be a ComplexFrame value",
        )
    dimension = getattr(frame, "dimension", None)
    if type(dimension) is not int or not 1 <= dimension <= MAX_DIM:
        raise OperationDomainValidationError(
            location=(*location, "dimension"),
            code="frames.complex_frame_dimension",
            message="complex frame dimension must be a positive bounded integer",
        )
    vectors = getattr(frame, "vectors", None)
    if type(vectors) is not tuple:
        raise OperationDomainValidationError(
            location=(*location, "vectors"),
            code="frames.complex_frame_vectors",
            message="complex frame vectors must be an exact tuple",
        )
    if not vectors:
        raise OperationDomainValidationError(
            location=(*location, "vectors"),
            code="frames.empty_complex_frame",
            message="complex frame must contain at least one vector",
        )
    if len(vectors) * dimension > MAX_COMPLEX_FRAME_CELLS:
        raise OperationResourceAdmissionError(
            location=(*location, "vectors"),
            code="frames.complex_vector_cell_budget",
            message="complex vector family exceeds the materialized-cell budget",
        )
    for vector_index, vector in enumerate(vectors):
        vector_location = (*location, "vectors", vector_index)
        if type(vector) is not tuple:
            raise OperationDomainValidationError(
                location=vector_location,
                code="frames.complex_vector_type",
                message="complex frame vectors must be exact tuples",
            )
        if len(vector) != dimension:
            raise OperationDomainValidationError(
                location=vector_location,
                code="frames.complex_vector_dimension_mismatch",
                message="all complex vectors must have equal dimension",
            )
        for coordinate_index, scalar in enumerate(vector):
            scalar_location = (*vector_location, coordinate_index)
            if type(scalar) is not GaussianRational:
                raise OperationDomainValidationError(
                    location=scalar_location,
                    code="frames.complex_scalar_type",
                    message="complex coordinates must be GaussianRational values",
                )
            for component_name in ("real", "imaginary"):
                component = getattr(scalar, component_name, None)
                _admit_canonical_component(
                    component, location=(*scalar_location, component_name)
                )


def _admit_vector_family(
    value: object, *, expected_type: type[VectorFamily] = VectorFamily
) -> VectorFamily:
    """Admit a native vector-family value before integer-kernel work."""

    if type(value) is not expected_type:
        raise OperationDomainValidationError(
            location=(),
            code="frames.vector_family_type",
            message=f"operation requires a {expected_type.__name__} value",
        )
    dimension = getattr(value, "dimension", None)
    if type(dimension) is not int or not 0 <= dimension <= MAX_DIM:
        raise OperationDomainValidationError(
            location=("dimension",),
            code="frames.vector_family_dimension",
            message="vector-family dimension must be a bounded nonnegative integer",
        )
    vectors = getattr(value, "vectors", None)
    if type(vectors) is not tuple:
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.vector_family_vectors",
            message="vector-family vectors must be an exact tuple",
        )
    if len(vectors) * dimension > MAX_VECTOR_CELLS:
        raise OperationResourceAdmissionError(
            location=("vectors",),
            code="frames.vector_cell_budget",
            message="vector family exceeds the materialized-cell budget",
        )
    for vector_index, vector in enumerate(vectors):
        vector_location = ("vectors", vector_index)
        if type(vector) is not tuple:
            raise OperationDomainValidationError(
                location=vector_location,
                code="frames.vector_type",
                message="vectors must be exact tuples",
            )
        if len(vector) != dimension:
            raise OperationDomainValidationError(
                location=vector_location,
                code="frames.vector_dimension_mismatch",
                message="all vectors must have equal dimension",
            )
        for coordinate_index, entry in enumerate(vector):
            entry_location = (*vector_location, coordinate_index)
            if type(entry) is not int:
                raise OperationDomainValidationError(
                    location=entry_location,
                    code="frames.vector_entry_type",
                    message="vector entries must be exact integers",
                )
            if abs(entry) > _MAX_VECTOR_ENTRY:
                raise OperationDomainValidationError(
                    location=entry_location,
                    code="frames.vector_entry_out_of_range",
                    message="vector entries must be bounded",
                )
    return value


def _admit_mub(
    dimension: object, bases: object
) -> tuple[int, tuple[ComplexFrame, ...]]:
    """Admit MUB axes before indexing basis vectors."""

    if type(dimension) is not int or not 1 <= dimension <= MAX_DIM:
        raise OperationDomainValidationError(
            location=("dimension",),
            code="frames.mub_dimension",
            message="MUB dimension must be a positive bounded integer",
        )
    if type(bases) is not tuple:
        raise OperationDomainValidationError(
            location=("bases",),
            code="frames.mub_bases",
            message="MUB bases must be an exact tuple",
        )
    if not 1 <= len(bases) <= MAX_COMPLEX_BASIS_COUNT:
        raise OperationDomainValidationError(
            location=("bases",),
            code="frames.mub_basis_count",
            message=(
                "MUB requests must contain between one and "
                f"{MAX_COMPLEX_BASIS_COUNT} bases"
            ),
        )
    for basis_index, basis in enumerate(bases):
        _admit_complex_frame(basis, location=("bases", basis_index))
        admitted_basis = cast(ComplexFrame, basis)
        if (
            admitted_basis.dimension != dimension
            or len(admitted_basis.vectors) != dimension
        ):
            raise OperationDomainValidationError(
                location=("bases", basis_index),
                code="frames.mub_basis_shape",
                message="every basis must have exactly dimension vectors of that dimension",
            )
    return dimension, cast(tuple[ComplexFrame, ...], bases)


def _complex_parts(value: GaussianRational) -> tuple[Fraction, Fraction]:
    return value.as_fractions()


def _inner_product(
    left: tuple[GaussianRational, ...], right: tuple[GaussianRational, ...]
) -> tuple[Fraction, Fraction]:
    real = Fraction(0)
    imaginary = Fraction(0)
    for first, second in zip(left, right, strict=True):
        first_real, first_imaginary = _complex_parts(first)
        second_real, second_imaginary = _complex_parts(second)
        real += first_real * second_real + first_imaginary * second_imaginary
        imaginary += first_real * second_imaginary - first_imaginary * second_real
    return real, imaginary


def _norm_squared(vector: tuple[GaussianRational, ...]) -> Fraction:
    real, imaginary = _inner_product(vector, vector)
    if imaginary:
        raise ValueError("complex Hermitian norm unexpectedly has an imaginary part")
    return real


def _product_denominator(left: CanonicalRational, right: CanonicalRational) -> int:
    return (left.as_fraction() * right.as_fraction()).denominator


def _hermitian_parts(
    left: GaussianRational, right: GaussianRational
) -> tuple[Fraction, Fraction]:
    left_real, left_imaginary = left.real.as_fraction(), left.imaginary.as_fraction()
    right_real, right_imaginary = (
        right.real.as_fraction(),
        right.imaginary.as_fraction(),
    )
    return (
        left_real * right_real + left_imaginary * right_imaginary,
        left_imaginary * right_real - left_real * right_imaginary,
    )


def _sum_shared_denominator_heights(
    values: tuple[RationalHeight, ...],
    denominators: tuple[int, ...],
) -> RationalHeight:
    """Bound a sum, collapsing only when every term shares one reduced denominator."""

    if not values:
        return RationalHeight(1, 1)
    if len(set(denominators)) != 1:
        return sum_heights(values)
    denominator_digits = len(str(denominators[0]))
    numerator_digits = max(item.numerator_digits for item in values) + len(
        str(len(values))
    )
    return RationalHeight(numerator_digits, denominator_digits)


def _scalar_is_zero(scalar: GaussianRational) -> bool:
    return scalar.real.num == 0 and scalar.imaginary.num == 0


def _hermitian_term_heights(
    left: GaussianRational, right: GaussianRational
) -> tuple[RationalHeight, RationalHeight]:
    left_real = RationalHeight.from_canonical(left.real)
    left_imaginary = RationalHeight.from_canonical(left.imaginary)
    right_real = RationalHeight.from_canonical(right.real)
    right_imaginary = RationalHeight.from_canonical(right.imaginary)

    def product_height(
        first_value: CanonicalRational,
        first_height: RationalHeight,
        second_value: CanonicalRational,
        second_height: RationalHeight,
    ) -> RationalHeight:
        # A zero factor contributes no width; charging the full product height
        # would double-count the width of the surviving factor and reject
        # in-envelope sums whose zero components simply cancel.
        if first_value.num == 0 or second_value.num == 0:
            return RationalHeight(1, 1)
        return first_height.product(second_height)

    real = _sum_shared_denominator_heights(
        (
            product_height(left.real, left_real, right.real, right_real),
            product_height(
                left.imaginary, left_imaginary, right.imaginary, right_imaginary
            ),
        ),
        (
            _product_denominator(left.real, right.real),
            _product_denominator(left.imaginary, right.imaginary),
        ),
    )
    imaginary = _sum_shared_denominator_heights(
        (
            product_height(left.imaginary, left_imaginary, right.real, right_real),
            product_height(left.real, left_real, right.imaginary, right_imaginary),
        ),
        (
            _product_denominator(left.imaginary, right.real),
            _product_denominator(left.real, right.imaginary),
        ),
    )
    return real, imaginary


def _sparse_inner_product_height(
    left: tuple[GaussianRational, ...], right: tuple[GaussianRational, ...]
) -> RationalHeight:
    real_terms: list[RationalHeight] = []
    imaginary_terms: list[RationalHeight] = []
    real_denominators: list[int] = []
    imaginary_denominators: list[int] = []
    for first, second in zip(left, right, strict=True):
        if _scalar_is_zero(first) or _scalar_is_zero(second):
            continue
        real_height, imaginary_height = _hermitian_term_heights(first, second)
        real_part, imaginary_part = _hermitian_parts(first, second)
        real_terms.append(real_height)
        imaginary_terms.append(imaginary_height)
        real_denominators.append(real_part.denominator)
        imaginary_denominators.append(imaginary_part.denominator)
    real = _sum_shared_denominator_heights(tuple(real_terms), tuple(real_denominators))
    imaginary = _sum_shared_denominator_heights(
        tuple(imaginary_terms), tuple(imaginary_denominators)
    )
    return RationalHeight(
        max(real.numerator_digits, imaginary.numerator_digits),
        max(real.denominator_digits, imaginary.denominator_digits),
    )


def _frame_inner_product_height(frame: ComplexFrame) -> RationalHeight:
    pairs = [
        _sparse_inner_product_height(left, right)
        for left in frame.vectors
        for right in frame.vectors
    ]
    if not pairs:
        return RationalHeight(1, 1)
    return RationalHeight(
        max(item.numerator_digits for item in pairs),
        max(item.denominator_digits for item in pairs),
    )


def _height_from_fraction(value: Fraction) -> RationalHeight:
    """Return a component-height bound without constructing a bounded value.

    A derived exact norm can exceed the ``CanonicalRational`` carrier before
    admission decides, so measure the ``Fraction`` directly instead of
    letting ``CanonicalRational.from_fraction`` raise a validation error.
    """

    return RationalHeight(
        decimal_digit_width(value.numerator),
        decimal_digit_width(value.denominator),
    )


def _operator_entry_height(
    frame: ComplexFrame,
    row: int,
    column: int,
    norms: tuple[Fraction, ...] | None,
) -> RationalHeight:
    real_terms: list[RationalHeight] = []
    imaginary_terms: list[RationalHeight] = []
    real_denominators: list[int] = []
    imaginary_denominators: list[int] = []
    for index, vector in enumerate(frame.vectors):
        first = vector[row]
        second = vector[column]
        if _scalar_is_zero(first) or _scalar_is_zero(second):
            continue
        real_height, imaginary_height = _hermitian_term_heights(first, second)
        real_part, imaginary_part = _hermitian_parts(first, second)
        if norms is not None:
            divisor = norms[index]
            if divisor == 0:
                continue
            real_part = real_part / divisor
            imaginary_part = imaginary_part / divisor
            # Bound the already-reduced quotient rather than propagating
            # independent numerator/denominator heights, which can overstate a
            # term such as |x|^2 / |x|^2 = 1.
            real_height = _height_from_fraction(real_part)
            imaginary_height = _height_from_fraction(imaginary_part)
        real_terms.append(real_height)
        imaginary_terms.append(imaginary_height)
        real_denominators.append(real_part.denominator)
        imaginary_denominators.append(imaginary_part.denominator)
    real = _sum_shared_denominator_heights(tuple(real_terms), tuple(real_denominators))
    imaginary = _sum_shared_denominator_heights(
        tuple(imaginary_terms), tuple(imaginary_denominators)
    )
    return RationalHeight(
        max(real.numerator_digits, imaginary.numerator_digits),
        max(real.denominator_digits, imaginary.denominator_digits),
    )


def _complex_operator_residual_height(
    frame: ComplexFrame, *, normalized_operator: bool
) -> tuple[RationalHeight, RationalHeight]:
    """Bound the frame operator and tightness residual entrywise."""

    norms = (
        tuple(_norm_squared(vector) for vector in frame.vectors)
        if normalized_operator
        else None
    )
    dimension = frame.dimension
    entries = tuple(
        _operator_entry_height(frame, row, column, norms)
        for row in range(dimension)
        for column in range(dimension)
    )
    operator = RationalHeight(
        max(item.numerator_digits for item in entries),
        max(item.denominator_digits for item in entries),
    )
    diagonal = tuple(entries[axis * dimension + axis] for axis in range(dimension))
    # The diagonal entries need not share a reduced denominator (for example an
    # independently scaled standard basis e_i / p_i), so bound the trace with
    # the product-denominator sum instead of asserting a unit denominator.
    trace = sum_heights(diagonal)
    scalar = trace.quotient(RationalHeight(len(str(dimension)), 1))
    residual_entries = []
    for row in range(dimension):
        for column in range(dimension):
            entry = entries[row * dimension + column]
            if row == column:
                residual_entries.append(sum_heights((entry, scalar)))
            else:
                residual_entries.append(entry)
    residual = RationalHeight(
        max(item.numerator_digits for item in residual_entries),
        max(item.denominator_digits for item in residual_entries),
    )
    return operator, residual


def _require_normalized_norm_height(frame: ComplexFrame) -> None:
    """Bound the exact squared norms a normalized operator pass will build.

    A normalized SIC or profile pass derives ``|z_i|^2`` for every vector and
    then divides every retained operator entry by one of them.  The squared
    norm of a single coordinate is cheap to *estimate* from the reduced
    coordinates but can be enormous to *materialize*: pairwise-coprime wide
    denominators make ``sum_k |z_k|^2`` scale with the whole coordinate
    width, and every later division then runs a many-hundred-thousand-digit
    ``gcd``.  Bound the estimate here so an oversized normalization is a
    resource refusal instead of substantial unadmitted big-integer work.

    The bound uses the same sparse reduced-term sum that the entry heights do,
    so it is an upper bound on the reduced norm components and never needs the
    decimal expansion of the individual denominators.
    """

    for vector in frame.vectors:
        norm = _sparse_inner_product_height(vector, vector)
        if norm.exceeds(MAX_COMPLEX_NORMALIZED_NORM_DIGITS):
            raise OperationResourceAdmissionError(
                location=("frame", "vectors"),
                code="frames.complex_scalar_height",
                message=(
                    "Gaussian-rational normalized frame accumulation exceeds "
                    "its admitted height"
                ),
            )


def _require_complex_accumulation_height(
    frame: ComplexFrame,
    *,
    normalized_operator: bool,
    normalized_overlaps: bool,
    inner_product_output: bool,
    estimate_operator: bool = True,
) -> None:
    """Admit rational growth before constructing any exact arithmetic values."""

    inner_product = _frame_inner_product_height(frame)
    norm = inner_product

    if normalized_operator:
        _require_normalized_norm_height(frame)

    if estimate_operator:
        operator, residual = _complex_operator_residual_height(
            frame, normalized_operator=normalized_operator
        )
        if (
            max(
                operator.numerator_digits,
                operator.denominator_digits,
                residual.numerator_digits,
                residual.denominator_digits,
            )
            > MAX_GAUSSIAN_RATIONAL_COMPONENT_DIGITS
        ):
            raise OperationResourceAdmissionError(
                location=("frame", "vectors"),
                code="frames.complex_scalar_height",
                message="Gaussian-rational frame accumulation exceeds its admitted height",
            )

    if inner_product_output and inner_product.exceeds(
        MAX_GAUSSIAN_RATIONAL_COMPONENT_DIGITS
    ):
        raise OperationResourceAdmissionError(
            location=("frame", "vectors"),
            code="frames.complex_inner_product_height",
            message="Gaussian-rational inner products exceed their admitted height",
        )

    if normalized_overlaps:
        squared_magnitude = sum_heights((inner_product.product(inner_product),) * 2)
        denominator = norm.product(norm)
        overlap = squared_magnitude.quotient(denominator)
        if overlap.exceeds(MAX_CANONICAL_RATIONAL_DIGITS):
            raise OperationResourceAdmissionError(
                location=("frame", "vectors"),
                code="frames.complex_overlap_height",
                message="normalized complex overlap exceeds its admitted height",
            )


def _complex_frame_admitted(
    frame: ComplexFrame,
    *,
    normalized_operator: bool = False,
    normalized_overlaps: bool = False,
    inner_product_output: bool = False,
    estimate_operator: bool = True,
) -> tuple[Fraction, ...]:
    if len(frame.vectors) * frame.dimension > MAX_COMPLEX_PROFILE_CELLS:
        raise OperationResourceAdmissionError(
            location=("frame", "vectors"),
            code="frames.complex_profile_cells",
            message="complex profile cells exceed the admitted output envelope",
        )
    _require_complex_accumulation_height(
        frame,
        normalized_operator=normalized_operator,
        normalized_overlaps=normalized_overlaps,
        inner_product_output=inner_product_output,
        estimate_operator=estimate_operator,
    )
    norms = tuple(_norm_squared(vector) for vector in frame.vectors)
    if any(norm <= 0 for norm in norms):
        raise OperationDomainValidationError(
            location=("frame", "vectors"),
            code="frames.zero_complex_vector",
            message="complex frame profiles require every vector to be nonzero",
        )
    return norms


def _require_complex_profile_work(
    frame: ComplexFrame, *, emitted_matrix_cells: int
) -> None:
    vectors = len(frame.vectors)
    pair_cells = vectors * vectors
    # Both the accumulation-height preflight and the construction pass evaluate
    # every ordered pair and rebuild the frame operator, so charge every phase
    # the operation will actually run instead of a single pass.
    work = 2 * pair_cells * frame.dimension + 2 * vectors * frame.dimension**2
    if emitted_matrix_cells > MAX_COMPLEX_PROFILE_CELLS:
        raise OperationResourceAdmissionError(
            location=("frame",),
            code="frames.complex_profile_output",
            message="complex profile output cells exceed the admitted envelope",
        )
    if work > MAX_COMPLEX_INNER_PRODUCT_WORK:
        raise OperationResourceAdmissionError(
            location=("frame",),
            code="frames.complex_profile_work",
            message="complex profile inner-product work exceeds the admitted envelope",
        )


def _tight_complex_frame(
    frame: ComplexFrame,
    *,
    normalized_projectors: bool = False,
    norms: tuple[Fraction, ...] | None = None,
) -> tuple[
    bool,
    tuple[tuple[GaussianRational, ...], ...],
    tuple[tuple[GaussianRational, ...], ...],
]:
    if normalized_projectors and norms is None:
        raise ValueError("normalized frame operators require source norms")
    operator: list[list[tuple[Fraction, Fraction]]] = [
        [(Fraction(0), Fraction(0)) for _ in range(frame.dimension)]
        for row in range(frame.dimension)
    ]
    for index, vector in enumerate(frame.vectors):
        scale = Fraction(1)
        if normalized_projectors:
            if norms is None:
                raise RuntimeError("normalized frame operator has no source norms")
            scale = Fraction(1, 1) / norms[index]
        for row in range(frame.dimension):
            first_real, first_imaginary = _complex_parts(vector[row])
            for column in range(frame.dimension):
                second_real, second_imaginary = _complex_parts(vector[column])
                real = first_real * second_real + first_imaginary * second_imaginary
                imaginary = (
                    first_imaginary * second_real - first_real * second_imaginary
                )
                previous_real, previous_imaginary = operator[row][column]
                operator[row][column] = (
                    previous_real + scale * real,
                    previous_imaginary + scale * imaginary,
                )
    trace: Fraction = sum(
        (operator[index][index][0] for index in range(frame.dimension)), Fraction(0)
    )
    scalar: Fraction = trace * Fraction(1, frame.dimension)
    residual: list[list[tuple[Fraction, Fraction]]] = [
        [
            (
                operator[row][column][0] - (scalar if row == column else Fraction(0)),
                operator[row][column][1] - Fraction(0),
            )
            for column in range(frame.dimension)
        ]
        for row in range(frame.dimension)
    ]

    def to_value(pair: tuple[Fraction, Fraction]) -> GaussianRational:
        return GaussianRational.from_fractions(*pair)

    operator_value = tuple(tuple(to_value(entry) for entry in row) for row in operator)
    residual_value = tuple(tuple(to_value(entry) for entry in row) for row in residual)
    return (
        all(entry == (Fraction(0), Fraction(0)) for row in residual for entry in row),
        operator_value,
        residual_value,
    )


def _equiangular_complex_frame(
    frame: ComplexFrame, norms: tuple[Fraction, ...]
) -> tuple[bool, Fraction | None]:
    if not norms or any(norm != norms[0] for norm in norms):
        return False, None
    common: Fraction | None = None
    for left in range(len(frame.vectors)):
        for right in range(left + 1, len(frame.vectors)):
            real, imaginary = _inner_product(frame.vectors[left], frame.vectors[right])
            candidate = (real * real + imaginary * imaginary) / (
                norms[left] * norms[right]
            )
            if common is None:
                common = candidate
            elif candidate != common:
                return False, None
    return True, common


def _require_gram_work_budget(
    value: VectorFamily, *, with_frame_operator: bool = False
) -> None:
    vector_count = len(value.vectors)
    dimension = value.dimension
    gram_entries = vector_count**2
    if gram_entries > MAX_FRAME_GRAM_ENTRIES:
        raise OperationResourceAdmissionError(
            location=("vectors",),
            code="frames.gram_intermediate_budget",
            message="frame Gram intermediate exceeds its entry budget",
        )
    if gram_entries * dimension > MAX_FRAME_GRAM_MULTIPLY_ADDS:
        raise OperationResourceAdmissionError(
            location=("vectors",),
            code="frames.gram_work_budget",
            message="frame Gram computation exceeds its multiply-add work budget",
        )
    if not with_frame_operator:
        return
    # The profile additionally builds the raw frame operator, so the whole
    # request costs two structural passes over the same ``n * d**2`` products.
    # Charge both against the shared envelope instead of admitting the Gram
    # pass alone and then silently running a second unadmitted pass.
    if gram_entries * dimension > MAX_FRAME_PROFILE_MULTIPLY_ADDS:
        raise OperationResourceAdmissionError(
            location=("vectors",),
            code="frames.profile_work_budget",
            message=(
                "frame profile Gram and operator computation exceeds its "
                "multiply-add work budget"
            ),
        )


def _gram_result(value: VectorFamily) -> GramResult:
    matrix = integer_gram(value.vectors)
    return GramResult._from_kernel(
        vectors=value.vectors,
        dimension=value.dimension,
        gram=IntegerMatrix(
            row_count=len(matrix),
            column_count=len(matrix[0]) if matrix else len(value.vectors),
            entries=matrix,
        ),
    )


def _admit_frame(value: VectorFamily, *, rank: int) -> None:
    if rank != value.dimension:
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.frame_does_not_span",
            message="a finite frame must span its ambient space",
        )


def _admit_frame_shape(value: VectorFamily) -> None:
    if len(value.vectors) < value.dimension:
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.frame_does_not_span",
            message="a finite frame must have at least as many vectors as coordinates",
        )


def gram(value: VectorFamily) -> GramResult:
    """Compute the exact Gram matrix of a vector family."""
    value = _admit_vector_family(value)
    _require_gram_work_budget(value)
    return _gram_result(value)


def verify_gram(claim: GramResult) -> bool:
    """Verify the retained vector-family Gram relation for a decoded claim."""
    try:
        _admit_vector_family(claim, expected_type=GramResult)
        if (
            claim.gram.row_count != len(claim.vectors)
            or claim.gram.column_count != len(claim.vectors)
            or any(len(vector) != claim.dimension for vector in claim.vectors)
        ):
            return False
    except OperationResourceAdmissionError:
        raise
    except (AttributeError, IndexError, TypeError, OperationDomainValidationError):
        return False
    _require_gram_work_budget(claim)
    return claim.gram.entries == integer_gram(claim.vectors)


def coherence(value: VectorFamily) -> CoherenceResult:
    """Compute exact normalized squared coherence of a finite frame."""
    value = _admit_vector_family(value)
    _require_gram_work_budget(value)
    if any(not any(vector) for vector in value.vectors):
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.zero_vector",
            message="coherence requires every vector to be nonzero",
        )
    _admit_frame_shape(value)
    rank, matrix = integer_gram_and_rank(value.vectors, dimension=value.dimension)
    _admit_frame(value, rank=rank)
    if matrix is None:
        raise RuntimeError("admitted coherence computation has no Gram matrix")
    maximum_numerator = 0
    maximum_denominator = 1
    pair: tuple[int, int] | None = None
    for left in range(len(value.vectors)):
        for right in range(left + 1, len(value.vectors)):
            inner_product = matrix[left][right]
            denominator = matrix[left][left] * matrix[right][right]
            numerator = inner_product * inner_product
            candidate_pair = (left, right)
            comparison = numerator * maximum_denominator - (
                maximum_numerator * denominator
            )
            if comparison > 0 or (
                comparison == 0 and (pair is None or candidate_pair > pair)
            ):
                maximum_numerator = numerator
                maximum_denominator = denominator
                pair = candidate_pair
    return CoherenceResult._from_kernel(
        vectors=value.vectors,
        dimension=value.dimension,
        coherence_squared=CanonicalRational.from_fraction(
            Fraction(maximum_numerator, maximum_denominator)
        ),
        maximizing_pair=pair,
    )


def frame_potential(value: VectorFamily) -> FramePotentialResult:
    """Compute the exact frame potential of a finite frame."""
    value = _admit_vector_family(value)
    _require_gram_work_budget(value)
    _admit_frame_shape(value)
    rank, matrix = integer_gram_and_rank(value.vectors, dimension=value.dimension)
    _admit_frame(value, rank=rank)
    if matrix is None:
        raise RuntimeError("admitted frame-potential computation has no Gram matrix")
    total = sum(entry**2 for row in matrix for entry in row)
    return FramePotentialResult._from_kernel(
        vectors=value.vectors, dimension=value.dimension, potential=total
    )


def tight_equiangular_profile(value: VectorFamily) -> TightEquiangularProfileResult:
    """Classify tightness and equiangularity using exact integer Gram data."""

    value = _admit_vector_family(value)
    _require_gram_work_budget(value, with_frame_operator=True)
    if any(not any(vector) for vector in value.vectors):
        raise OperationDomainValidationError(
            location=("vectors",),
            code="frames.zero_vector",
            message="frame profiles require every vector to be nonzero",
        )
    _admit_frame_shape(value)
    rank, matrix = integer_gram_and_rank(value.vectors, dimension=value.dimension)
    _admit_frame(value, rank=rank)
    if matrix is None:
        raise RuntimeError("admitted frame-profile computation has no Gram matrix")
    dimension = value.dimension
    frame_operator = [
        [
            sum(vector[row] * vector[column] for vector in value.vectors)
            for column in range(dimension)
        ]
        for row in range(dimension)
    ]
    diagonal = frame_operator[0][0] if dimension else 0
    tight = all(
        frame_operator[row][column] == (diagonal if row == column else 0)
        for row in range(dimension)
        for column in range(dimension)
    )
    common: Fraction | None = None
    equiangular = True
    for left in range(len(value.vectors)):
        for right in range(left + 1, len(value.vectors)):
            candidate = Fraction(
                matrix[left][right] ** 2,
                matrix[left][left] * matrix[right][right],
            )
            if common is None:
                common = candidate
            elif candidate != common:
                equiangular = False
    return TightEquiangularProfileResult._from_kernel(
        vectors=value.vectors,
        dimension=value.dimension,
        tight=tight,
        tight_constant=diagonal if tight else None,
        equiangular=equiangular,
        common_squared_inner_product=(
            CanonicalRational.from_fraction(common)
            if equiangular and common is not None
            else None
        ),
    )


def _require_cross_basis_overlap_height(
    left: ComplexFrame,
    right: ComplexFrame,
    left_norms: tuple[Fraction, ...],
    right_norms: tuple[Fraction, ...],
) -> None:
    """Admit every cross-basis normalized overlap before constructing it.

    Within-basis admission bounds each basis against its own inner products,
    but an overlap between vectors of two different bases can carry
    denominators from both.  Bound every cross pair here so an oversized
    overlap is a resource refusal rather than an exception raised while the
    ledger is materialized.
    """

    for left_vector, left_norm in zip(left.vectors, left_norms, strict=True):
        if left_norm <= 0:
            continue
        left_height = _height_from_fraction(left_norm)
        for right_vector, right_norm in zip(right.vectors, right_norms, strict=True):
            if right_norm <= 0:
                continue
            inner = _sparse_inner_product_height(left_vector, right_vector)
            squared = sum_heights((inner.product(inner),) * 2)
            denominator = left_height.product(_height_from_fraction(right_norm))
            if squared.quotient(denominator).exceeds(MAX_CANONICAL_RATIONAL_DIGITS):
                raise OperationResourceAdmissionError(
                    location=("bases",),
                    code="frames.mub_cross_overlap_height",
                    message=(
                        "MUB cross-basis normalized overlap exceeds its admitted height"
                    ),
                )


def _require_mub_cross_overlap_heights(
    bases: tuple[ComplexFrame, ...],
    basis_norms: tuple[tuple[Fraction, ...], ...],
) -> None:
    """Preflight every cross-basis overlap before any ledger is built."""

    for first in range(len(bases)):
        for second in range(first + 1, len(bases)):
            _require_cross_basis_overlap_height(
                bases[first], bases[second], basis_norms[first], basis_norms[second]
            )


def complex_frame_profile(frame: ComplexFrame) -> ComplexFrameProfileResult:
    """Return an exact complex frame operator and tight/equiangular profile."""

    _admit_complex_frame(frame)
    dimension = frame.dimension
    _require_complex_profile_work(frame, emitted_matrix_cells=2 * dimension * dimension)
    norms = _complex_frame_admitted(frame, normalized_overlaps=True)
    equiangular, common = _equiangular_complex_frame(frame, norms)
    tight, frame_operator, tight_residual = _tight_complex_frame(frame)
    return ComplexFrameProfileResult._from_kernel(
        frame,
        tight=tight,
        equiangular=equiangular,
        common_squared_overlap=(
            CanonicalRational.from_fraction(common)
            if equiangular and common is not None
            else None
        ),
        frame_operator=frame_operator,
        tight_residual=tight_residual,
    )


def mutually_unbiased_bases(
    dimension: int, bases: tuple[ComplexFrame, ...]
) -> MutuallyUnbiasedBasesResult:
    """Decide exact mutual unbiasedness of a bounded complex basis family."""

    dimension, bases = _admit_mub(dimension, bases)
    basis_count = len(bases)
    pair_count = basis_count * (basis_count - 1) // 2
    work = (pair_count + basis_count) * dimension * dimension * dimension
    output_cells = (basis_count + pair_count) * dimension * dimension
    if pair_count > MAX_COMPLEX_BASIS_PAIRS or work > MAX_COMPLEX_INNER_PRODUCT_WORK:
        raise OperationResourceAdmissionError(
            location=("bases",),
            code="frames.mub_work",
            message="MUB basis-pair work exceeds the admitted envelope",
        )
    if output_cells > MAX_COMPLEX_PROFILE_CELLS:
        raise OperationResourceAdmissionError(
            location=("bases",),
            code="frames.mub_output",
            message="MUB ledger output exceeds the admitted envelope",
        )
    basis_norms = tuple(
        _complex_frame_admitted(
            basis,
            normalized_overlaps=True,
            inner_product_output=True,
            estimate_operator=False,
        )
        for basis in bases
    )
    _require_mub_cross_overlap_heights(bases, basis_norms)
    unbiased = True
    basis_grams: list[tuple[tuple[GaussianRational, ...], ...]] = []
    for basis in bases:
        basis_grams.append(
            tuple(
                tuple(
                    GaussianRational.from_fractions(*_inner_product(left, right))
                    for right in basis.vectors
                )
                for left in basis.vectors
            )
        )
    cross_gram_squared: list[tuple[tuple[CanonicalRational, ...], ...]] = []
    for basis, norms in zip(bases, basis_norms, strict=True):
        for left_index in range(dimension):
            for right_index in range(left_index + 1, dimension):
                if _inner_product(
                    basis.vectors[left_index], basis.vectors[right_index]
                ) != (Fraction(0), Fraction(0)):
                    unbiased = False
        if any(norm <= 0 for norm in norms):
            unbiased = False
    for first in range(len(bases)):
        for second in range(first + 1, len(bases)):
            cross: list[tuple[CanonicalRational, ...]] = []
            for left_vector, left_norm in zip(
                bases[first].vectors, basis_norms[first], strict=True
            ):
                row: list[CanonicalRational] = []
                for right_vector, right_norm in zip(
                    bases[second].vectors, basis_norms[second], strict=True
                ):
                    real, imaginary = _inner_product(left_vector, right_vector)
                    if (
                        real * real + imaginary * imaginary
                    ) * dimension != left_norm * right_norm:
                        unbiased = False
                    row.append(
                        CanonicalRational.from_fraction(
                            (real * real + imaginary * imaginary)
                            / (left_norm * right_norm)
                        )
                    )
                cross.append(tuple(row))
            cross_gram_squared.append(tuple(cross))
    return MutuallyUnbiasedBasesResult._from_kernel(
        dimension=dimension,
        bases=bases,
        basis_grams=tuple(basis_grams),
        cross_gram_squared=tuple(cross_gram_squared),
        is_mutually_unbiased=unbiased,
    )


def sic_profile(frame: ComplexFrame) -> SicProfileResult:
    """Decide the exact SIC overlap equations for a complex vector family."""

    _admit_complex_frame(frame)
    _require_complex_profile_work(
        frame,
        emitted_matrix_cells=len(frame.vectors) ** 2
        + 2 * frame.dimension * frame.dimension,
    )
    norms = _complex_frame_admitted(
        frame, normalized_operator=True, normalized_overlaps=True
    )
    expected_count = frame.dimension * frame.dimension
    cardinality_residual = len(frame.vectors) - expected_count
    squared_overlaps: list[tuple[CanonicalRational, ...]] = []
    for left_vector, left_norm in zip(frame.vectors, norms, strict=True):
        row: list[CanonicalRational] = []
        for right_vector, right_norm in zip(frame.vectors, norms, strict=True):
            real, imaginary = _inner_product(left_vector, right_vector)
            row.append(
                CanonicalRational.from_fraction(
                    (real * real + imaginary * imaginary) / (left_norm * right_norm)
                )
            )
        squared_overlaps.append(tuple(row))
    common: Fraction | None = None
    equiangular = True
    for left_index in range(len(squared_overlaps)):
        for right_index in range(left_index + 1, len(squared_overlaps)):
            overlap = squared_overlaps[left_index][right_index].as_fraction()
            if common is None:
                common = overlap
            elif overlap != common:
                equiangular = False
    if not equiangular:
        common = None
    expected_overlap = Fraction(1, frame.dimension + 1)
    # A one-dimensional, one-line SIC has no off-diagonal pair from which to
    # observe a common value; its defining target is still canonical.
    if common is None and cardinality_residual != 0:
        equiangular = False
    if common is None and equiangular and cardinality_residual == 0:
        common = expected_overlap
        equiangular = True
    common_residual = (
        CanonicalRational.from_fraction(common - expected_overlap)
        if common is not None
        else None
    )
    tight, frame_operator, tight_residual = _tight_complex_frame(
        frame, normalized_projectors=True, norms=norms
    )
    is_sic = (
        cardinality_residual == 0
        and equiangular
        and common_residual is not None
        and common_residual.as_fraction() == 0
        and tight
    )
    return SicProfileResult._from_kernel(
        frame,
        is_sic=is_sic,
        cardinality_residual=cardinality_residual,
        equiangular=equiangular,
        common_squared_overlap=(
            CanonicalRational.from_fraction(common) if common is not None else None
        ),
        common_squared_overlap_residual=common_residual,
        squared_overlaps=tuple(squared_overlaps),
        frame_operator=frame_operator,
        tight_residual=tight_residual,
    )


MAX_DESIGN_STRENGTH = 5
MAX_DESIGN_MOMENTS = 4_096
MAX_DESIGN_EVAL_WORK = 5_000_000
MAX_PROJECTIVE_STRENGTH = 4


def _sphere_moment(exponents: tuple[int, ...], dimension: int) -> Fraction:
    """Exact normalized-surface moment of one monomial on S^{d-1}.

    Odd powers integrate to zero; even powers give a rational ratio of
    double factorials over the rising dimension ladder.
    """

    if any(exponent % 2 for exponent in exponents):
        return Fraction(0)
    numerator = Fraction(1)
    for exponent in exponents:
        for odd in range(1, exponent, 2):
            numerator *= odd
    total = sum(exponents)
    denominator = Fraction(1)
    term = dimension
    while term < dimension + total:
        denominator *= term
        term += 2
    return numerator / denominator


def _monomial_exponents(dimension: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate degree-exact exponent tuples in descending lex order."""

    if dimension == 1:
        return ((degree,),)
    families: list[tuple[int, ...]] = []
    for first in range(degree, -1, -1):
        for rest in _monomial_exponents(dimension - 1, degree - first):
            families.append((first, *rest))
    return tuple(families)


def spherical_design_verify(
    family: VectorFamily,
    weights: tuple[CanonicalRational, ...],
    strength: int,
) -> SphericalDesignResult:
    """Verify weighted cubature exactness against exact sphere moments."""

    if type(family) is not VectorFamily:
        raise OperationDomainValidationError(
            location=("family",),
            code="frames.design_family_type",
            message="a spherical design needs a vector family value",
        )
    if type(strength) is not int or not 1 <= strength <= MAX_DESIGN_STRENGTH:
        raise OperationDomainValidationError(
            location=("strength",),
            code="frames.design_strength_range",
            message="design strength exceeds the admitted range",
        )
    if len(weights) != len(family.vectors):
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_count",
            message="weights must have one entry per design point",
        )
    fractions = tuple(weight.as_fraction() for weight in weights)
    if any(value < 0 for value in fractions) or sum(fractions) != 1:
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_normalization",
            message="design weights must be nonnegative and sum to one",
        )
    dimension = family.dimension
    monomials: list[tuple[int, ...]] = []
    for degree in range(1, strength + 1):
        monomials.extend(_monomial_exponents(dimension, degree))
    if len(monomials) > MAX_DESIGN_MOMENTS:
        raise OperationResourceAdmissionError(
            location=("strength",),
            code="frames.design_moment_budget",
            message="design moment enumeration exceeds the admitted budget",
        )
    work = len(monomials) * max(1, len(family.vectors)) * max(1, dimension)
    if work > MAX_DESIGN_EVAL_WORK:
        raise OperationResourceAdmissionError(
            location=("family", "strength"),
            code="frames.design_evaluation_budget",
            message="design moment evaluation exceeds the admitted work bound",
        )
    first_failure: tuple[int, ...] | None = None
    for exponents in monomials:
        actual = Fraction(0)
        for vector, weight in zip(family.vectors, fractions, strict=True):
            monomial = weight
            for coordinate, exponent in zip(vector, exponents, strict=True):
                monomial *= coordinate**exponent
            actual += monomial
        if actual != _sphere_moment(exponents, dimension):
            first_failure = exponents
            break
    return SphericalDesignResult._from_kernel(
        family=family,
        weights=weights,
        strength=strength,
        is_design=first_failure is None,
        moment_count=len(monomials),
        first_failure=first_failure,
    )


def _complex_overlap_parts(
    left: tuple[GaussianRational, ...], right: tuple[GaussianRational, ...]
) -> tuple[Fraction, Fraction]:
    """Return the Hermitian overlap of two Gaussian-rational vectors."""

    real, imaginary = Fraction(0), Fraction(0)
    for left_entry, right_entry in zip(left, right, strict=True):
        left_real, left_imaginary = left_entry.as_fractions()
        right_real, right_imaginary = right_entry.as_fractions()
        real += left_real * right_real + left_imaginary * right_imaginary
        imaginary += left_real * right_imaginary - left_imaginary * right_real
    return real, imaginary


def projective_design_profile(
    frame: ComplexFrame,
    weights: tuple[CanonicalRational, ...],
    strength: int,
) -> ProjectiveDesignResult:
    """Decide the weighted Welch identity for a complex projective family."""

    from math import comb

    _admit_complex_frame(frame)
    if type(strength) is not int or not 1 <= strength <= MAX_PROJECTIVE_STRENGTH:
        raise OperationDomainValidationError(
            location=("strength",),
            code="frames.design_strength_range",
            message="design strength exceeds the admitted range",
        )
    if len(weights) != len(frame.vectors):
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_count",
            message="weights must have one entry per design point",
        )
    fractions = tuple(weight.as_fraction() for weight in weights)
    if any(value < 0 for value in fractions) or sum(fractions) != 1:
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_normalization",
            message="design weights must be nonnegative and sum to one",
        )
    norms: list[Fraction] = []
    for vector in frame.vectors:
        real, imaginary = _complex_overlap_parts(vector, vector)
        if imaginary != 0 or real <= 0:
            raise OperationDomainValidationError(
                location=("frame",),
                code="frames.design_zero_vector",
                message="projective representatives must be nonzero",
            )
        norms.append(real)
    total = Fraction(0)
    for left_index, left_vector in enumerate(frame.vectors):
        for right_index, right_vector in enumerate(frame.vectors):
            real, imaginary = _complex_overlap_parts(left_vector, right_vector)
            overlap = (real * real + imaginary * imaginary) / (
                norms[left_index] * norms[right_index]
            )
            total += fractions[left_index] * fractions[right_index] * overlap**strength
    target = Fraction(1, comb(frame.dimension + strength - 1, strength))
    return ProjectiveDesignResult._from_kernel(
        frame=frame,
        weights=weights,
        strength=strength,
        is_design=total == target,
        welch_value=CanonicalRational.from_fraction(total),
        welch_target=CanonicalRational.from_fraction(target),
    )


def _cyclotomic_modulus_coefficients(order: int) -> tuple[int, ...]:
    """Return ascending coefficients of Phi_order via a maintained backend."""

    from sympy import Poly, Symbol, cyclotomic_poly

    coefficients = Poly(cyclotomic_poly(order, Symbol("z")), Symbol("z")).all_coeffs()
    ascending = tuple(int(value) for value in reversed(coefficients))
    if ascending[-1] != 1 or len(ascending) - 1 != euler_phi(order):
        raise OperationDomainValidationError(
            location=("order",),
            code="frames.cyclotomic_backend_shape",
            message="cyclotomic backend did not preserve the exact modulus",
        )
    return ascending


def _cyclo_add(left: list[Fraction], right: list[Fraction]) -> list[Fraction]:
    return [a + b for a, b in zip(left, right, strict=True)]


def _cyclo_reduce(
    coefficients: list[Fraction], modulus: tuple[int, ...], degree: int
) -> list[Fraction]:
    """Reduce ascending coefficients modulo a monic cyclotomic modulus."""

    reduced = list(coefficients)
    while len(reduced) > degree:
        top = reduced.pop()
        if top:
            offset = len(reduced) - degree
            for position in range(degree):
                reduced[offset + position] -= top * modulus[position]
    return reduced + [Fraction(0)] * (degree - len(reduced))


def _cyclo_mul(
    left: list[Fraction],
    right: list[Fraction],
    modulus: tuple[int, ...],
    degree: int,
) -> list[Fraction]:
    product = [Fraction(0)] * (len(left) + len(right) - 1)
    for left_index, left_value in enumerate(left):
        if not left_value:
            continue
        for right_index, right_value in enumerate(right):
            if right_value:
                product[left_index + right_index] += left_value * right_value
    return _cyclo_reduce(product, modulus, degree)


def _cyclo_conj_power(exponent: int, order: int) -> int:
    return (-exponent) % order


def _cyclo_reduce_power(
    exponent: int, modulus: tuple[int, ...], degree: int, order: int
) -> list[Fraction]:
    unit = [Fraction(0)] * (exponent + 1)
    unit[exponent] = Fraction(1)
    return _cyclo_reduce(unit, modulus, degree)


def _scalar_fractions(scalar: CyclotomicScalar) -> list[Fraction]:
    return [value.as_fraction() for value in scalar.coefficients]


def _admit_cyclotomic_frame(frame: CyclotomicFrame) -> tuple[int, tuple[int, ...]]:
    """Admit one cyclotomic frame and return its order and modulus."""

    if type(frame) is not CyclotomicFrame:
        raise OperationDomainValidationError(
            location=("frame",),
            code="frames.cyclotomic_frame_type",
            message="a cyclotomic profile needs a cyclotomic frame value",
        )
    for vector in frame.vectors:
        for scalar in vector:
            for component in scalar.coefficients:
                try:
                    require_bounded_rational(
                        component,
                        max_digits=MAX_CYCLOTOMIC_COMPONENT_DIGITS,
                        label="cyclotomic component",
                    )
                except ValueError:
                    raise OperationResourceAdmissionError(
                        location=("frame",),
                        code="frames.cyclotomic_component_height",
                        message="cyclotomic components exceed the admitted height",
                    ) from None
    cells = len(frame.vectors) * frame.dimension
    if cells * euler_phi(frame.order) ** 2 > MAX_COMPLEX_INNER_PRODUCT_WORK:
        raise OperationResourceAdmissionError(
            location=("frame",),
            code="frames.cyclotomic_inner_product_work",
            message="cyclotomic overlap work exceeds the admitted bound",
        )
    return frame.order, _cyclotomic_modulus_coefficients(frame.order)


def _cyclo_inner_parts(
    left: tuple[CyclotomicScalar, ...],
    right: tuple[CyclotomicScalar, ...],
    modulus: tuple[int, ...],
    degree: int,
    order: int,
) -> list[Fraction]:
    """Return the Hermitian overlap <left|right> as reduced coefficients."""

    total = [Fraction(0)] * degree
    for left_scalar, right_scalar in zip(left, right, strict=True):
        for left_index, left_value in enumerate(_scalar_fractions(left_scalar)):
            if not left_value:
                continue
            conjugated = _cyclo_reduce_power(
                _cyclo_conj_power(left_index, order), modulus, degree, order
            )
            scaled = [left_value * value for value in conjugated]
            product = _cyclo_mul(
                scaled, _scalar_fractions(right_scalar), modulus, degree
            )
            total = _cyclo_add(total, product)
    return total


def _cyclo_norm_squared(
    vector: tuple[CyclotomicScalar, ...],
    modulus: tuple[int, ...],
    degree: int,
    order: int,
) -> list[Fraction]:
    return _cyclo_inner_parts(vector, vector, modulus, degree, order)


def _cyclo_is_zero(values: list[Fraction]) -> bool:
    return all(not value for value in values)


def cyclotomic_sic_profile(frame: CyclotomicFrame) -> CyclotomicSicResult:
    """Decide the exact SIC equations over cyclotomic projective representatives."""

    order, modulus = _admit_cyclotomic_frame(frame)
    degree = euler_phi(order)
    dimension = frame.dimension
    count = len(frame.vectors)
    cardinality_residual = count - dimension * dimension
    norms = [
        _cyclo_norm_squared(vector, modulus, degree, order) for vector in frame.vectors
    ]
    for norm in norms:
        if _cyclo_is_zero(norm):
            raise OperationDomainValidationError(
                location=("frame",),
                code="frames.cyclotomic_zero_vector",
                message="projective representatives must be nonzero",
            )
    overlaps: list[list[list[Fraction]]] = []
    for left in frame.vectors:
        row: list[list[Fraction]] = []
        for right in frame.vectors:
            overlap = _cyclo_inner_parts(left, right, modulus, degree, order)
            squared = _cyclo_mul(
                overlap,
                _cyclo_conj_list(overlap, modulus, degree, order),
                modulus,
                degree,
            )
            row.append(squared)
        overlaps.append(row)
    equiangular = True
    for left_index in range(count):
        for right_index in range(left_index + 1, count):
            left_norm = norms[left_index]
            right_norm = norms[right_index]
            scaled = _cyclo_mul(
                overlaps[left_index][right_index],
                [Fraction(dimension + 1)] + [Fraction(0)] * (degree - 1),
                modulus,
                degree,
            )
            difference = _cyclo_add(
                scaled,
                [
                    -value
                    for value in _cyclo_mul(left_norm, right_norm, modulus, degree)
                ],
            )
            if not _cyclo_is_zero(difference):
                equiangular = False
    is_sic = cardinality_residual == 0 and equiangular and count > 0
    retained_overlaps = tuple(
        tuple(
            CyclotomicScalar._from_kernel(
                order=order,
                coefficients=tuple(
                    CanonicalRational.from_fraction(value) for value in row_entry
                ),
            )
            for row_entry in row
        )
        for row in overlaps
    )
    retained_norms = tuple(
        CyclotomicScalar._from_kernel(
            order=order,
            coefficients=tuple(
                CanonicalRational.from_fraction(value) for value in norm
            ),
        )
        for norm in norms
    )
    return CyclotomicSicResult._from_kernel(
        frame=frame,
        is_sic=is_sic,
        cardinality_residual=cardinality_residual,
        equiangular=equiangular,
        squared_overlaps=retained_overlaps,
        norms=retained_norms,
    )


def _cyclo_conj_list(
    values: list[Fraction], modulus: tuple[int, ...], degree: int, order: int
) -> list[Fraction]:
    """Conjugate a reduced coefficient list term by term."""

    total = [Fraction(0)] * degree
    for index, value in enumerate(values):
        if value:
            reduced = _cyclo_reduce_power(
                _cyclo_conj_power(index, order), modulus, degree, order
            )
            total = _cyclo_add(total, [value * entry for entry in reduced])
    return total


def cyclotomic_sic_povm(frame: CyclotomicFrame) -> CyclotomicSicPovmResult:  # noqa: C901
    """Return exact SIC effects with one common cyclotomic denominator.

    Each effect is ``M_i / (d * D)`` with ``M_i = |v_i><v_i| Prod_{j != i} n_j``
    and ``D = Prod_j n_j``; projector identities are verified division-free
    (``M_i^2 = n_i M_i``, ``Tr M_i = n_i``) and the effects sum to identity.
    """

    order, modulus = _admit_cyclotomic_frame(frame)
    degree = euler_phi(order)
    dimension = frame.dimension
    profile = cyclotomic_sic_profile(frame)
    if not profile.is_sic:
        raise OperationDomainValidationError(
            location=("frame",),
            code="frames.cyclotomic_povm_not_sic",
            message="POVM effects require an exact SIC frame",
        )
    vectors = [
        [_scalar_fractions(scalar) for scalar in vector] for vector in frame.vectors
    ]
    norms = [
        _cyclo_norm_squared(vector, modulus, degree, order) for vector in frame.vectors
    ]
    # Rank-one projectors M_i = |v_i><v_i|, verified division-free:
    # M_i^2 = n_i M_i and Tr M_i = n_i with n_i = <v_i|v_i>.
    outer: list[list[list[list[Fraction]]]] = []
    for vector in vectors:
        conjugated = [
            _cyclo_conj_list(entry, modulus, degree, order) for entry in vector
        ]
        outer.append(
            [
                [
                    _cyclo_mul(vector[row], conjugated[column], modulus, degree)
                    for column in range(dimension)
                ]
                for row in range(dimension)
            ]
        )
    for matrix, norm in zip(outer, norms, strict=True):
        square = []
        for row in range(dimension):
            square_row = []
            for column in range(dimension):
                entry = [Fraction(0)] * degree
                for k in range(dimension):
                    entry = _cyclo_add(
                        entry,
                        _cyclo_mul(matrix[row][k], matrix[k][column], modulus, degree),
                    )
                square_row.append(entry)
            square.append(square_row)
        scaled = [
            [_cyclo_mul(entry, norm, modulus, degree) for entry in row]
            for row in matrix
        ]
        for row in range(dimension):
            for column in range(dimension):
                if not _cyclo_is_zero(
                    _cyclo_add(
                        square[row][column],
                        [-value for value in scaled[row][column]],
                    )
                ):
                    raise OperationDomainValidationError(
                        location=("frame",),
                        code="frames.cyclotomic_projector_identity",
                        message="POVM numerators must satisfy the projector identity",
                    )
        trace = [Fraction(0)] * degree
        for row in range(dimension):
            trace = _cyclo_add(trace, matrix[row][row])
        if not _cyclo_is_zero(_cyclo_add(trace, [-value for value in norm])):
            raise OperationDomainValidationError(
                location=("frame",),
                code="frames.cyclotomic_projector_trace",
                message="POVM numerators must carry the vector norm as trace",
            )
    # Common denominator D = Prod n_j; effect i is M_i Prod_{j != i} n_j / (d D).
    denominator = [Fraction(1)] + [Fraction(0)] * (degree - 1)
    for norm in norms:
        denominator = _cyclo_mul(denominator, norm, modulus, degree)
    numerators = []
    for excluded, matrix in enumerate(outer):
        cofactor = [Fraction(1)] + [Fraction(0)] * (degree - 1)
        for index, norm in enumerate(norms):
            if index != excluded:
                cofactor = _cyclo_mul(cofactor, norm, modulus, degree)
        numerators.append(
            [
                [_cyclo_mul(entry, cofactor, modulus, degree) for entry in row]
                for row in matrix
            ]
        )
    # Effects sum to identity: Sum M_i Prod_{j != i} n_j = d D I.
    for row in range(dimension):
        for column in range(dimension):
            total = [Fraction(0)] * degree
            for matrix in numerators:
                total = _cyclo_add(total, matrix[row][column])
            target = (
                [dimension * value for value in denominator]
                if row == column
                else [Fraction(0)] * degree
            )
            if not _cyclo_is_zero(_cyclo_add(total, [-value for value in target])):
                raise OperationDomainValidationError(
                    location=("frame",),
                    code="frames.cyclotomic_povm_resolution",
                    message="POVM effects must resolve the identity",
                )

    def _retain(values: list[Fraction]) -> CyclotomicScalar:
        return CyclotomicScalar._from_kernel(
            order=order,
            coefficients=tuple(
                CanonicalRational.from_fraction(value) for value in values
            ),
        )

    return CyclotomicSicPovmResult._from_kernel(
        frame=frame,
        effect_denominator=_retain([dimension * value for value in denominator]),
        effect_numerators=tuple(
            tuple(tuple(_retain(entry) for entry in row) for row in matrix)
            for matrix in numerators
        ),
    )
