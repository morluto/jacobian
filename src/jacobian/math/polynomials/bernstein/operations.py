"""Exact separable monomial-to-Bernstein maps, with one native admission."""

from fractions import Fraction
from itertools import product
from math import comb, lcm, prod
from time import monotonic

from flint import fmpq

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    OperationExecutionTimeoutError,
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
)
from jacobian.canonical import format_canonical_integer
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.analysis.intervals import RationalBox
from jacobian.math.polynomials.bernstein.values import (
    Multidegree,
    RationalBernsteinPolynomial,
)
from jacobian.math.polynomials.values import RationalPolynomial

MAX_TENSOR_COEFFICIENTS = 65536
MAX_REPRESENTATION_CHARS = 4_000_000
MAX_WEIGHTED_WORK = 20_000_000
MAX_COMPONENT_DIGITS = 8192
BERNSTEIN_WALL_SECONDS = 120.0
_TRUSTED_TENSOR_TOKEN = object()


def _mark_trusted_tensor(
    value: RationalBernsteinPolynomial,
) -> RationalBernsteinPolynomial:
    """Retain native producer provenance outside the serialized value."""
    object.__setattr__(
        value,
        "_jacobian_bernstein_trust",
        (_TRUSTED_TENSOR_TOKEN, id(value)),
    )
    return value


def _is_trusted_tensor(value: RationalBernsteinPolynomial) -> bool:
    """Recognize this exact native object; copies and JSON values are untrusted."""
    return value.__dict__.get("_jacobian_bernstein_trust") == (
        _TRUSTED_TENSOR_TOKEN,
        id(value),
    )


def _reject(message: str) -> None:
    raise OperationDomainValidationError(
        location=("polynomial", "box", "multidegree"),
        code="polynomial.bernstein_admission",
        message=message,
    )


def _exceeds_budget(message: str) -> None:
    raise OperationResourceAdmissionError(
        location=("polynomial", "box", "multidegree"),
        code="polynomial.bernstein_admission",
        message=message,
    )


def _digits(value: int) -> int:
    return len(format_canonical_integer(abs(value)))


def _denominator_digits(value: int) -> int:
    return 0 if value == 1 else len(format_canonical_integer(value))


def _tensor_size(multidegree: Multidegree) -> int:
    size = 1
    for degree in multidegree:
        if type(degree) is not int or degree < 0:
            _reject("multidegrees must be nonnegative integers")
        if degree >= MAX_TENSOR_COEFFICIENTS // size:
            _exceeds_budget("Bernstein tensor exceeds 65536 coefficients")
        size *= degree + 1
    return size


def _admit(
    polynomial: RationalPolynomial,
    box: RationalBox,
    multidegree: Multidegree,
) -> tuple[tuple[tuple[int, ...], ...], bool]:
    dimension = len(polynomial.variables)
    if box.variables != polynomial.variables or len(multidegree) != dimension:
        _reject(
            "box and multidegree must follow the polynomial's complete ordered axes"
        )
    size = _tensor_size(multidegree)
    if any(i.lower == i.upper for i in box.intervals):
        _reject("Bernstein boxes require strictly positive width on every axis")
    terms = polynomial.polynomial.terms
    exponents = tuple(
        tuple(sorted({t.exponents[i] for t in terms})) for i in range(dimension)
    )
    degrees = tuple(max(es, default=0) for es in exponents)
    if any(e > m for e, m in zip(degrees, multidegree, strict=True)):
        _reject("multidegree must dominate every source coordinate degree")
    # A rectangular support can use separable tensor contractions.  This is
    # the actual kernel cost for dense inputs; the sparse path below retains
    # the source-term cost for genuinely sparse polynomials.
    dense = bool(terms) and len(terms) == prod(e + 1 for e in degrees)

    # A common denominator divides the product of source denominators,
    # endpoint denominator products to each coordinate degree, and all
    # binomial(m,j), j<=degree. Bound binomial(m,j) by m**j without expanding it.
    source_denominator = 1
    source_denominator_digits = 0
    for term in terms:
        if _denominator_digits(term.coefficient.den) > MAX_COMPONENT_DIGITS:
            source_denominator_digits = MAX_COMPONENT_DIGITS + 1
            break
        source_denominator = lcm(source_denominator, term.coefficient.den)
        if source_denominator.bit_length() > MAX_COMPONENT_DIGITS * 4:
            source_denominator_digits = MAX_COMPONENT_DIGITS + 1
            break
        source_denominator_digits = _digits(source_denominator)
    denominator = source_denominator_digits
    magnitude = max((_digits(t.coefficient.num) for t in terms), default=1)
    binomial_digits = 0
    for es, m, interval in zip(exponents, multidegree, box.intervals, strict=True):
        e = max(es, default=0)
        elevated = max((power for power in es if power < m), default=0)
        endpoint = max(_digits(interval.lower.num), _digits(interval.upper.num))
        denominator += e * (
            _denominator_digits(interval.lower.den)
            + _denominator_digits(interval.upper.den)
        )
        if elevated:
            # Every denominator in comb(e,j)/comb(m,j) divides a product of
            # at most e positive integers no larger than m.  This deliberately
            # bounds the common denominator without constructing the LCM of a
            # potentially huge binomial row during admission.
            denominator += elevated * _digits(max(1, m))
        # |a|+|b-a| < 3*10**endpoint; the binomial ratio is at most one.
        magnitude += e * (endpoint + 1)
        binomial_digits += elevated * _digits(max(1, m))
    height = (
        denominator + magnitude + len(str(max(1, len(terms)))) + binomial_digits + 3
    )
    if height > MAX_COMPONENT_DIGITS:
        _exceeds_budget(
            "Bernstein rational growth exceeds the 8192-digit component envelope"
        )
    # Kernel rational cross-products fit 4*height digits. Canonical input
    # intervals own endpoint ordering; equality detects point boxes without
    # replaying their large-rational comparisons.
    cache_size = sum(
        len(es) * (m + 1) for es, m in zip(exponents, multidegree, strict=True)
    )
    source_chars = sum(
        _digits(t.coefficient.num)
        + len(format_canonical_integer(t.coefficient.den))
        + 128
        for t in terms
    )
    source_chars += sum(
        _digits(q.num) + len(format_canonical_integer(q.den)) + 128
        for i in box.intervals
        for q in (i.lower, i.upper)
    )
    if (size + cache_size) * (
        2 * height + 64
    ) + source_chars > MAX_REPRESENTATION_CHARS:
        _exceeds_budget(
            "Bernstein tensor, axis maps, and source exceed the representation budget"
        )
    # comb(k,j) uses at most j integer steps; powers and per-axis binomial
    # rows are also covered. Dense inputs are contracted one axis at a time,
    # so their work is proportional to the tensor size and axis widths rather
    # than to the product of tensor size and source support.
    if dense:
        work = size * (sum(e + 1 for e in degrees) + 1)
    else:
        work = size * (len(terms) * (dimension + 1) + 1)
    # Each power-row entry performs bounded rational powers and cross-products;
    # each output-row entry performs one weighted term and an accumulation.
    work += sum(
        (m + 1) * sum(4 if e == m else 4 * (e + 1) + 4 for e in es)
        for es, m in zip(exponents, multidegree, strict=True)
    )
    if work * (1 + height // 64) ** 2 > MAX_WEIGHTED_WORK:
        _exceeds_budget(
            "Bernstein conversion exceeds the height-weighted arithmetic budget"
        )
    return exponents, dense


def _monomial_row(lower: fmpq, upper: fmpq, e: int, m: int) -> tuple[fmpq, ...]:
    if e == m:
        # The polar form of x**m is the product of its m arguments.
        if not lower:
            return (fmpq(0),) * m + (upper**m,)
        ratio = upper / lower
        row = [lower**m]
        for _ in range(m):
            row.append(row[-1] * ratio)
        return tuple(row)

    width = upper - lower
    # Initial forward differences of the degree-e polynomial in the row index.
    differences = [
        comb(e, j) * lower ** (e - j) * width**j / comb(m, j) for j in range(e + 1)
    ]
    row = [differences[0]]
    for _ in range(m):
        for j in range(e):
            differences[j] += differences[j + 1]
        row.append(differences[0])
    return tuple(row)


def _contract_axis(
    values: list[fmpq],
    shape: tuple[int, ...],
    axis: int,
    rows: dict[int, tuple[fmpq, ...]],
    target_degree: int,
) -> tuple[list[fmpq], tuple[int, ...]]:
    """Contract one tensor axis with the monomial-to-Bernstein rows."""
    source_degree = shape[axis] - 1
    after = prod(shape[axis + 1 :])
    before = prod(shape[:axis])
    target_shape = (*shape[:axis], target_degree + 1, *shape[axis + 1 :])
    output: list[fmpq] = []
    for prefix in range(before):
        for target in range(target_degree + 1):
            for suffix in range(after):
                value = fmpq(0)
                for source in range(source_degree + 1):
                    value += (
                        values[(prefix * (source_degree + 1) + source) * after + suffix]
                        * rows[source][target]
                    )
                output.append(value)
    return output, target_shape


def _checkpoint(deadline: float) -> None:
    request_checkpoint("during Bernstein conversion")
    if monotonic() >= deadline:
        raise OperationExecutionTimeoutError("Bernstein conversion deadline expired")


def bernstein_coefficients(
    polynomial: RationalPolynomial,
    box: RationalBox,
    multidegree: Multidegree | list[int],
) -> RationalBernsteinPolynomial:
    """Return exact tensor coordinates on a nondegenerate rational box."""
    execution = current_request_execution()
    started = monotonic() if execution is None else execution.started_at
    deadline = started + BERNSTEIN_WALL_SECONDS
    if execution is not None and execution.deadline is not None:
        deadline = min(deadline, execution.deadline)
    bind_request_deadline(deadline)
    _checkpoint(deadline)
    if len(multidegree) != len(polynomial.variables):
        _reject(
            "box and multidegree must follow the polynomial's complete ordered axes"
        )
    multidegree = tuple(multidegree)
    exponents, dense = _admit(polynomial, box, multidegree)
    _checkpoint(deadline)
    axis_maps: list[dict[int, tuple[fmpq, ...]]] = []
    for es, m, interval in zip(exponents, multidegree, box.intervals, strict=True):
        maps: dict[int, tuple[fmpq, ...]] = {}
        if not es:
            axis_maps.append(maps)
            continue
        if 0 in es:
            maps[0] = (fmpq(1),) * (m + 1)
        active = tuple(e for e in es if e != 0)
        if not active:
            axis_maps.append(maps)
            continue
        lower = fmpq(*interval.lower.as_integer_ratio())
        upper = fmpq(*interval.upper.as_integer_ratio())
        for e in active:
            _checkpoint(deadline)
            maps[e] = _monomial_row(lower, upper, e, m)
        axis_maps.append(maps)
    terms = tuple(
        (fmpq(*t.coefficient.as_integer_ratio()), t.exponents)
        for t in polynomial.polynomial.terms
    )
    if dense:
        source_shape = tuple(
            e + 1 for e in tuple(max(es, default=0) for es in exponents)
        )
        source_strides = tuple(
            prod(source_shape[i + 1 :]) for i in range(len(source_shape))
        )
        values = [fmpq(0)] * prod(source_shape)
        for coefficient, powers in terms:
            offset = sum(
                power * stride
                for power, stride in zip(powers, source_strides, strict=True)
            )
            values[offset] = coefficient
        shape = source_shape
        for axis, rows in enumerate(axis_maps):
            _checkpoint(deadline)
            values, shape = _contract_axis(values, shape, axis, rows, multidegree[axis])
        coefficients = [
            CanonicalRational.model_construct(
                num=int(value.numerator),
                den=int(value.denominator),
            )
            for value in values
        ]
        result = _mark_trusted_tensor(
            RationalBernsteinPolynomial.model_construct(
                polynomial=polynomial,
                box=box,
                multidegree=multidegree,
                coefficients=tuple(coefficients),
            )
        )
        _checkpoint(deadline)
        return result
    coefficients = []
    for index in product(*(range(m + 1) for m in multidegree)):
        _checkpoint(deadline)
        value = fmpq(0)
        for coefficient, powers in terms:
            contribution = coefficient
            for i, e in enumerate(powers):
                contribution *= axis_maps[i][e][index[i]]
            value += contribution
        # FLINT already returns a reduced rational. Do not repeat gcd work.
        coefficients.append(
            CanonicalRational.model_construct(
                num=int(value.numerator),
                den=int(value.denominator),
            )
        )
    result = _mark_trusted_tensor(
        RationalBernsteinPolynomial.model_construct(
            polynomial=polynomial,
            box=box,
            multidegree=multidegree,
            coefficients=tuple(coefficients),
        )
    )

    _checkpoint(deadline)
    return result


def verify_bernstein_coefficients(claim: RationalBernsteinPolynomial) -> bool:
    """Verify tensor coefficients against the retained polynomial and box."""
    if not isinstance(claim, RationalBernsteinPolynomial):
        return False
    try:
        expected = bernstein_coefficients(
            claim.polynomial, claim.box, claim.multidegree
        )
        return expected.coefficients == claim.coefficients
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def _restriction_admit(
    parent: RationalBernsteinPolynomial,
    child: RationalBox,
) -> tuple[tuple[Fraction, Fraction] | None, ...]:
    if child.variables != parent.box.variables:
        _reject("restriction child must follow the parent's complete ordered axes")
    ratios: list[tuple[Fraction, Fraction] | None] = []
    parameter_growth = 0
    triangular_work = 0
    for axis, (degree, parent_interval, child_interval) in enumerate(
        zip(parent.multidegree, parent.box.intervals, child.intervals, strict=True)
    ):
        parent_lower = fmpq(*parent_interval.lower.as_integer_ratio())
        parent_upper = fmpq(*parent_interval.upper.as_integer_ratio())
        child_lower = fmpq(*child_interval.lower.as_integer_ratio())
        child_upper = fmpq(*child_interval.upper.as_integer_ratio())
        if parent_lower >= parent_upper:
            _reject("restriction requires a nondegenerate parent on every axis")
        if child_lower >= child_upper:
            _reject("restriction requires a nondegenerate child on every axis")
        if child_lower < parent_lower or child_upper > parent_upper:
            _reject("restriction child must be contained in the parent box")
        if (
            (parent_lower == child_lower and parent_upper == child_upper)
            or degree == 0
            or not any(
                term.exponents[axis] for term in parent.polynomial.polynomial.terms
            )
        ):
            ratios.append(None)
            continue
        alpha_value = (child_lower - parent_lower) / (parent_upper - parent_lower)
        beta_value = (child_upper - parent_lower) / (parent_upper - parent_lower)
        alpha = Fraction(int(alpha_value.numerator), int(alpha_value.denominator))
        beta = Fraction(int(beta_value.numerator), int(beta_value.denominator))
        ratios.append((alpha, beta))
        parameters = []
        if alpha != 0:
            parameters.append(alpha)
        if beta != 1:
            parameters.append((beta - alpha) / (1 - alpha))
        parameter_growth += sum(
            degree * _digits(parameter.denominator - 1) for parameter in parameters
        )
        triangular_work += 3 * len(parameters) * (degree + 1)

    if not triangular_work:
        return tuple(ratios)

    # All input coefficients can be lifted to one common denominator. Each
    # de Casteljau pass preserves that shared denominator apart from one
    # factor of the split-parameter denominator per level. There are at most
    # two triangular passes on each axis. This bounds intermediates without
    # multiplying unrelated reduced denominators at every interpolation.
    common_denominator = 1
    for coefficient in parent.coefficients:
        common_denominator = lcm(common_denominator, coefficient.den)
        if common_denominator.bit_length() > MAX_COMPONENT_DIGITS * 4:
            _exceeds_budget(
                "Bernstein restriction rational growth exceeds the 8192-digit envelope"
            )
    common_denominator_digits = _digits(common_denominator)
    # On the common denominator D, interpolation at u/v maps adjacent
    # numerators to (v-u)*a + u*b. Its absolute value is at most
    # v*max(abs(a),abs(b)), since 0 <= u <= v. Each level therefore
    # adds at most ceil(log10(v)) digits to both components.
    lifted_numerator_digits = max(
        _digits(coefficient.num)
        + (
            0
            if coefficient.den == common_denominator
            else common_denominator_digits - _digits(coefficient.den) + 1
        )
        for coefficient in parent.coefficients
    )
    output_height = (
        max(common_denominator_digits, lifted_numerator_digits) + parameter_growth
    )
    if output_height > MAX_COMPONENT_DIGITS:
        _exceeds_budget(
            "Bernstein restriction rational growth exceeds the 8192-digit envelope"
        )
    size = prod(m + 1 for m in parent.multidegree)
    # Two triangular passes per axis, each interpolation performing two
    # multiplications and one addition.
    work = size * (triangular_work + 1)
    if work * (1 + output_height // 64) ** 2 > MAX_WEIGHTED_WORK:
        _exceeds_budget(
            "Bernstein restriction exceeds the height-weighted arithmetic budget"
        )
    return tuple(ratios)


def _split_fiber(
    values: list[Fraction],
    parameter: Fraction,
) -> tuple[list[Fraction], list[Fraction]]:
    left = [values[0]]
    right = [values[-1]]
    current = values
    for _ in range(1, len(values)):
        current = [
            (1 - parameter) * current[i] + parameter * current[i + 1]
            for i in range(len(current) - 1)
        ]
        left.append(current[0])
        right.append(current[-1])
    right.reverse()
    return left, right


def _restrict_axis(
    values: list[Fraction],
    shape: tuple[int, ...],
    axis: int,
    alpha: Fraction,
    beta: Fraction,
) -> list[Fraction]:
    width = shape[axis]
    after = prod(shape[axis + 1 :])
    before = prod(shape[:axis])
    output: list[Fraction] = []
    for prefix in range(before):
        fibers = [
            [
                values[(prefix * width + source) * after + suffix]
                for source in range(width)
            ]
            for suffix in range(after)
        ]
        restricted_fibers = []
        for fiber in fibers:
            if alpha == 0:
                segment = fiber
            else:
                _, segment = _split_fiber(fiber, alpha)
            if beta == 1:
                restricted_fibers.append(segment)
            else:
                parameter = (beta - alpha) / (1 - alpha)
                restricted, _ = _split_fiber(segment, parameter)
                restricted_fibers.append(restricted)
        for target in range(width):
            for suffix in range(after):
                output.append(restricted_fibers[suffix][target])
    return output


def _restrict_trusted(
    parent: RationalBernsteinPolynomial,
    child: RationalBox,
) -> RationalBernsteinPolynomial:
    execution = current_request_execution()
    started = monotonic() if execution is None else execution.started_at
    deadline = started + BERNSTEIN_WALL_SECONDS
    if execution is not None and execution.deadline is not None:
        deadline = min(deadline, execution.deadline)
    bind_request_deadline(deadline)
    _checkpoint(deadline)
    ratios = _restriction_admit(parent, child)
    shape = tuple(m + 1 for m in parent.multidegree)
    values = [coefficient.as_fraction() for coefficient in parent.coefficients]
    for axis, ratio in enumerate(ratios):
        if ratio is None:
            continue
        alpha, beta = ratio
        _checkpoint(deadline)
        values = _restrict_axis(values, shape, axis, alpha, beta)
    coefficients = tuple(CanonicalRational.from_fraction(value) for value in values)
    result = _mark_trusted_tensor(
        RationalBernsteinPolynomial.model_construct(
            polynomial=parent.polynomial,
            box=child,
            multidegree=parent.multidegree,
            coefficients=coefficients,
        )
    )
    _checkpoint(deadline)
    return result


def restrict_bernstein(
    parent: RationalBernsteinPolynomial,
    child: RationalBox,
) -> RationalBernsteinPolynomial:
    """Restrict a source-bound Bernstein tensor to a rational subbox."""
    if not _is_trusted_tensor(parent) and not verify_bernstein_coefficients(parent):
        _reject("restriction parent coefficients do not match their source and box")
    return _restrict_trusted(parent, child)


def verify_bernstein_restriction(
    parent: RationalBernsteinPolynomial,
    claim: RationalBernsteinPolynomial,
) -> bool:
    """Verify a serialized child tensor is the exact restriction of its parent."""
    if not isinstance(parent, RationalBernsteinPolynomial) or not isinstance(
        claim, RationalBernsteinPolynomial
    ):
        return False
    try:
        if (
            parent.polynomial != claim.polynomial
            or parent.multidegree != claim.multidegree
        ):
            return False
        if not verify_bernstein_coefficients(parent):
            return False
        expected = _restrict_trusted(parent, claim.box)
        return expected.coefficients == claim.coefficients
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


__all__ = [
    "bernstein_coefficients",
    "restrict_bernstein",
    "verify_bernstein_coefficients",
    "verify_bernstein_restriction",
]
