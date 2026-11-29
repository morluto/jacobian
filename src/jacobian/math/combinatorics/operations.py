"""Supported native APIs for exact classical combinatorial numbers."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from fractions import Fraction
from itertools import pairwise, product
from typing import Literal, NoReturn

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
    request_execution,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics._counting_process import evaluate_count
from jacobian.math.combinatorics._progression_hypergraph_models import (
    MAX_GROUP_ORDER,
    ProgressionHypergraphResult,
    ProgressionVertexBinding,
    progression_edge_bound,
)
from jacobian.math.combinatorics._recurrence_admission import (
    _admit_linear_recurrence,
    _admit_p_recursive_recurrence,
    _admit_series,
    _rational_series_work_units,
)
from jacobian.math.combinatorics._recurrence_models import (
    MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
    MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS,
    MAX_LINEAR_RECURRENCE_INDEX,
    MAX_LINEAR_RECURRENCE_ORDER,
    MAX_LINEAR_RECURRENCE_REQUESTED_INDICES,
    MAX_RATIONAL_SERIES_TRUNCATION_ORDER,
    MAX_RATIONAL_SERIES_WORK_UNITS,
    IndexedRationalValue,
    LinearRecurrenceEvaluationResult,
    PolynomialCoefficientRecurrenceEvaluationResult,
    RationalGeneratingFunctionCoefficientsResult,
    _require_bounded_rational,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    MAX_EDGES,
    MAX_TOTAL_INCIDENCES,
    FiniteHypergraph,
)
from jacobian.math.groups.finite_abelian import (
    FiniteAbelianGroupElement,
    FiniteAbelianProductGroup,
)
from jacobian.math.polynomials.series._models import TruncatedSeries


def _nonnegative(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OperationDomainValidationError(
            location=(name,),
            code="combinatorics.nonnegative_integer_required",
            message=f"{name} must be a nonnegative integer",
        )
    return value


def _pair(n: int, k: int) -> tuple[int, int]:
    return _nonnegative(n, name="n"), _nonnegative(k, name="k")


MAX_COUNTING_INDEX = 10_000
MAX_SPARSE_COUNTING_INDEX = 10**15
MAX_COUNTING_MULTIPLICATIVE_STEPS = 100_000
MAX_MULTINOMIAL_PARTS = 256
MAX_MULTINOMIAL_TOTAL = MAX_COUNTING_INDEX


def _bounded_counting_index(value: int, *, name: str) -> int:
    value = _nonnegative(value, name=name)
    if value > MAX_COUNTING_INDEX:
        raise OperationDomainValidationError(
            location=(name,),
            code="combinatorics.counting_index_out_of_range",
            message=f"{name} exceeds the {MAX_COUNTING_INDEX}-element counting bound",
        )
    return value


def _bounded_sparse_counting_index(value: int, *, name: str) -> int:
    value = _nonnegative(value, name=name)
    if value > MAX_SPARSE_COUNTING_INDEX:
        raise OperationDomainValidationError(
            location=(name,),
            code="combinatorics.sparse_counting_index_out_of_range",
            message=(
                f"{name} exceeds the {MAX_SPARSE_COUNTING_INDEX}-element "
                "sparse-counting bound"
            ),
        )
    return value


def _reject_counting_work() -> NoReturn:
    raise OperationDomainValidationError(
        location=("k",),
        code="combinatorics.counting_work_exceeded",
        message=(
            "counting request exceeds the "
            f"{MAX_COUNTING_MULTIPLICATIVE_STEPS}-step construction and "
            "canonical-formatting budget"
        ),
    )


def _ceil_log10_quotient_digits(
    numerators: Iterable[int],
    denominators: Iterable[int],
) -> int:
    """Return a digit count that never falls below ``floor(log10(prod))+1``.

    Termwise ``log10`` plus ``math.fsum`` avoids the catastrophic cancellation
    of three ``lgamma`` values.  A ``steps``-scaled ulp pad and an extra digit
    keep binary64 rounding from underestimating the exact width.
    """

    terms: list[float] = []
    numerator_count = 0
    for value in numerators:
        terms.append(math.log10(value))
        numerator_count += 1
    denominator_count = 0
    for value in denominators:
        terms.append(-math.log10(value))
        denominator_count += 1
    if numerator_count == 0:
        return 1
    log10_value = math.fsum(terms)
    if log10_value <= 0.0:
        return 1
    pad = (numerator_count + denominator_count + 1) * 1e-12
    return max(1, math.ceil(log10_value + pad) + 1)


def _require_counting_step_budget(steps: int) -> None:
    if steps > MAX_COUNTING_MULTIPLICATIVE_STEPS:
        _reject_counting_work()


def _binomial_coefficient_digit_bound(n: int, k: int) -> int:
    """Return a safe upper bound on the decimal digit length of ``C(n, k)``.

    Uses the cancelled product ``∏_{i=1}^{k} (n - k + i) / i`` rather than the
    undivided numerator, so off-center coefficients are not charged as if they
    were near ``2^n``.  Termwise logarithms replace ``lgamma`` so large sparse
    coefficients cannot lose a digit to binary64 cancellation.
    """

    if k < 0 or k > n:
        return 1
    steps = min(k, n - k)
    if steps == 0:
        return 1
    return _ceil_log10_quotient_digits(
        range(n - steps + 1, n + 1),
        range(1, steps + 1),
    )


def _falling_factorial_digit_bound(n: int, k: int) -> int:
    """Return a safe upper bound on the digits of ``n (n-1) ... (n-k+1)``."""

    if k <= 0:
        return 1
    return _ceil_log10_quotient_digits(range(n - k + 1, n + 1), ())


def _bind_counting_deadline() -> None:
    execution = current_request_execution()
    started = execution.started_at if execution is not None else time.monotonic()
    owner_deadline = started + 120.0
    deadline = (
        min(execution.deadline, owner_deadline)
        if execution is not None and execution.deadline is not None
        else owner_deadline
    )
    bind_request_deadline(deadline)


def _canonical_count(operation: str, n: int, k: int) -> int:
    value = evaluate_count(operation, n, k)
    sign = -1 if value.startswith("-") else 1
    digits = value[1:] if sign < 0 else value
    first_width = len(digits) % 9 or 9
    result = int(digits[:first_width])
    for offset in range(first_width, len(digits), 9):
        result = result * 1_000_000_000 + int(digits[offset : offset + 9])
    request_checkpoint("after exact count construction")
    return sign * result


def canonical_binomial(n: int, k: int) -> int:
    """Return the canonical decimal of ``C(n, k)`` after admission."""

    if current_request_execution() is None:
        with request_execution(time.monotonic()):
            return canonical_binomial(n, k)
    _bind_counting_deadline()
    request_checkpoint("before binomial counting")
    first = _bounded_sparse_counting_index(n, name="n")
    second = _bounded_sparse_counting_index(k, name="k")
    if second > first:
        return 0
    _admit_cancelled_binomial_count(first, second)
    return _canonical_count("comb", first, second)


def canonical_permutations(n: int, k: int) -> int:
    """Return the canonical decimal of ``P(n, k)`` after admission."""

    if current_request_execution() is None:
        with request_execution(time.monotonic()):
            return canonical_permutations(n, k)
    _bind_counting_deadline()
    request_checkpoint("before permutation counting")
    first = _bounded_sparse_counting_index(n, name="n")
    second = _bounded_sparse_counting_index(k, name="k")
    if second > first:
        return 0
    _admit_multiplicative_count(
        maximum_factor=first,
        steps=second,
        result_digit_bound=_falling_factorial_digit_bound(first, second),
    )
    return _canonical_count("perm", first, second)


def canonical_compositions(n: int, k: int) -> int:
    """Return the canonical decimal of the composition count after admission."""

    if current_request_execution() is None:
        with request_execution(time.monotonic()):
            return canonical_compositions(n, k)
    _bind_counting_deadline()
    request_checkpoint("before composition counting")
    total = _bounded_sparse_counting_index(n, name="n")
    parts = _bounded_sparse_counting_index(k, name="k")
    if total == parts == 0:
        return 1
    if parts == 0 or parts > total:
        return 0
    _admit_cancelled_binomial_count(total - 1, parts - 1)
    return _canonical_count("comb", total - 1, parts - 1)


def _admit_multiplicative_count(
    *,
    maximum_factor: int,
    steps: int,
    result_digit_bound: int | None = None,
) -> None:
    _require_counting_step_budget(steps)
    _bind_counting_deadline()
    if result_digit_bound is None:
        # Every multiplicative factor is at most ``maximum_factor``.  The
        # rational 30103 / 100000 is a strict upper bound for log10(2), so this
        # cannot underestimate the decimal width of that product envelope.
        bit_bound = steps * max(1, maximum_factor.bit_length())
        digit_bound = (bit_bound * 30_103 + 99_999) // 100_000
    else:
        digit_bound = result_digit_bound
    # Canonical integer formatting performs one base-10**9 division per output
    # chunk.  Charge that mandatory result-construction phase alongside the
    # multiplicative kernel so an accepted result cannot hide substantially
    # more non-interruptible work than its coefficient construction.
    formatting_steps = (digit_bound + 8) // 9
    if steps + formatting_steps > MAX_COUNTING_MULTIPLICATIVE_STEPS:
        _reject_counting_work()


def _admit_cancelled_binomial_count(n: int, k: int) -> None:
    """Admit ``C(n, k)`` after checking the step budget, then the digit bound.

    The published sparse-counting schema accepts ``n, k <= 10**15``.  Checking
    ``min(k, n-k)`` against the multiplicative-step budget first keeps
    ``binomial(10**15, 5 * 10**14)`` from iterating half a quadrillion times
    while estimating digits.
    """

    steps = min(k, n - k)
    _require_counting_step_budget(steps)
    _admit_multiplicative_count(
        maximum_factor=n,
        steps=steps,
        result_digit_bound=_binomial_coefficient_digit_bound(n, k),
    )


def factorial(n: int) -> int:
    """Return the factorial of a bounded nonnegative integer."""

    return math.factorial(_bounded_counting_index(n, name="n"))


def binomial(n: int, k: int) -> int:
    """Return the exact binomial coefficient, with zero for ``k > n``."""

    return canonical_binomial(n, k)


def multinomial(values: tuple[int, ...]) -> int:
    """Return the exact multinomial coefficient for nonnegative part sizes."""

    if not isinstance(values, tuple) or not values:
        raise OperationDomainValidationError(
            location=("values",),
            code="combinatorics.multinomial_values_required",
            message="values must be a nonempty tuple of nonnegative integers",
        )
    parts = tuple(_nonnegative(value, name="values") for value in values)
    if len(parts) > MAX_MULTINOMIAL_PARTS:
        raise OperationDomainValidationError(
            location=("values",),
            code="combinatorics.multinomial_part_count_out_of_range",
            message=f"values exceeds the {MAX_MULTINOMIAL_PARTS}-part counting bound",
        )
    if len(parts) == 1:
        return 1
    total = sum(parts)
    if total > MAX_MULTINOMIAL_TOTAL:
        raise OperationDomainValidationError(
            location=("values",),
            code="combinatorics.multinomial_total_out_of_range",
            message=(
                "the sum of values exceeds the "
                f"{MAX_MULTINOMIAL_TOTAL}-element counting bound"
            ),
        )
    return math.factorial(total) // math.prod(math.factorial(part) for part in parts)


def permutations(n: int, k: int) -> int:
    """Return the exact number of ordered ``k``-selections from ``n``."""

    return canonical_permutations(n, k)


def central_binomial(n: int) -> int:
    """Return the exact central binomial coefficient ``binomial(2n, n)``."""

    value = _bounded_counting_index(n, name="n")
    return math.comb(2 * value, value)


def compositions(n: int, k: int) -> int:
    """Count ordered compositions of ``n`` into ``k`` positive parts."""

    return canonical_compositions(n, k)


def bell_number(n: int) -> int:
    """Return the nth Bell number."""

    # The exponential generating function is exp(exp(x) - 1), whose
    # nonnegative coefficients give, at r = 7,
    #
    # B_n <= n! exp(exp(7) - 1) / 7**n.
    #
    # The n = 0 result is 1. For 1 <= n <= 10_000, n! <= n**n, exp(7) <
    # 1100, exp(1099) < 10**478, and (n / 7)**n < 1500**10_000 <
    # 10**32_000. Thus every admitted result is below 10**32_478, inside the
    # 32_768-digit canonical scalar envelope. This is an output bound, not a
    # runtime estimate.
    index = _bounded_counting_index(n, name="n")
    from flint import fmpz

    return int(fmpz.bell_number(index))


def bernoulli_number(n: int) -> Fraction:
    """Return the nth Bernoulli number exactly."""

    import sympy

    value = sympy.bernoulli(_nonnegative(n, name="n"))
    return Fraction(int(value.p), int(value.q))


def catalan_number(n: int) -> int:
    """Return the nth Catalan number."""

    import sympy

    return int(sympy.catalan(_nonnegative(n, name="n")))


def derangement_number(n: int) -> int:
    """Return the number of derangements of n objects."""

    import sympy

    return int(sympy.subfactorial(_nonnegative(n, name="n")))


def double_factorial(n: int) -> int:
    """Return the nonnegative integer double factorial."""

    import sympy

    return int(sympy.factorial2(_nonnegative(n, name="n")))


def fibonacci_number(n: int) -> int:
    """Return the nth Fibonacci number."""

    import sympy

    return int(sympy.fibonacci(_nonnegative(n, name="n")))


def integer_partitions(
    n: int,
    *,
    max_parts: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate integer partitions in deterministic reverse-part order."""

    from sympy.utilities.iterables import partitions

    value = _nonnegative(n, name="n")
    if max_parts is not None:
        max_parts = _nonnegative(max_parts, name="max_parts")
    return tuple(
        tuple(
            part
            for part in sorted(multiplicities, reverse=True)
            for _ in range(int(multiplicities[part]))
        )
        for multiplicities in partitions(value, m=max_parts)
    )


def lucas_number(n: int) -> int:
    """Return the nth Lucas number."""

    import sympy

    return int(sympy.lucas(_nonnegative(n, name="n")))


def motzkin_number(n: int) -> int:
    """Return the nth Motzkin number."""

    import sympy

    return int(sympy.motzkin(_nonnegative(n, name="n")))


def partition_number(n: int) -> int:
    """Return the number of integer partitions of n."""

    import sympy

    return int(sympy.partition(_nonnegative(n, name="n")))


def stirling_first(n: int, k: int) -> int:
    """Return the unsigned Stirling number of the first kind."""

    from sympy.functions.combinatorial.numbers import stirling

    first, second = _pair(n, k)
    return int(stirling(first, second, kind=1))


def stirling_second(n: int, k: int) -> int:
    """Return the Stirling number of the second kind."""

    from sympy.functions.combinatorial.numbers import stirling

    first, second = _pair(n, k)
    return int(stirling(first, second, kind=2))


def progression_hypergraph(
    group: FiniteAbelianProductGroup,
) -> ProgressionHypergraphResult:
    """Return the complete nondegenerate 3-AP hypergraph of ``group``."""

    group_order = group.order
    edge_bound = progression_edge_bound(group)
    if group_order > MAX_GROUP_ORDER:
        raise OperationResourceAdmissionError(
            location=("group", "moduli"),
            code="combinatorics.progression_hypergraph.vertex_bound",
            message=f"group order exceeds the {MAX_GROUP_ORDER}-vertex bound",
        )
    if edge_bound > MAX_EDGES or 3 * edge_bound > MAX_TOTAL_INCIDENCES:
        raise OperationResourceAdmissionError(
            location=("group", "moduli"),
            code="combinatorics.progression_hypergraph.edge_bound",
            message="progression edge bound exceeds the finite-hypergraph envelope",
        )
    coordinates = tuple(product(*(range(modulus) for modulus in group.moduli)))
    labels = {element: f"v{index}" for index, element in enumerate(coordinates)}
    edge_sets: set[frozenset[tuple[int, ...]]] = set()
    # A step killed by two produces ``a, a + d, a`` and can never contribute
    # an edge.  Filtering it first also makes elementary 2-groups linear in
    # their retained vertex output instead of needlessly traversing |G|**2
    # degenerate pairs.
    nondegenerate_steps = tuple(
        step
        for step in coordinates
        if any(
            (2 * coordinate) % modulus
            for coordinate, modulus in zip(step, group.moduli, strict=True)
        )
    )
    for start in coordinates:
        for step in nondegenerate_steps:
            progression = frozenset(
                tuple(
                    (start[index] + multiple * step[index]) % group.moduli[index]
                    for index in range(len(group.moduli))
                )
                for multiple in range(3)
            )
            if len(progression) == 3:
                edge_sets.add(progression)
    nondegenerate_edges = sorted(edge_sets, key=lambda edge: tuple(sorted(edge)))
    edges = tuple(
        (f"e{index}", tuple(labels[vertex] for vertex in sorted(edge)))
        for index, edge in enumerate(nondegenerate_edges)
    )
    return ProgressionHypergraphResult(
        group=group,
        vertex_elements=tuple(
            ProgressionVertexBinding(
                vertex=labels[element],
                element=FiniteAbelianGroupElement(group=group, coordinates=element),
            )
            for element in coordinates
        ),
        hypergraph=FiniteHypergraph(vertices=tuple(labels.values()), edges=edges),
    )


def _wire(value: Fraction) -> CanonicalRational:
    return CanonicalRational(
        num=value.numerator,
        den=value.denominator,
    )


def _canonical_fractions(
    values: tuple[CanonicalRational, ...], max_digits: int, label: str
) -> tuple[Fraction, ...] | None:
    """Validate canonical rational scalars and return their exact fractions."""

    if not isinstance(values, tuple):
        return None
    fractions: list[Fraction] = []
    for value in values:
        if not isinstance(value, CanonicalRational):
            return None
        _require_bounded_rational(value, max_digits=max_digits, label=label)
        fractions.append(value.as_fraction())
    return tuple(fractions)


def _require_rational_tuple(values: object, *, name: str) -> None:
    if not isinstance(values, tuple) or not all(
        isinstance(value, CanonicalRational) for value in values
    ):
        raise OperationDomainValidationError(
            location=(name,),
            code="combinatorics.canonical_rational_tuple_required",
            message=f"{name} must be a tuple of CanonicalRational values",
        )


def _requested_indices(
    *,
    scope: str,
    term_count: int | None,
    indices: tuple[int, ...],
) -> tuple[int, ...]:
    if not isinstance(indices, tuple) or not all(
        type(index) is int for index in indices
    ):
        raise OperationDomainValidationError(
            location=("indices",),
            code="combinatorics.recurrence_indices_required",
            message="indices must be a tuple of integers",
        )
    if scope == "PREFIX":
        if (
            type(term_count) is not int
            or not 1 <= term_count <= MAX_LINEAR_RECURRENCE_INDEX + 1
            or indices
        ):
            raise OperationDomainValidationError(
                location=("scope",),
                code="combinatorics.recurrence_scope",
                message="PREFIX scope requires term_count and forbids indices",
            )
        return tuple(range(term_count))
    if scope != "INDICES":
        raise OperationDomainValidationError(
            location=("scope",),
            code="combinatorics.recurrence_scope",
            message="scope must be PREFIX or INDICES",
        )
    if term_count is not None or not indices:
        raise OperationDomainValidationError(
            location=("scope",),
            code="combinatorics.recurrence_scope",
            message="INDICES scope requires indices and forbids term_count",
        )
    if len(indices) > MAX_LINEAR_RECURRENCE_REQUESTED_INDICES or any(
        not 0 <= index <= MAX_LINEAR_RECURRENCE_INDEX for index in indices
    ):
        raise OperationDomainValidationError(
            location=("indices",),
            code="combinatorics.result_bound",
            message="indices are outside the recurrence bound",
        )
    if any(left >= right for left, right in pairwise(indices)):
        raise OperationDomainValidationError(
            location=("indices",),
            code="combinatorics.recurrence_scope",
            message="indices must be strictly increasing",
        )
    return indices


def evaluate_linear_recurrence(
    coefficients: tuple[CanonicalRational, ...],
    initial_values: tuple[CanonicalRational, ...],
    coefficient_convention: Literal[
        "A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1"
    ],
    scope: Literal["PREFIX", "INDICES"],
    term_count: int | None = None,
    indices: tuple[int, ...] = (),
) -> LinearRecurrenceEvaluationResult:
    """Evaluate requested terms of one bounded constant-coefficient recurrence."""

    if coefficient_convention != ("A_N_EQUALS_SUM_C_J_TIMES_A_N_MINUS_J_FOR_J_FROM_1"):
        raise OperationDomainValidationError(
            location=("coefficient_convention",),
            code="combinatorics.recurrence_convention",
            message="unsupported linear recurrence coefficient convention",
        )
    _require_rational_tuple(coefficients, name="coefficients")
    _require_rational_tuple(initial_values, name="initial_values")
    if (
        not 1 <= len(coefficients) <= MAX_LINEAR_RECURRENCE_ORDER
        or not 1 <= len(initial_values) <= MAX_LINEAR_RECURRENCE_ORDER
    ):
        raise OperationDomainValidationError(
            location=("coefficients",),
            code="combinatorics.recurrence_invariant",
            message="recurrence order is outside the bound",
        )
    if len(initial_values) != len(coefficients):
        raise OperationDomainValidationError(
            location=("initial_values",),
            code="combinatorics.recurrence_invariant",
            message="initial_values length must equal the recurrence order",
        )
    requested_indices = _requested_indices(
        scope=scope, term_count=term_count, indices=indices
    )
    prefix = _admit_linear_recurrence(
        coefficients=coefficients,
        initial_values=initial_values,
        coefficient_convention=coefficient_convention,
        scope=scope,
        requested_indices=requested_indices,
    )
    return LinearRecurrenceEvaluationResult._from_kernel(
        coefficient_convention=coefficient_convention,
        scope=scope,
        values=tuple(
            IndexedRationalValue(index=index, value=_wire(prefix[index]))
            for index in requested_indices
        ),
    )


def evaluate_polynomial_coefficient_recurrence(
    coefficient_polynomials: tuple[tuple[CanonicalRational, ...], ...],
    initial_values: tuple[CanonicalRational, ...],
    coefficient_convention: Literal[
        "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
    ],
    polynomial_convention: Literal["ASCENDING_POWERS_OF_N"],
    scope: Literal["PREFIX", "INDICES"],
    term_count: int | None = None,
    indices: tuple[int, ...] = (),
) -> PolynomialCoefficientRecurrenceEvaluationResult:
    """Evaluate requested terms of one bounded polynomial-coefficient recurrence."""

    if coefficient_convention != (
        "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
    ):
        raise OperationDomainValidationError(
            location=("coefficient_convention",),
            code="combinatorics.recurrence_convention",
            message="unsupported polynomial recurrence coefficient convention",
        )
    if polynomial_convention != "ASCENDING_POWERS_OF_N":
        raise OperationDomainValidationError(
            location=("polynomial_convention",),
            code="combinatorics.recurrence_convention",
            message="unsupported polynomial recurrence convention",
        )
    if not isinstance(coefficient_polynomials, tuple) or not all(
        isinstance(polynomial, tuple)
        and all(isinstance(value, CanonicalRational) for value in polynomial)
        for polynomial in coefficient_polynomials
    ):
        raise OperationDomainValidationError(
            location=("coefficient_polynomials",),
            code="combinatorics.canonical_rational_tuple_required",
            message=(
                "coefficient_polynomials must be tuples of CanonicalRational values"
            ),
        )
    _require_rational_tuple(initial_values, name="initial_values")
    if not 2 <= len(coefficient_polynomials) <= MAX_LINEAR_RECURRENCE_ORDER + 1:
        raise OperationDomainValidationError(
            location=("coefficient_polynomials",),
            code="combinatorics.recurrence_invariant",
            message="recurrence order is outside the bound",
        )
    if len(initial_values) != len(coefficient_polynomials) - 1:
        raise OperationDomainValidationError(
            location=("initial_values",),
            code="combinatorics.recurrence_invariant",
            message="initial_values length must equal the recurrence order",
        )
    requested_indices = _requested_indices(
        scope=scope, term_count=term_count, indices=indices
    )
    prefix = _admit_p_recursive_recurrence(
        coefficient_polynomials=coefficient_polynomials,
        initial_values=initial_values,
        coefficient_convention=coefficient_convention,
        polynomial_convention=polynomial_convention,
        scope=scope,
        requested_indices=requested_indices,
    )
    return PolynomialCoefficientRecurrenceEvaluationResult._from_kernel(
        coefficient_convention=coefficient_convention,
        polynomial_convention=polynomial_convention,
        scope=scope,
        recurrence_order=len(coefficient_polynomials) - 1,
        values=tuple(
            IndexedRationalValue(index=index, value=_wire(prefix[index]))
            for index in requested_indices
        ),
    )


def rational_generating_function_coefficients(
    numerator: tuple[CanonicalRational, ...],
    denominator: tuple[CanonicalRational, ...],
    coefficient_convention: Literal["ASCENDING_POWERS_OF_X"],
    expansion_point: int,
    truncation_order: int,
) -> RationalGeneratingFunctionCoefficientsResult:
    """Expand ``N(x)/D(x)`` through one bounded exact truncation order."""

    if coefficient_convention != "ASCENDING_POWERS_OF_X":
        raise OperationDomainValidationError(
            location=("coefficient_convention",),
            code="combinatorics.generating_function_convention",
            message="unsupported generating-function coefficient convention",
        )
    if type(expansion_point) is not int or expansion_point != 0:
        raise OperationDomainValidationError(
            location=("expansion_point",),
            code="combinatorics.generating_function_expansion_point",
            message="only expansion at zero is supported",
        )
    _require_rational_tuple(numerator, name="numerator")
    _require_rational_tuple(denominator, name="denominator")
    if not 1 <= len(numerator) <= 33 or not 1 <= len(denominator) <= 33:
        raise OperationDomainValidationError(
            location=("numerator",),
            code="combinatorics.polynomial_invariant",
            message="polynomial degree is outside the bound",
        )
    if (
        type(truncation_order) is not int
        or not 1 <= truncation_order <= MAX_RATIONAL_SERIES_TRUNCATION_ORDER
    ):
        raise OperationDomainValidationError(
            location=("truncation_order",),
            code="combinatorics.result_bound",
            message="truncation order is outside the bound",
        )
    coefficients = _admit_series(
        numerator=numerator,
        denominator=denominator,
        coefficient_convention=coefficient_convention,
        expansion_point=expansion_point,
        truncation_order=truncation_order,
    )
    wire_cache: dict[Fraction, CanonicalRational] = {}

    def wire_coefficient(value: Fraction) -> CanonicalRational:
        cached = wire_cache.get(value)
        if cached is None:
            cached = _wire(value)
            wire_cache[value] = cached
        return cached

    return RationalGeneratingFunctionCoefficientsResult._from_kernel(
        numerator=numerator,
        denominator=denominator,
        coefficient_convention=coefficient_convention,
        expansion_point=expansion_point,
        truncation_order=truncation_order,
        coefficients=tuple(wire_coefficient(item) for item in coefficients),
    )


def verify_rational_generating_function_coefficients(
    claim: RationalGeneratingFunctionCoefficientsResult,
) -> bool:
    """Check the retained rational presentation against its series.

    The verifier has the same finite source, order, and coefficient envelopes
    as the operation.  It performs only the defining coefficient congruence;
    result decoding remains structural and does not replay this check.
    """

    try:
        if not isinstance(claim, RationalGeneratingFunctionCoefficientsResult):
            return False
        order = claim.truncation_order
        series = claim.series
        if (
            type(order) is not int
            or not 1 <= order <= MAX_RATIONAL_SERIES_TRUNCATION_ORDER
            or claim.coefficient_convention != "ASCENDING_POWERS_OF_X"
            or type(claim.expansion_point) is not int
            or claim.expansion_point != 0
            or not isinstance(series, TruncatedSeries)
            or series.variable != "x"
            or type(series.truncation_order) is not int
            or series.truncation_order != order
            or not isinstance(series.coefficients, tuple)
            or len(series.coefficients) != order
        ):
            return False
        if not isinstance(claim.numerator, tuple) or not isinstance(
            claim.denominator, tuple
        ):
            return False
        if not 1 <= len(claim.numerator) <= 33 or not 1 <= len(claim.denominator) <= 33:
            return False

        numerator = _canonical_fractions(
            claim.numerator,
            MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
            "numerator coefficient",
        )
        denominator = _canonical_fractions(
            claim.denominator,
            MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
            "denominator coefficient",
        )
        if numerator is None or denominator is None:
            return False
        if len(numerator) > 1 and numerator[-1] == 0:
            return False
        if len(denominator) > 1 and denominator[-1] == 0:
            return False
        if denominator[0] == 0:
            return False
        if (
            _rational_series_work_units(len(denominator) - 1, order)
            > MAX_RATIONAL_SERIES_WORK_UNITS
        ):
            raise OperationResourceAdmissionError(
                location=("claim",),
                code="combinatorics.generating_function_verification_work_bound",
                message="coefficient-relation verification exceeds its work bound",
            )
        coefficients = _canonical_fractions(
            series.coefficients,
            MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS,
            "series coefficient",
        )
        if coefficients is None:
            return False
        return all(
            sum(
                denominator[offset] * coefficients[degree - offset]
                for offset in range(min(degree, len(denominator) - 1) + 1)
            )
            == (numerator[degree] if degree < len(numerator) else Fraction())
            for degree in range(order)
        )
    except OperationResourceAdmissionError:
        raise
    except (ArithmeticError, AttributeError, IndexError, TypeError, ValueError):
        return False


__all__ = [
    "bell_number",
    "bernoulli_number",
    "binomial",
    "catalan_number",
    "central_binomial",
    "compositions",
    "derangement_number",
    "double_factorial",
    "evaluate_linear_recurrence",
    "evaluate_polynomial_coefficient_recurrence",
    "factorial",
    "fibonacci_number",
    "integer_partitions",
    "lucas_number",
    "motzkin_number",
    "multinomial",
    "partition_number",
    "permutations",
    "progression_hypergraph",
    "rational_generating_function_coefficients",
    "stirling_first",
    "stirling_second",
    "verify_rational_generating_function_coefficients",
]
