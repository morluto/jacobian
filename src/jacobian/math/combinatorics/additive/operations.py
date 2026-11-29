"""Native exact kernels for additive combinatorics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TypeGuard

from jacobian._models import StrictModel
from jacobian.canonical import (
    CanonicalLimits,
    decimal_digit_width,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.combinatorics.additive import _multiset_sum
from jacobian.math.combinatorics.additive._models import (
    _MAX_COORDINATE_DIGITS,
    _MAX_DIMENSION,
    _MAX_RESULT_SIZE,
    _MAX_VECTOR_COORDINATE_LENGTH,
    _MAX_VECTOR_SET_SIZE,
    AdditiveEnergyResult,
    DirectSumPredicateResult,
    FiniteIntegerSet,
    IntegerVector,
    IntegerVectorSet,
    MultisetSumRepresentationProfileResult,
    MultisetSumWindow,
    OrderedDifferenceCollision,
    OrderedDifferenceEntry,
    OrderedDifferencePair,
    OrderedDifferenceProfileResult,
    RepresentationProfileEntry,
    RepresentationProfileResult,
    SumsetCardinalityResult,
    _multiset_sum_source_values,
    _vector_from_ints,
)
from jacobian.math.combinatorics.additive._multiset_sum import (
    MAX_ENUMERATION_WORK,
    MAX_SUPPORT_SIZE,
    count_sums,
)
from jacobian.math.combinatorics.additive._subset_sum_profile import (
    subset_sum_profile_counts,
    subset_sum_profile_envelope,
)
from jacobian.math.combinatorics.additive.values import (
    IndexedIntegerSequence,
    SubsetSumProfile,
)
from jacobian.math.combinatorics.finite_structures.sets._models import (
    MAX_FINITE_INTEGER_SET_ELEMENTS,
)

_MAX_CARTESIAN_PAIR_COUNT = 256 * 256
MAX_CARTESIAN_SOURCE_DIGITS = 10_000_000
_MAX_COMPONENT_MAGNITUDE = 10 ** CanonicalLimits().max_integer_digits
MAX_DIRECT_SUM_DIAGNOSTIC_ENTRIES = 1_048_576

# The profile kernel performs one exact subtraction per source-pair coordinate.
# Charge the complete result carrier as well: source coordinates, difference
# coordinates, the two indices retained for every profile pair, and the
# selected two-pair collision with its duplicated common difference.
MAX_ORDERED_DIFFERENCE_COORDINATE_WORK = 1_000_000
MAX_ORDERED_DIFFERENCE_OUTPUT_CELLS = 2_000_000


def subset_sum_profile(source: IndexedIntegerSequence) -> SubsetSumProfile:
    """Return the complete indexed-subset multiplicity profile of ``source``.

    Every position is independently selected at most once. Equal values and
    zeros therefore contribute separate multiplicity even though they may not
    enlarge the numeric support. The empty subset is included by definition.
    """

    envelope = subset_sum_profile_envelope(source)
    counts = subset_sum_profile_counts(source)
    if len(counts) > envelope.support_bound:
        raise RuntimeError("subset-sum support exceeded its admitted bound")
    return SubsetSumProfile._from_kernel(source, counts)


def _admit_cartesian_sources(left: FiniteIntegerSet, right: FiniteIntegerSet) -> None:
    for operand in (left, right):
        if (
            type(operand) is not FiniteIntegerSet
            or type(getattr(operand, "elements", None)) is not tuple
            or len(operand.elements) > MAX_FINITE_INTEGER_SET_ELEMENTS
        ):
            raise OperationDomainValidationError(
                location=("left", "right"),
                code="additive_combinatorics.set_domain",
                message="expected bounded finite integer sets",
            )
    pair_count = len(left.elements) * len(right.elements)
    if pair_count > _MAX_CARTESIAN_PAIR_COUNT:
        raise OperationResourceAdmissionError(
            location=("left", "right"),
            code="additive_combinatorics._require_bounded_cartesian_product",
            message=f"Cartesian product has {pair_count} pairs, exceeding the {_MAX_CARTESIAN_PAIR_COUNT:,}-pair bound",
        )
    digits = 0
    for operand in (left, right):
        for element in operand.elements:
            if type(element) is not int:
                raise OperationDomainValidationError(
                    location=("left", "right"),
                    code="additive_combinatorics.set_domain",
                    message="set elements must be native integers",
                )
            if abs(element) >= _MAX_COMPONENT_MAGNITUDE:
                raise OperationResourceAdmissionError(
                    location=("left", "right"),
                    code="additive_combinatorics.integer_digit_bound",
                    message="finite-set operands exceed the canonical integer digit bound",
                )
            digits += decimal_digit_width(element)
            if digits > MAX_CARTESIAN_SOURCE_DIGITS:
                raise OperationResourceAdmissionError(
                    location=("left", "right"),
                    code="additive_combinatorics._require_bounded_cartesian_product",
                    message="finite-set operands exceed the admitted aggregate integer parsing budget",
                )
        if len(set(operand.elements)) != len(operand.elements):
            raise OperationDomainValidationError(
                location=("left", "right"),
                code="additive_combinatorics.set_domain",
                message="finite-set elements must be distinct",
            )


def _representation_function(
    left: FiniteIntegerSet, right: FiniteIntegerSet
) -> Counter[int]:
    """Count all sums after admitting the pair space and both attained extrema."""
    _admit_cartesian_sources(left, right)
    if not left.elements or not right.elements:
        return Counter()
    smallest = min(left.elements) + min(right.elements)
    largest = max(left.elements) + max(right.elements)
    if smallest <= -_MAX_COMPONENT_MAGNITUDE or largest >= _MAX_COMPONENT_MAGNITUDE:
        raise OperationResourceAdmissionError(
            location=("left", "right"),
            code="additive_combinatorics.sumset_support_not_composable",
            message="the produced support exceeds the canonical finite-set envelope",
        )
    return Counter(a + b for a in left.elements for b in right.elements)


def _sorted_sums(counts: Mapping[int, int]) -> list[int]:
    return sorted(counts.keys())


def _admit_direct_sum(
    modulus: int, left: FiniteIntegerSet, right: FiniteIntegerSet
) -> None:
    if type(modulus) is not int or not 2 <= modulus <= _MAX_RESULT_SIZE:
        raise OperationDomainValidationError(
            location=("modulus",),
            code="additive_combinatorics.direct_sum.modulus_domain",
            message=(
                "direct-sum modulus must be an integer between 2 and "
                f"{_MAX_RESULT_SIZE:,}"
            ),
        )
    if modulus > MAX_DIRECT_SUM_DIAGNOSTIC_ENTRIES:
        raise OperationResourceAdmissionError(
            location=("modulus",),
            code="additive_combinatorics.direct_sum.result_cardinality_exceeded",
            message=(
                "direct-sum diagnostics exceed the "
                f"{MAX_DIRECT_SUM_DIAGNOSTIC_ENTRIES:,}-entry result bound"
            ),
        )
    _admit_cartesian_sources(left, right)


def representation_profile(
    left: FiniteIntegerSet,
    right: FiniteIntegerSet,
) -> RepresentationProfileResult:
    """Compute ``r_{A+B}(x)`` for every sum ``x``."""
    counts = _representation_function(left, right)
    entries = tuple(
        RepresentationProfileEntry(sum=value, multiplicity=counts[value])
        for value in _sorted_sums(counts)
    )
    return RepresentationProfileResult(left=left, right=right, entries=entries)


def _admit_multiset_sum_profile(
    values: tuple[int, ...], arity: int, window: MultisetSumWindow | None
) -> None:
    """Admit exact multiset enumeration and output support before the kernel."""
    candidate_count = _multiset_sum.candidate_count(len(values), arity)
    bounds = window.as_integer_bounds() if window is not None else None
    work = _multiset_sum.enumeration_work(values, arity, bounds, candidate_count)
    if work > MAX_ENUMERATION_WORK:
        raise OperationDomainValidationError(
            location=("arity",),
            code="additive_combinatorics.multiset_sum.work_bound",
            message=(
                f"multiset-sum enumeration requires {work} coordinate steps, "
                f"exceeding the {MAX_ENUMERATION_WORK}-step bound"
            ),
        )
    support_bound = _multiset_sum.support_bound(values, arity, bounds, candidate_count)
    if support_bound > MAX_SUPPORT_SIZE:
        raise OperationDomainValidationError(
            location=("arity",),
            code="additive_combinatorics.multiset_sum.support_bound",
            message=(
                f"multiset-sum profile may contain {support_bound} rows, exceeding "
                f"the {MAX_SUPPORT_SIZE}-row result bound; supply a "
                "narrower closed sum window"
            ),
        )


def multiset_sum_representation_profile(
    source: FiniteIntegerSet,
    arity: int,
    window: MultisetSumWindow | None = None,
) -> MultisetSumRepresentationProfileResult:
    """Count fixed-arity unordered source multisets by their exact sum."""
    try:
        values = _multiset_sum_source_values(source)
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=("source",),
            code="additive_combinatorics.multiset_sum.source_domain",
            message=str(exc),
        ) from exc
    _admit_multiset_sum_profile(values, arity, window)
    bounds = window.as_integer_bounds() if window is not None else None
    counts = count_sums(values, arity, bounds)
    entries = tuple(
        RepresentationProfileEntry(sum=value, multiplicity=counts[value])
        for value in sorted(counts)
    )
    return MultisetSumRepresentationProfileResult._from_kernel(
        source, arity, window, entries
    )


def additive_energy(
    left: FiniteIntegerSet, right: FiniteIntegerSet
) -> AdditiveEnergyResult:
    """Compute ``E(A, B) = sum_x r_{A+B}(x)^2``."""
    counts = _representation_function(left, right)
    decomposition = tuple(
        RepresentationProfileEntry(sum=value, multiplicity=counts[value])
        for value in _sorted_sums(counts)
    )
    return AdditiveEnergyResult._from_kernel(
        left,
        right,
        sum(count * count for count in counts.values()),
        decomposition,
    )


def sumset_cardinality(
    left: FiniteIntegerSet, right: FiniteIntegerSet
) -> SumsetCardinalityResult:
    """Compute ``|A + B|`` (the support cardinality of ``r_{A+B}``)."""
    counts = _representation_function(left, right)
    support_values = _sorted_sums(counts)
    support = FiniteIntegerSet(elements=tuple(support_values))
    return SumsetCardinalityResult._from_kernel(left, right, support)


def direct_sum_predicate(
    modulus: int, left: FiniteIntegerSet, right: FiniteIntegerSet
) -> DirectSumPredicateResult:
    """Decide whether ``A (\\oplus) B = Z_n`` inside the cyclic group."""
    _admit_direct_sum(modulus, left, right)
    left_values = {a % modulus for a in left.elements}
    right_values = {b % modulus for b in right.elements}
    representatives: dict[int, int] = {}
    collisions: set[int] = set()
    for left_value in left_values:
        for right_value in right_values:
            residue = (left_value + right_value) % modulus
            if residue in representatives:
                collisions.add(residue)
            representatives[residue] = residue
    missing = sorted(set(range(modulus)) - set(representatives))
    collisions_sorted = sorted(collisions)
    representatives_sorted = sorted(representatives)
    return DirectSumPredicateResult._from_kernel(
        left=left,
        right=right,
        holds=not (collisions_sorted or missing),
        modulus=modulus,
        representatives=tuple(value for value in representatives_sorted),
        collisions=tuple(value for value in collisions_sorted),
        missing=tuple(missing),
    )


def _complete_claim[T: StrictModel](value: object, model: type[T]) -> TypeGuard[T]:
    return type(value) is model and model.model_fields.keys() <= vars(value).keys()


def _matches_integer_tuple(values: tuple[int, ...], expected: tuple[int, ...]) -> bool:
    return (
        type(values) is tuple
        and len(values) == len(expected)
        and all(
            type(value) is int and value == reference
            for value, reference in zip(values, expected, strict=True)
        )
    )


def _matches_entries(
    entries: tuple[RepresentationProfileEntry, ...],
    expected: tuple[RepresentationProfileEntry, ...],
) -> bool:
    return (
        type(entries) is tuple
        and len(entries) == len(expected)
        and all(
            type(row) is RepresentationProfileEntry
            and type(getattr(row, "sum", None)) is int
            and row.sum == reference.sum
            and type(getattr(row, "multiplicity", None)) is int
            and row.multiplicity == reference.multiplicity
            for row, reference in zip(entries, expected, strict=True)
        )
    )


def verify_representation_profile(result: RepresentationProfileResult) -> bool:
    """Verify a serialized representation profile against its source sets."""
    if not _complete_claim(result, RepresentationProfileResult):
        return False
    try:
        expected = representation_profile(result.left, result.right)
        return _matches_entries(result.entries, expected.entries)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def verify_additive_energy(result: AdditiveEnergyResult) -> bool:
    """Verify additive energy and its decomposition against source sets."""
    if not _complete_claim(result, AdditiveEnergyResult):
        return False
    try:
        expected = additive_energy(result.left, result.right)
        return (
            type(result.energy) is int
            and expected.energy == result.energy
            and _matches_entries(result.decomposition, expected.decomposition)
        )
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def verify_sumset_cardinality(result: SumsetCardinalityResult) -> bool:
    """Verify sumset support and cardinality against source sets."""
    if not _complete_claim(result, SumsetCardinalityResult):
        return False
    try:
        expected = sumset_cardinality(result.left, result.right)
        return (
            type(result.cardinality) is int
            and expected.cardinality == result.cardinality
            and _complete_claim(result.support, FiniteIntegerSet)
            and _matches_integer_tuple(
                result.support.elements, expected.support.elements
            )
        )
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def verify_direct_sum_predicate(result: DirectSumPredicateResult) -> bool:
    """Verify direct-sum diagnostics and conclusion against source sets."""
    if not _complete_claim(result, DirectSumPredicateResult):
        return False
    try:
        expected = direct_sum_predicate(result.modulus, result.left, result.right)
        return (
            result.holds is expected.holds
            and _matches_integer_tuple(result.representatives, expected.representatives)
            and _matches_integer_tuple(result.collisions, expected.collisions)
            and _matches_integer_tuple(result.missing, expected.missing)
        )
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def ordered_difference_profile(
    vectors: IntegerVectorSet,
) -> OrderedDifferenceProfileResult:
    """Compute the complete ordered-difference profile of a finite vector set."""
    source = _admit_ordered_difference_source(vectors, location=("vectors",))
    dimension = len(source[0])
    difference_map: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for left_index, left in enumerate(source):
        for right_index, right in enumerate(source):
            if left_index == right_index:
                continue
            difference = tuple(left[index] - right[index] for index in range(dimension))
            difference_map.setdefault(difference, []).append((left_index, right_index))
    entries: list[OrderedDifferenceEntry] = []
    total_pairs = 0
    maximum = 0
    first_collision = None
    for difference in sorted(difference_map):
        pairs = difference_map[difference]
        multiplicity = len(pairs)
        total_pairs += multiplicity
        maximum = max(maximum, multiplicity)
        entries.append(
            OrderedDifferenceEntry(
                difference=_vector_from_ints(difference),
                multiplicity=multiplicity,
                pairs=tuple(
                    OrderedDifferencePair(left_index=left, right_index=right)
                    for left, right in pairs
                ),
            )
        )
    if maximum > 1:
        entry = next(entry for entry in entries if entry.multiplicity > 1)
        first_collision = OrderedDifferenceCollision(
            difference=entry.difference, pairs=(entry.pairs[0], entry.pairs[1])
        )
    return OrderedDifferenceProfileResult._from_kernel(
        vectors,
        dimension=dimension,
        total_ordered_pairs=total_pairs,
        support_size=len(entries),
        max_multiplicity=maximum,
        entries=tuple(entries),
        has_repeated_difference=maximum > 1,
        first_collision=first_collision,
    )


def _admit_ordered_difference_entry(
    entry: OrderedDifferenceEntry,
    *,
    set_size: int,
    dimension: int,
    location: tuple[str, ...] = ("claim", "entries"),
) -> tuple[int, ...]:
    ordered_pairs = set_size * (set_size - 1)
    if (
        type(entry) is not OrderedDifferenceEntry
        or type(getattr(entry, "difference", None)) is not IntegerVector
        or type(getattr(entry.difference, "coordinates", None)) is not tuple
        or type(getattr(entry, "pairs", None)) is not tuple
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_entry_shape",
            message="ordered-difference rows must retain their typed tuple shape",
        )
    if len(entry.difference.coordinates) != dimension:
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_axes",
            message="ordered-difference rows must match the source dimension",
        )
    if any(
        type(coordinate) is not int
        or not -(10 ** (_MAX_VECTOR_COORDINATE_LENGTH - 1))
        < coordinate
        < 10 ** (_MAX_VECTOR_COORDINATE_LENGTH - 1)
        for coordinate in entry.difference.coordinates
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_coordinate_bound",
            message="ordered-difference rows exceed their admitted coordinate bound",
        )
    if (
        type(getattr(entry, "multiplicity", None)) is not int
        or not 0 < entry.multiplicity <= ordered_pairs
        or len(entry.pairs) > ordered_pairs
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_multiplicity_bound",
            message="ordered-difference multiplicities exceed their admitted bound",
        )
    previous = None
    for pair in entry.pairs:
        key = _admit_ordered_difference_pair(
            pair, set_size=set_size, location=(*location, "pairs")
        )
        if previous is not None and key <= previous:
            raise OperationDomainValidationError(
                location=(*location, "pairs"),
                code="additive_combinatorics.ordered_difference_pair_order",
                message="ordered-difference pairs must be unique and ordered",
            )
        previous = key
    return entry.difference.as_int_tuple()


def _admit_ordered_difference_pair(
    pair: object,
    *,
    set_size: int,
    location: tuple[str, ...],
) -> tuple[int, int]:
    if type(pair) is not OrderedDifferencePair:
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_pair_bounds",
            message="ordered-difference pairs must be distinct source indices",
        )
    if (
        type(getattr(pair, "left_index", None)) is not int
        or type(getattr(pair, "right_index", None)) is not int
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_pair_bounds",
            message="ordered-difference pair indices must be native integers",
        )
    if (
        not 0 <= pair.left_index < set_size
        or not 0 <= pair.right_index < set_size
        or pair.left_index == pair.right_index
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_pair_bounds",
            message="ordered-difference pairs must be distinct source indices",
        )
    return pair.left_index, pair.right_index


def _admit_ordered_difference_source(
    vectors: object, *, location: tuple[str, ...]
) -> tuple[tuple[int, ...], ...]:
    if (
        type(vectors) is not IntegerVectorSet
        or type(getattr(vectors, "vectors", None)) is not tuple
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_source_shape",
            message="ordered-difference source must retain its typed tuple shape",
        )
    set_size = len(vectors.vectors)
    if not 1 <= set_size <= _MAX_VECTOR_SET_SIZE:
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_source_bound",
            message="ordered-difference source exceeds its admitted size",
        )
    first = vectors.vectors[0]
    if (
        type(first) is not IntegerVector
        or type(getattr(first, "coordinates", None)) is not tuple
    ):
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_source_shape",
            message="ordered-difference source vectors must retain typed coordinates",
        )
    dimension = len(first.coordinates)
    if not 1 <= dimension <= _MAX_DIMENSION:
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.ordered_difference_dimension_bound",
            message="ordered-difference dimension exceeds its admitted bound",
        )
    for vector in vectors.vectors:
        if (
            type(vector) is not IntegerVector
            or type(getattr(vector, "coordinates", None)) is not tuple
        ):
            raise OperationDomainValidationError(
                location=location,
                code="additive_combinatorics.ordered_difference_source_shape",
                message="ordered-difference source vectors must retain typed tuples",
            )
        if len(vector.coordinates) != dimension:
            raise OperationDomainValidationError(
                location=location,
                code="additive_combinatorics.ordered_difference_axes",
                message="ordered-difference source vectors have inconsistent dimensions",
            )
        if any(
            type(coordinate) is not int
            or not -(10**_MAX_COORDINATE_DIGITS)
            < coordinate
            < 10**_MAX_COORDINATE_DIGITS
            for coordinate in vector.coordinates
        ):
            raise OperationDomainValidationError(
                location=location,
                code="additive_combinatorics.ordered_difference_coordinate_bound",
                message="ordered-difference source coordinates exceed their admitted bound",
            )
    source = tuple(vector.coordinates for vector in vectors.vectors)
    if len(set(source)) != set_size:
        raise OperationDomainValidationError(
            location=location,
            code="additive_combinatorics.require_uniform_distinct_bounded",
            message="ordered-difference source vectors must be unique",
        )
    ordered_pairs = set_size * (set_size - 1)
    coordinate_work = ordered_pairs * dimension
    if coordinate_work > MAX_ORDERED_DIFFERENCE_COORDINATE_WORK:
        raise OperationResourceAdmissionError(
            location=location,
            code="additive_combinatorics.ordered_difference_work_exceeded",
            message=(
                "ordered-difference subtraction exceeds the "
                f"{MAX_ORDERED_DIFFERENCE_COORDINATE_WORK:,}-coordinate work budget"
            ),
        )
    output_cells = (
        set_size * dimension
        + ordered_pairs * (dimension + 2)
        + (dimension + 4 if set_size >= 3 else 0)
    )
    if output_cells > MAX_ORDERED_DIFFERENCE_OUTPUT_CELLS:
        raise OperationResourceAdmissionError(
            location=location,
            code="additive_combinatorics.ordered_difference_output_exceeded",
            message=(
                "ordered-difference profile exceeds the "
                f"{MAX_ORDERED_DIFFERENCE_OUTPUT_CELLS:,}-cell result bound"
            ),
        )
    return source


def _admit_ordered_difference_payload_size(
    claim: OrderedDifferenceProfileResult, *, set_size: int, dimension: int
) -> None:
    """Bound aggregate traversal before visiting any claimed pair tuples."""
    claimed_cells = set_size * dimension
    if getattr(claim, "first_collision", None) is not None:
        claimed_cells += dimension + 4
    for entry in claim.entries:
        if (
            type(entry) is not OrderedDifferenceEntry
            or type(getattr(entry, "difference", None)) is not IntegerVector
            or type(getattr(entry.difference, "coordinates", None)) is not tuple
            or type(getattr(entry, "pairs", None)) is not tuple
        ):
            raise OperationDomainValidationError(
                location=("claim", "entries"),
                code="additive_combinatorics.ordered_difference_entry_shape",
                message="ordered-difference rows must retain their typed tuple shape",
            )
        claimed_cells += len(entry.difference.coordinates) + 2 * len(entry.pairs)
        if claimed_cells > MAX_ORDERED_DIFFERENCE_OUTPUT_CELLS:
            raise OperationResourceAdmissionError(
                location=("claim", "entries"),
                code="additive_combinatorics.ordered_difference_output_exceeded",
                message=(
                    "ordered-difference claim payload exceeds the "
                    f"{MAX_ORDERED_DIFFERENCE_OUTPUT_CELLS:,}-cell result bound"
                ),
            )


def _admit_ordered_difference_claim(
    claim: OrderedDifferenceProfileResult,
) -> tuple[tuple[int, ...], ...]:
    """Admit a decoded claim before traversing its source or profile rows."""
    if type(claim) is not OrderedDifferenceProfileResult:
        raise OperationDomainValidationError(
            location=("claim",),
            code="additive_combinatorics.ordered_difference_claim_type",
            message="ordered-difference verifier requires its typed result value",
        )
    vectors = getattr(claim, "vectors", None)
    source = _admit_ordered_difference_source(vectors, location=("claim", "vectors"))
    set_size = len(source)
    dimension = len(source[0])
    if (
        getattr(claim, "set_size", None) != set_size
        or getattr(claim, "dimension", None) != dimension
    ):
        raise OperationDomainValidationError(
            location=("claim",),
            code="additive_combinatorics.ordered_difference_axes",
            message="ordered-difference claim axes do not match its retained source",
        )
    ordered_pairs = set_size * (set_size - 1)
    if type(getattr(claim, "entries", None)) is not tuple:
        raise OperationDomainValidationError(
            location=("claim", "entries"),
            code="additive_combinatorics.ordered_difference_entry_shape",
            message="ordered-difference entries must retain their typed tuple shape",
        )
    if len(claim.entries) > ordered_pairs:
        raise OperationDomainValidationError(
            location=("claim", "entries"),
            code="additive_combinatorics.ordered_difference_entry_bound",
            message="ordered-difference claim has too many profile rows",
        )
    _admit_ordered_difference_payload_size(
        claim, set_size=set_size, dimension=dimension
    )
    previous = None
    for entry in claim.entries:
        difference = _admit_ordered_difference_entry(
            entry, set_size=set_size, dimension=dimension
        )
        if previous is not None and difference <= previous:
            raise OperationDomainValidationError(
                location=("claim", "entries"),
                code="additive_combinatorics.ordered_difference_entry_order",
                message="ordered-difference entries must be unique and ordered",
            )
        previous = difference
    if type(claim.dimension) is not int or type(claim.set_size) is not int:
        raise OperationDomainValidationError(
            location=("claim",),
            code="additive_combinatorics.ordered_difference_axes",
            message="ordered-difference claim axes must be native integers",
        )
    if (
        type(getattr(claim, "total_ordered_pairs", None)) is not int
        or type(getattr(claim, "support_size", None)) is not int
    ):
        raise OperationDomainValidationError(
            location=("claim",),
            code="additive_combinatorics.ordered_difference_summary_shape",
            message="ordered-difference summaries must be native integers",
        )
    if (
        type(getattr(claim, "max_multiplicity", None)) is not int
        or type(getattr(claim, "has_repeated_difference", None)) is not bool
    ):
        raise OperationDomainValidationError(
            location=("claim",),
            code="additive_combinatorics.ordered_difference_summary_shape",
            message="ordered-difference summaries have an invalid typed shape",
        )
    if (collision := getattr(claim, "first_collision", None)) is not None:
        if (
            type(collision) is not OrderedDifferenceCollision
            or type(getattr(collision, "pairs", None)) is not tuple
            or len(collision.pairs) != 2
        ):
            raise OperationDomainValidationError(
                location=("claim", "first_collision"),
                code="additive_combinatorics.ordered_difference_collision_shape",
                message="collision claims require a common difference and exactly two pairs",
            )
        # Reuse the same bounded vector/pair admission as a profile row. This
        # temporary view performs no validation or source-relation replay.
        _admit_ordered_difference_entry(
            OrderedDifferenceEntry.model_construct(
                difference=getattr(collision, "difference", None),
                multiplicity=2,
                pairs=collision.pairs,
            ),
            set_size=set_size,
            dimension=dimension,
            location=("claim", "first_collision"),
        )
    return source


def verify_ordered_difference_profile(
    claim: OrderedDifferenceProfileResult,
) -> bool:
    """Verify a complete profile claim against its retained vector source.

    Result decoding only checks canonical axes and bounded row shape. This
    consumer spends its own admitted pair-coordinate budget to check every
    source pair, every claimed difference row, all multiplicities, and every
    aggregate summary including completeness and the collision witness.
    """
    try:
        source = _admit_ordered_difference_claim(claim)
        total = len(source) * (len(source) - 1)
        if (
            claim.total_ordered_pairs != total
            or claim.support_size != len(claim.entries)
            or sum(len(entry.pairs) for entry in claim.entries) != total
        ):
            return False
        # Within each row the admitted pairs are unique. A pair can belong to
        # only one difference, so disjoint rows covering n(n-1) pairs are complete.
        maximum = 0
        first_repeated = None
        for entry in claim.entries:
            if entry.multiplicity != len(entry.pairs):
                return False
            for pair in entry.pairs:
                left, right = source[pair.left_index], source[pair.right_index]
                if any(
                    a - b != difference
                    for a, b, difference in zip(
                        left, right, entry.difference.coordinates, strict=True
                    )
                ):
                    return False
            maximum = max(maximum, entry.multiplicity)
            if first_repeated is None and entry.multiplicity > 1:
                first_repeated = entry

        if claim.max_multiplicity != maximum or claim.has_repeated_difference != (
            maximum > 1
        ):
            return False
        collision = getattr(claim, "first_collision", None)
        if first_repeated is None:
            return collision is None
        return (
            collision is not None
            and collision.difference == first_repeated.difference
            and collision.pairs == first_repeated.pairs[:2]
        )
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


__all__ = [
    "additive_energy",
    "direct_sum_predicate",
    "multiset_sum_representation_profile",
    "ordered_difference_profile",
    "representation_profile",
    "subset_sum_profile",
    "sumset_cardinality",
    "verify_ordered_difference_profile",
]
