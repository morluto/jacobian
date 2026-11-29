"""Exact native kernels over finite greedoids and antimatroids.

All functions are deterministic and complete for accepted values. They need
no ``UNKNOWN``, timeout-as-mathematics, search budget, or solver outcome.
Every function accepting a ``FiniteFeasibleSetSystem`` enforces the same
bounded carrier envelope as its MCP request contract before any kernel
expansion.
"""

from __future__ import annotations

from itertools import combinations

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.greedoids._models import (
    BasesResult,
    BasicWordProfileResult,
    ConvexGeometryResult,
    GreedoidAdmissionError,
    RankResult,
    RecognizeResult,
    require_bounded_carrier,
)
from jacobian.math.combinatorics.greedoids.values import FiniteFeasibleSetSystem

__all__ = [
    "antimatroid_to_convex_geometry",
    "bases",
    "bases_profile",
    "basic_word_outcome",
    "basic_word_profile",
    "convex_geometry_profile",
    "convex_geometry_to_antimatroid",
    "feasible_continuations",
    "rank",
    "rank_profile",
    "recognize",
    "union_closed",
    "verify_bases_profile",
    "verify_basic_word_profile",
    "verify_convex_geometry_profile",
    "verify_rank_profile",
    "verify_recognize",
]


def _indexed_rows(system: FiniteFeasibleSetSystem) -> dict[int, tuple[int, ...]]:
    """Pack canonical rows only after confirming each bit is on the ground axis."""
    rows: dict[int, tuple[int, ...]] = {}
    size = len(system.ground)
    for row in system.feasible:
        mask = 0
        previous = -1
        for element in row:
            if type(element) is not int or not previous < element < size:
                _reject(
                    "indexed_subset_invalid",
                    "a feasible row must contain increasing exact ground indices",
                    "system",
                    "feasible",
                )
            mask |= 1 << element
            previous = element
        if mask in rows:
            _reject(
                "feasible_family_duplicate",
                "feasible rows must be unique",
                "system",
                "feasible",
            )
        rows[mask] = row
    return rows


def _first_exchange_failure(
    rows: dict[int, tuple[int, ...]], extensions: dict[int, int]
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    by_size: dict[int, list[int]] = {}
    for mask, row in rows.items():
        by_size.setdefault(len(row), []).append(mask)
    sizes = sorted(by_size)
    for large_size in reversed(sizes):
        for small_size in sizes:
            if small_size >= large_size:
                break
            for larger in by_size[large_size]:
                for smaller in by_size[small_size]:
                    if not larger & extensions[smaller]:
                        return rows[larger], rows[smaller]
    return None


def recognize(
    system: FiniteFeasibleSetSystem,
) -> RecognizeResult:
    """Return ``GREEDOID`` with rank and bases, or ``NOT_A_GREEDOID`` with the
    first exact obstruction under deterministic order.

    For accepted finite sizes, exhaust every licensed feasible set/pair. A
    sample of exchange pairs cannot return ``GREEDOID``.
    """
    _admit_system(system)
    return _recognize_unchecked(system)


def _recognize_unchecked(system: FiniteFeasibleSetSystem) -> RecognizeResult:
    """Recognize after the caller has admitted the finite carrier."""
    rows = _indexed_rows(system)
    if 0 not in rows:
        return RecognizeResult(
            system=system, status="NOT_A_GREEDOID", obstruction="missing_empty_set"
        )
    # Record e in Gamma(Y) exactly when Y and Y union {e} are feasible.
    # Visiting the deletions of each feasible row also establishes accessibility.
    extensions = dict.fromkeys(rows, 0)
    for mask, row in sorted(rows.items(), key=lambda entry: (len(entry[1]), entry[1])):
        accessible = not row
        for elem in row:
            bit = 1 << elem
            predecessor = mask ^ bit
            if predecessor in rows:
                accessible = True
                extensions[predecessor] |= bit
        if not accessible:
            return RecognizeResult(
                system=system,
                status="NOT_A_GREEDOID",
                obstruction="inaccessible_feasible_set",
                feasible_set=row,
            )
    failure = _first_exchange_failure(rows, extensions)
    if failure is not None:
        larger, smaller = failure
        return RecognizeResult(
            system=system,
            status="NOT_A_GREEDOID",
            obstruction="exchange_violation",
            larger_set=larger,
            smaller_set=smaller,
        )
    r, basis_list = _bases_unchecked(system, None)
    return RecognizeResult(
        system=system,
        status="GREEDOID",
        rank=r,
        bases=tuple(tuple(sorted(b)) for b in basis_list),
        ground_size=len(system.ground),
    )


def _require_greedoid(system: FiniteFeasibleSetSystem) -> None:
    """Reject a structural family that has not established the greedoid axioms."""
    recognized = recognize(system)
    if recognized.status != "GREEDOID":
        raise ValueError(
            "a greedoid operation requires a recognized greedoid "
            f"(first obstruction: {recognized.obstruction})"
        )


def _require_antimatroid(system: FiniteFeasibleSetSystem) -> None:
    """Reject a greedoid that has not established the antimatroid axioms."""
    _require_greedoid(system)
    full_ground = tuple(range(len(system.ground)))
    if full_ground not in system.feasible_index() or not union_closed(system):
        raise ValueError(
            "an antimatroid operation requires full support and union closure"
        )


def union_closed(system: FiniteFeasibleSetSystem) -> bool:
    """Return whether the feasible family is closed under pairwise union."""
    require_bounded_carrier(system)
    return _union_closed_unchecked(system)


def _union_closed_unchecked(system: FiniteFeasibleSetSystem) -> bool:
    """Check union closure after the caller has admitted the carrier."""
    rows = _indexed_rows(system)
    # At most C(MAX_FEASIBLE_COUNT, 2) pairs of MAX_GROUND_SIZE-bit masks.
    return all(left | right in rows for left, right in combinations(rows, 2))


def rank(system: FiniteFeasibleSetSystem, subset: frozenset[int] | None = None) -> int:
    """Return ``r(X) = max{|F| : F feasible and F ⊆ X}``.

    If ``subset`` is ``None``, the rank of the whole greedoid (the common size
    of its bases) is returned.
    """
    _require_greedoid(system)
    return _rank_unchecked(system, subset)


def _rank_unchecked(
    system: FiniteFeasibleSetSystem, subset: frozenset[int] | None
) -> int:
    """Compute rank after the greedoid axioms have been established."""
    return max(
        (
            len(row)
            for row in system.feasible
            if subset is None or subset.issuperset(row)
        ),
        default=0,
    )


def bases(
    system: FiniteFeasibleSetSystem, subset: frozenset[int] | None = None
) -> tuple[int, list[frozenset[int]]]:
    """Return ``(rank, basis_list)`` for the supplied ground subset.

    A basis of ``X`` is a maximal feasible subset of ``X``. All bases have the
    same cardinality under the greedoid theorem convention.
    """
    _require_greedoid(system)
    return _bases_unchecked(system, subset)


def _bases_unchecked(
    system: FiniteFeasibleSetSystem, subset: frozenset[int] | None
) -> tuple[int, list[frozenset[int]]]:
    """Compute bases after the greedoid axioms have been established."""
    # By exchange with a largest feasible set inside the restriction, every
    # smaller feasible set can be augmented inside it.
    rank_value = _rank_unchecked(system, subset)
    return rank_value, [
        frozenset(row)
        for row in system.feasible
        if len(row) == rank_value and (subset is None or subset.issuperset(row))
    ]


def feasible_continuations(
    system: FiniteFeasibleSetSystem, feasible_set: frozenset[int]
) -> list[int]:
    """Return ``Gamma(X) = {e in E\\X : X union {e} in F}`` for a feasible ``X``."""
    _require_greedoid(system)
    index = system.feasible_index()
    if tuple(sorted(feasible_set)) not in index:
        raise ValueError("input set must be feasible")
    n = len(system.ground)
    return [
        e
        for e in range(n)
        if e not in feasible_set and tuple(sorted(feasible_set | {e})) in index
    ]


def basic_word_profile(
    system: FiniteFeasibleSetSystem, word: tuple[int, ...]
) -> BasicWordProfileResult:
    """Return whether ``word`` is a basic word of a recognized greedoid."""
    _require_greedoid(system)
    return _basic_word_profile_unchecked(system, word)


def _basic_word_profile_unchecked(
    system: FiniteFeasibleSetSystem, word: tuple[int, ...]
) -> BasicWordProfileResult:
    """Profile a basic word after the greedoid axioms have been established."""
    n = len(system.ground)
    seen: set[int] = set()
    for elem in word:
        if not 0 <= elem < n:
            return BasicWordProfileResult(
                system=system,
                word=word,
                status="NOT_A_BASIC_WORD",
                obstruction="foreign_element",
                prefix_index=len(seen),
            )
        if elem in seen:
            return BasicWordProfileResult(
                system=system,
                word=word,
                status="NOT_A_BASIC_WORD",
                obstruction="repeated_element",
                prefix_index=len(seen),
            )
        seen.add(elem)
    index = system.feasible_index()
    prefix: frozenset[int] = frozenset()
    for i, elem in enumerate(word):
        prefix = prefix | {elem}
        if tuple(sorted(prefix)) not in index:
            return BasicWordProfileResult(
                system=system,
                word=word,
                status="NOT_A_BASIC_WORD",
                obstruction="infeasible_prefix",
                prefix_index=i,
                prefix_set=tuple(sorted(prefix)),
            )
    r = _rank_unchecked(system, None)
    is_full = len(word) == r
    return BasicWordProfileResult(
        system=system,
        word=word,
        status="BASIC_WORD",
        prefix_length=len(word),
        is_full=is_full,
        rank=r,
    )


def antimatroid_to_convex_geometry(
    system: FiniteFeasibleSetSystem,
) -> ConvexGeometryResult:
    """Return the complementary closed-set family of a full-support antimatroid.

    The complementary family ``C = {E\\F : F in F}`` is an intersection-closed
    finite closure system satisfying anti-exchange. Returns the closed-set
    family (sorted tuples of ground indices) and the feasible->closed
    complement map.
    """
    _require_antimatroid(system)
    return _antimatroid_to_convex_geometry_unchecked(system)


def _antimatroid_to_convex_geometry_unchecked(
    system: FiniteFeasibleSetSystem,
) -> ConvexGeometryResult:
    """Project an already-established antimatroid to its closed family."""
    n = len(system.ground)
    ground_set = frozenset(range(n))
    complement_map: dict[tuple[int, ...], tuple[int, ...]] = {}
    closed_family: list[tuple[int, ...]] = []
    for feasible in system.feasible:
        fs = frozenset(feasible)
        closed = ground_set - fs
        closed_tuple = tuple(sorted(closed))
        complement_map[feasible] = closed_tuple
        closed_family.append(closed_tuple)
    return ConvexGeometryResult(
        system=system,
        closed_family=tuple(closed_family),
        complement_map=tuple(sorted(complement_map.items())),
    )


def _reject(reason: str, message: str, *location: str) -> None:
    raise OperationDomainValidationError(
        location=location, code=f"greedoid.{reason}", message=message
    )


def _admit_system(system: FiniteFeasibleSetSystem) -> None:
    try:
        require_bounded_carrier(system)
    except GreedoidAdmissionError as exc:
        _reject(exc.reason, str(exc), "system")


def _admit_subset(
    system: FiniteFeasibleSetSystem, subset: tuple[int, ...] | None
) -> None:
    _admit_system(system)
    if subset is None:
        return
    if len(set(subset)) != len(subset):
        _reject("subset_duplicate", "subset must not contain duplicates", "subset")
    if any(not 0 <= index < len(system.ground) for index in subset):
        _reject(
            "subset_index_out_of_range", "subset indices must be in range", "subset"
        )


def rank_profile(
    system: FiniteFeasibleSetSystem, subset: tuple[int, ...] | None = None
) -> RankResult:
    """Return the exact rank outcome, including a non-greedoid obstruction."""
    _admit_subset(system, subset)
    canonical_subset = None if subset is None else tuple(sorted(subset))
    recognized = _recognize_unchecked(system)
    if recognized.status != "GREEDOID":
        return RankResult(
            system=system,
            status="NOT_A_GREEDOID",
            obstruction=recognized.obstruction,
            subset=canonical_subset,
        )
    subset_set = None if canonical_subset is None else frozenset(canonical_subset)
    return RankResult(
        system=system, rank=_rank_unchecked(system, subset_set), subset=canonical_subset
    )


def bases_profile(
    system: FiniteFeasibleSetSystem, subset: tuple[int, ...] | None = None
) -> BasesResult:
    """Return every subset basis, or the first non-greedoid obstruction."""
    _admit_subset(system, subset)
    canonical_subset = None if subset is None else tuple(sorted(subset))
    recognized = _recognize_unchecked(system)
    if recognized.status != "GREEDOID":
        return BasesResult(
            system=system,
            subset=canonical_subset,
            status="NOT_A_GREEDOID",
            bases=(),
            obstruction=recognized.obstruction,
        )
    subset_set = None if canonical_subset is None else frozenset(canonical_subset)
    rank_value, basis_list = _bases_unchecked(system, subset_set)
    return BasesResult(
        system=system,
        subset=canonical_subset,
        rank=rank_value,
        bases=tuple(tuple(sorted(basis)) for basis in basis_list),
    )


def basic_word_outcome(
    system: FiniteFeasibleSetSystem, word: tuple[int, ...]
) -> BasicWordProfileResult:
    """Profile a word, retaining a negative result for non-greedoids."""
    _admit_system(system)
    recognized = _recognize_unchecked(system)
    if recognized.status != "GREEDOID":
        return BasicWordProfileResult(
            system=system,
            word=word,
            status="NOT_A_BASIC_WORD",
            obstruction="not_a_greedoid",
        )
    return _basic_word_profile_unchecked(system, word)


def convex_geometry_profile(system: FiniteFeasibleSetSystem) -> ConvexGeometryResult:
    """Return the complementary geometry or a precise antimatroid obstruction."""
    _admit_system(system)
    recognized = _recognize_unchecked(system)
    if recognized.status != "GREEDOID":
        return ConvexGeometryResult(
            system=system,
            status="NOT_AN_ANTIMATROID",
            obstruction=recognized.obstruction,
        )
    full_ground = tuple(range(len(system.ground)))
    if full_ground not in system.feasible_index() or not _union_closed_unchecked(
        system
    ):
        return ConvexGeometryResult(
            system=system,
            status="NOT_AN_ANTIMATROID",
            obstruction="not_full_support_or_union_closed",
        )
    return _antimatroid_to_convex_geometry_unchecked(system)


def convex_geometry_to_antimatroid(
    closed_family: list[tuple[int, ...]], n: int
) -> list[tuple[int, ...]]:
    """Return the complementary feasible family of a convex geometry.

    ``n`` is the ground-set size; each closed set in ``closed_family`` is a
    sorted tuple of ground indices. The feasible family is ``{E\\C : C in F}``.
    """
    ground_set = frozenset(range(n))
    return [tuple(sorted(ground_set - frozenset(c))) for c in closed_family]


def verify_recognize(claim: RecognizeResult) -> bool:
    """Verify a recognition claim against its retained feasible system."""

    try:
        return recognize(claim.system) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def verify_rank_profile(claim: RankResult) -> bool:
    """Verify a rank claim against its retained system and subset."""

    try:
        return rank_profile(claim.system, claim.subset) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def verify_bases_profile(claim: BasesResult) -> bool:
    """Verify a basis profile against its retained feasible system."""

    try:
        return bases_profile(claim.system, claim.subset) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def verify_basic_word_profile(claim: BasicWordProfileResult) -> bool:
    """Verify a basic-word claim against its retained system and word."""

    try:
        return basic_word_outcome(claim.system, claim.word) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def verify_convex_geometry_profile(claim: ConvexGeometryResult) -> bool:
    """Verify a convex-geometry profile against its retained feasible system."""

    try:
        return convex_geometry_profile(claim.system) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False
