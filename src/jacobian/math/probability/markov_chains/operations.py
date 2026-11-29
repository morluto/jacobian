"""Markov chain operations backed by SymPy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.matrices.values import RationalMatrix
from jacobian.math.probability.markov_chains._models import (
    MAX_MIXING_STEPS,
    CommunicatingClassesResult,
    ErgodicDecisionResult,
    ExtremeStationaryDistribution,
    MixingTimeResult,
    StationaryDistributionResult,
)
from jacobian.math.probability.markov_chains.values import (
    MAX_STATIONARY_STATES,
    TransitionMatrixAdmissionError,
    _decimal_digits,
    _TransitionMatrix,
    as_transition_matrix,
    require_stationary_distribution_admission,
    require_transition_matrix,
)

__all__ = [
    "MixingTimeSearchResult",
    "communicating_classes",
    "ergodic_decision",
    "ergodic_properties",
    "mixing_time_result",
    "stationary_distribution",
    "stationary_distribution_extremes",
    "stationary_distribution_result",
    "verify_ergodic_decision",
    "verify_stationary_distribution_result",
]


@dataclass(frozen=True, slots=True)
class MixingTimeSearchResult:
    mixing_time: int | None
    steps_examined: int
    max_total_variation_distance: Fraction


def _admit_supplied_stationary(
    matrix: _TransitionMatrix,
    stationary: tuple[Fraction, ...],
) -> None:
    dimension = len(matrix)
    if not isinstance(stationary, Sequence) or len(stationary) != dimension:
        _reject(
            ("stationary",),
            "mixing_stationary_length_mismatch",
            "supplied stationary vector must have one entry per state",
        )
    if any(type(value) not in (int, Fraction) for value in stationary):
        _reject(
            ("stationary",),
            "mixing_stationary_not_exact",
            "supplied stationary probabilities must be exact rationals",
        )
    # Clearing all transition denominators makes every rooted-tree weight an
    # integer. Their total bounds every reduced stationary denominator. There
    # are at most n**n rooted directed trees and each weight is at most one.
    denominator_bits = dimension * dimension.bit_length() + sum(
        value.denominator.bit_length() for row in matrix for value in row
    )
    if any(value.denominator.bit_length() > denominator_bits for value in stationary):
        _reject(
            ("stationary",),
            "mixing_stationary_height_inconsistent",
            "supplied denominator exceeds the ergodic chain's stationary bound",
        )
    if any(not 0 <= value <= 1 for value in stationary) or sum(stationary) != 1:
        _reject(
            ("stationary",),
            "mixing_stationary_not_probability",
            "supplied stationary vector must be nonnegative and sum to one",
        )
    for target in range(dimension):
        if (
            sum(
                stationary[source] * matrix[source][target]
                for source in range(dimension)
            )
            != stationary[target]
        ):
            _reject(
                ("stationary",),
                "mixing_stationary_not_invariant",
                "supplied vector is not stationary: pi P must equal pi",
            )


def _search_mixing_steps(
    matrix: _TransitionMatrix,
    stationary: tuple[Fraction, ...],
    epsilon: Fraction,
    max_steps: int,
    *,
    transition: Any | None = None,
) -> MixingTimeSearchResult:
    """Return the first exact worst-case epsilon-mixing step within the bound."""
    from jacobian.math.probability.markov_chains._flint import mixing_time_search

    mixing_time, steps_examined, distance = mixing_time_search(
        matrix,
        stationary,
        epsilon,
        max_steps,
        transition=transition,
    )
    return MixingTimeSearchResult(mixing_time, steps_examined, distance)


def mixing_time(
    matrix: RationalMatrix,
    stationary: tuple[Fraction, ...],
    epsilon: Fraction,
    max_steps: int,
) -> MixingTimeSearchResult:
    """Return the first exact worst-case mixing step for a canonical matrix."""

    native = as_transition_matrix(matrix)
    _admit_transition_matrix(native)
    _admit_mixing_inputs(native, epsilon, max_steps)
    irreducible, aperiodic = _ergodic_properties(native)
    if not (irreducible and aperiodic):
        _reject(
            ("matrix",),
            "mixing_not_ergodic",
            "mixing time requires an irreducible aperiodic chain",
        )
    _admit_supplied_stationary(native, stationary)
    _admit_mixing_height(native, max_steps)
    return _search_mixing_steps(native, stationary, epsilon, max_steps)


def _closed_communicating_classes(
    matrix: _TransitionMatrix,
) -> tuple[tuple[int, ...], ...]:
    """Decompose an admitted carrier once in bounded quadratic support work."""

    import networkx as nx

    n = len(matrix)
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(
        (source, target)
        for source, row in enumerate(matrix)
        for target, value in enumerate(row)
        if value != 0
    )
    closed_classes = sorted(
        (
            tuple(sorted(component))
            for component in nx.strongly_connected_components(graph)
            if not any(
                target not in component
                for source in component
                for target in graph.successors(source)
            )
        ),
        key=lambda component: component,
    )
    return tuple(closed_classes)


def _stationary_distribution_extremes(
    matrix: _TransitionMatrix,
    closed_classes: tuple[tuple[int, ...], ...],
    *,
    transition: Any | None = None,
) -> list[tuple[tuple[int, ...], tuple[Fraction, ...]]]:
    """Solve the admitted classes and embed their vectors in source order."""

    n = len(matrix)
    extremes: list[tuple[tuple[int, ...], tuple[Fraction, ...]]] = []
    from jacobian.math.probability.markov_chains._flint import solve_stationary_class

    for closed_class in closed_classes:
        local = solve_stationary_class(matrix, closed_class, transition=transition)
        distribution = [Fraction(0)] * n
        for index, state in enumerate(closed_class):
            distribution[state] = local[index]
        extremes.append(
            (
                closed_class,
                tuple(distribution),
            )
        )
    return extremes


def stationary_distribution_extremes(
    matrix: RationalMatrix,
) -> list[tuple[tuple[int, ...], tuple[Fraction, ...]]]:
    """Return one normalized stationary vector for every closed class."""

    native = as_transition_matrix(matrix)
    closed_classes = _admit_stationary(native)
    return _stationary_distribution_extremes(native, closed_classes)


def stationary_distribution(
    matrix: RationalMatrix,
) -> tuple[Fraction, ...]:
    """Return the unique stationary distribution, rejecting non-unique chains."""

    native = as_transition_matrix(matrix)
    closed_classes = _admit_stationary(native)
    extremes = _stationary_distribution_extremes(native, closed_classes)
    if len(extremes) != 1:
        raise ValueError(
            "the Markov chain does not have a unique stationary distribution"
        )
    return extremes[0][1]


def _ergodic_properties(matrix: _TransitionMatrix) -> tuple[bool, bool]:
    import networkx as nx

    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(range(len(matrix)))
    graph.add_edges_from(
        (source, target)
        for source, row in enumerate(matrix)
        for target, value in enumerate(row)
        if value != 0
    )
    irreducible = nx.is_strongly_connected(graph)
    aperiodic = all(
        nx.is_aperiodic(graph.subgraph(component))
        for component in nx.strongly_connected_components(graph)
    )
    return irreducible, aperiodic


def ergodic_properties(matrix: RationalMatrix) -> tuple[bool, bool]:
    """Return whether a finite exact transition matrix is irreducible and aperiodic."""

    native = as_transition_matrix(matrix)
    _admit_transition_matrix(native)
    return _ergodic_properties(native)


_MAX_MIXING_COMPONENT_DIGITS = 32
_MIXING_RESULT_DIGIT_RESERVE = 1_024


def _reject(location: tuple[str | int, ...], code: str, message: str) -> None:
    raise OperationDomainValidationError(
        location=location, code=f"markov_chain.{code}", message=message
    )


def _admit_transition_matrix(matrix: _TransitionMatrix) -> None:
    try:
        require_transition_matrix(matrix)
    except TransitionMatrixAdmissionError as exc:
        _reject(exc.location, exc.reason, str(exc))


def _admit_stationary(matrix: _TransitionMatrix) -> tuple[tuple[int, ...], ...]:
    closed_classes: tuple[tuple[int, ...], ...] = ()
    try:
        require_transition_matrix(matrix, maximum_states=MAX_STATIONARY_STATES)
        if any(
            max(_decimal_digits(value.numerator), _decimal_digits(value.denominator))
            > MAX_CANONICAL_RATIONAL_DIGITS
            for row in matrix
            for value in row
        ):
            _reject(
                ("matrix",),
                "stationary_source_height_exceeds_bound",
                "stationary source probabilities exceed the "
                f"{MAX_CANONICAL_RATIONAL_DIGITS}-digit canonical bound",
            )
        closed_classes = _closed_communicating_classes(matrix)
        require_stationary_distribution_admission(matrix, closed_classes)
    except TransitionMatrixAdmissionError as exc:
        _reject(exc.location, exc.reason, str(exc))
    return closed_classes


def _admit_mixing_inputs(
    matrix: _TransitionMatrix,
    epsilon: Fraction,
    max_steps: int,
) -> None:
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_MIXING_STEPS:
        _reject(
            ("max_steps",),
            "mixing_steps_out_of_range",
            f"max_steps must be an integer between 1 and {MAX_MIXING_STEPS}",
        )
    if type(epsilon) not in (int, Fraction):
        _reject(
            ("epsilon",),
            "mixing_epsilon_not_exact",
            "epsilon must be an exact rational",
        )
    if not 0 < epsilon <= 1:
        _reject(
            ("epsilon",),
            "mixing_epsilon_out_of_range",
            "epsilon must lie in (0, 1]",
        )
    values = (epsilon, *(item for row in matrix for item in row))
    if any(
        max(_decimal_digits(value.numerator), _decimal_digits(value.denominator))
        > _MAX_MIXING_COMPONENT_DIGITS
        for value in values
    ):
        _reject(
            ("matrix",),
            "mixing_component_digits_exceed_limit",
            "mixing-time rational components support at most "
            f"{_MAX_MIXING_COMPONENT_DIGITS} digits",
        )


def _admit_mixing_height(matrix: _TransitionMatrix, max_steps: int) -> None:
    matrix_digits = max(
        max(_decimal_digits(value.numerator), _decimal_digits(value.denominator))
        for row in matrix
        for value in row
    )
    state_count = len(matrix)
    height = matrix_digits * (state_count**3 + max_steps * state_count**2)
    if height > MAX_CANONICAL_RATIONAL_DIGITS - _MIXING_RESULT_DIGIT_RESERVE:
        _reject(
            ("matrix",),
            "mixing_result_height_exceeds_bound",
            "mixing-time matrix height and max_steps can exceed the exact rational result bound",
        )


def _derive_communicating_classes(
    matrix: _TransitionMatrix,
) -> tuple[tuple[tuple[tuple[int, ...], bool], ...], tuple[int, ...]]:
    """Derive the canonical SCC partition in bounded quadratic graph work."""

    import networkx as nx

    dimension = len(matrix)
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(range(dimension))
    graph.add_edges_from(
        (source, target)
        for source in range(dimension)
        for target in range(dimension)
        if matrix[source][target] > 0
    )
    sccs = list(nx.strongly_connected_components(graph))
    condensation = nx.condensation(graph, sccs)
    classes: list[tuple[tuple[int, ...], bool]] = []
    state_class = [0] * dimension
    for class_index, scc_node in enumerate(nx.topological_sort(condensation)):
        states_set = sccs[scc_node]
        states = tuple(sorted(states_set))
        is_closed = not any(
            target not in states_set and matrix[source][target] > 0
            for source in states
            for target in range(dimension)
        )
        classes.append((states, is_closed))
        for state in states:
            state_class[state] = class_index
    return tuple(classes), tuple(state_class)


def mixing_time_result(
    matrix: RationalMatrix,
    epsilon: Fraction,
    max_steps: int,
) -> MixingTimeResult:
    """Compute a bounded exact mixing result for a canonical matrix value."""

    native = as_transition_matrix(matrix)
    _admit_transition_matrix(native)
    _admit_mixing_inputs(native, epsilon, max_steps)
    irreducible, aperiodic = _ergodic_properties(native)
    if not (irreducible and aperiodic):
        return MixingTimeResult(
            status="NOT_ERGODIC",
            epsilon=CanonicalRational.from_fraction(epsilon),
            max_steps=max_steps,
            steps_examined=0,
        )
    _admit_mixing_height(native, max_steps)
    from jacobian.math.probability.markov_chains._flint import (
        solve_stationary_class,
        transition_matrix_to_flint,
    )

    transition = transition_matrix_to_flint(native)
    # Irreducibility gives a single closed class containing every state.
    stationary = solve_stationary_class(
        native, tuple(range(len(native))), transition=transition
    )
    outcome = _search_mixing_steps(
        native,
        stationary,
        epsilon,
        max_steps,
        transition=transition,
    )
    distance = CanonicalRational.from_integer_ratio(
        outcome.max_total_variation_distance.numerator,
        outcome.max_total_variation_distance.denominator,
    )
    return MixingTimeResult(
        status="FOUND" if outcome.mixing_time is not None else "BOUND_EXCEEDED",
        epsilon=CanonicalRational.from_fraction(epsilon),
        max_steps=max_steps,
        steps_examined=outcome.steps_examined,
        mixing_time=outcome.mixing_time,
        max_total_variation_distance=distance,
    )


def stationary_distribution_result(
    matrix: RationalMatrix,
) -> StationaryDistributionResult:
    """Compute the complete stationary family for a canonical matrix value."""

    native = as_transition_matrix(matrix)
    closed_classes = _admit_stationary(native)
    extremes = _stationary_distribution_extremes(native, closed_classes)
    return StationaryDistributionResult._from_kernel(
        transition_matrix=matrix,
        extreme_distributions=tuple(
            ExtremeStationaryDistribution(
                closed_class=closed_class,
                distribution=tuple(
                    CanonicalRational.from_integer_ratio(
                        value.numerator, value.denominator
                    )
                    for value in distribution
                ),
            )
            for closed_class, distribution in extremes
        ),
        unique=len(extremes) == 1,
    )


def ergodic_decision(matrix: RationalMatrix) -> ErgodicDecisionResult:
    """Decide ergodicity for a canonical exact transition matrix value."""

    native = as_transition_matrix(matrix)
    _admit_transition_matrix(native)
    irreducible, aperiodic = _ergodic_properties(native)
    return ErgodicDecisionResult(
        matrix=matrix,
        is_ergodic=irreducible and aperiodic,
        is_irreducible=irreducible,
        is_aperiodic=aperiodic,
    )


def verify_ergodic_decision(claim: ErgodicDecisionResult) -> bool:
    """Check the decision relation against the retained transition matrix."""

    return ergodic_decision(claim.matrix) == claim


def verify_stationary_distribution_result(
    claim: StationaryDistributionResult,
) -> bool:
    """Check stationary vectors and closed classes against their source matrix."""
    try:
        return stationary_distribution_result(claim.transition_matrix) == claim
    except (OperationDomainValidationError, TypeError, ValueError):
        return False


def communicating_classes(matrix: RationalMatrix) -> CommunicatingClassesResult:
    """Decompose a canonical Markov matrix into communicating classes."""

    native = as_transition_matrix(matrix)
    _admit_transition_matrix(native)
    classes, state_class = _derive_communicating_classes(native)
    return CommunicatingClassesResult._from_kernel(
        transition_matrix=matrix,
        classes=classes,
        state_class=state_class,
    )
