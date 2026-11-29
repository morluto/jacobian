"""Source-bound witness checks and small exact hypergraph threshold decisions."""

from __future__ import annotations

from enum import Enum, auto
from itertools import combinations
from math import comb
from typing import TYPE_CHECKING

from jacobian._execution import request_checkpoint

if TYPE_CHECKING:
    from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
        FiniteHypergraph,
    )

_MAX_EXACT_ORDER = 14
_MAX_THRESHOLD_WORK = 100_000


class _ThresholdEvidence(Enum):
    LARGER_WITNESS_EXISTS = auto()
    NO_LARGER_WITNESS = auto()
    REQUIRES_SOLVER = auto()


def _is_independent(source: FiniteHypergraph, witness: set[str]) -> bool:
    return not any(
        all(vertex in witness for vertex in members) for _, members in source.edges
    )


def _singleton_exclusions(source: FiniteHypergraph) -> set[str]:
    return {members[0] for _, members in source.edges if len(members) == 1}


def _independence_upper_bound(source: FiniteHypergraph) -> int:
    return len(source.vertices) - len(_singleton_exclusions(source))


def _claim_validation_work(source: FiniteHypergraph) -> int:
    return (
        len(source.vertices)
        + 3 * sum(len(members) for _, members in source.edges)
        + _MAX_THRESHOLD_WORK
    )


def _check_for_larger_witness(
    source: FiniteHypergraph, bound: int
) -> _ThresholdEvidence:
    excluded = _singleton_exclusions(source)
    active = tuple(vertex for vertex in source.vertices if vertex not in excluded)
    threshold = bound + 1
    if threshold > len(active):
        return _ThresholdEvidence.NO_LARGER_WITNESS
    relevant = tuple(
        members
        for _, members in source.edges
        if len(members) <= threshold
        and not any(vertex in excluded for vertex in members)
    )
    if not relevant:
        return _ThresholdEvidence.LARGER_WITNESS_EXISTS
    if len(active) > _MAX_EXACT_ORDER:
        return _ThresholdEvidence.REQUIRES_SOLVER
    vertex_bit = {vertex: 1 << index for index, vertex in enumerate(active)}
    masks = {sum(vertex_bit[vertex] for vertex in members) for members in relevant}
    work = comb(len(active), threshold) * (threshold + len(masks))
    if work > _MAX_THRESHOLD_WORK:
        return _ThresholdEvidence.REQUIRES_SOLVER
    for index, choice in enumerate(combinations(vertex_bit.values(), threshold)):
        if index % 128 == 0:
            request_checkpoint("during hypergraph independence claim validation")
        selected = sum(choice)
        if not any(edge & selected == edge for edge in masks):
            return _ThresholdEvidence.LARGER_WITNESS_EXISTS
    return _ThresholdEvidence.NO_LARGER_WITNESS
