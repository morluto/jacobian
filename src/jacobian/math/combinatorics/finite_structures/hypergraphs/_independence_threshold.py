"""Source clauses for cardinality thresholds of hypergraph independent sets."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from jacobian.math.logic._cardinality_clauses import proof_clause_axis, totalizer_floor

if TYPE_CHECKING:
    from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
        FiniteHypergraph,
    )


def _incidence_order(
    order: int, hyperedges: tuple[tuple[int, ...], ...]
) -> tuple[int, ...]:
    """Put strongly related atoms near one another in the cardinality tree."""
    adjacent: list[Counter[int]] = [Counter() for _ in range(order + 1)]
    for edge in hyperedges:
        for left, right in combinations(edge, 2):
            adjacent[left][right] += 1
            adjacent[right][left] += 1
    seen: set[int] = set()

    def visit(atom: int) -> Iterator[int]:
        seen.add(atom)
        yield atom
        for other in sorted(adjacent[atom], key=lambda v: (-adjacent[atom][v], v)):
            if other not in seen:
                yield from visit(other)

    return tuple(
        related
        for start in range(1, order + 1)
        if start not in seen
        for related in visit(start)
    )


@dataclass(frozen=True, slots=True)
class IndependenceThresholdPlan:
    """Reusable exclusions and source variable order for one admitted hypergraph."""

    exclusions: tuple[tuple[int, ...], ...]
    atoms: tuple[int, ...]

    @classmethod
    def from_source(cls, source: "FiniteHypergraph") -> "IndependenceThresholdPlan":
        indices = {vertex: i for i, vertex in enumerate(source.vertices, start=1)}
        # Shared memberships are one constraint even if multiple names refer to them.
        edges = tuple(
            dict.fromkeys(tuple(indices[v] for v in group) for _, group in source.edges)
        )
        exclusions = tuple(tuple(-index for index in edge) for edge in edges)
        # Co-incidence influences auxiliary variable order only. Each source
        # clause still excludes exactly one complete hyperedge.
        return cls(exclusions, _incidence_order(len(indices), edges))

    def cnf(self, threshold: int) -> tuple[dict[int, int], tuple[tuple[int, ...], ...]]:
        if threshold > len(self.atoms):
            return {}, ((),)
        cardinality, target, _ = totalizer_floor(
            self.atoms, threshold, len(self.atoms) + 1
        )
        return proof_clause_axis([*self.exclusions, *cardinality, (target,)])
