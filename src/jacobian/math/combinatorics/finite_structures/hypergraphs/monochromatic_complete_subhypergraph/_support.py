"""Color-specific vertex support and exact cardinality shortcuts."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True, slots=True)
class ColorSupport:
    degrees: Mapping[str, int]
    edge_count: int

    def target_count(
        self, source_uniformity: int, target_uniformity: int
    ) -> int | None:
        """Count targets from color incidence when it decides completeness."""
        vertex_count = len(self.degrees)
        required = comb(target_uniformity, source_uniformity)
        if vertex_count < target_uniformity or self.edge_count < required:
            return 0
        if self.edge_count == comb(vertex_count, source_uniformity):
            return comb(vertex_count, target_uniformity)
        # Every target would have to use all the color's edges. Their union
        # is the entire support, which is larger than any target.
        if self.edge_count == required:
            return 0
        if vertex_count == target_uniformity + 1:
            # Deleting one vertex leaves a complete target exactly when every
            # missing edge was incident to that vertex.
            missing = comb(vertex_count, source_uniformity) - self.edge_count
            maximum_degree = comb(vertex_count - 1, source_uniformity - 1)
            return sum(
                maximum_degree - degree == missing for degree in self.degrees.values()
            )
        return None


def color_supports(
    edges: Iterable[tuple[int, Iterable[str]]],
) -> dict[int, ColorSupport]:
    degrees: defaultdict[int, Counter[str]] = defaultdict(Counter)
    counts: Counter[int] = Counter()
    for color, members in edges:
        degrees[color].update(members)
        counts[color] += 1
    return {color: ColorSupport(row, counts[color]) for color, row in degrees.items()}
