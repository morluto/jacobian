"""Color-specific vertex support and exact cardinality shortcuts."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True, slots=True)
class ColorSupport:
    vertices: frozenset[str]
    edge_count: int

    def target_count(
        self, source_uniformity: int, target_uniformity: int
    ) -> int | None:
        """Count targets when the support alone decides completeness."""
        vertex_count = len(self.vertices)
        required = comb(target_uniformity, source_uniformity)
        if vertex_count < target_uniformity or self.edge_count < required:
            return 0
        if self.edge_count == comb(vertex_count, source_uniformity):
            return comb(vertex_count, target_uniformity)
        # Every target would have to use all the color's edges. Their union
        # is the entire support, which is larger than any target.
        if self.edge_count == required:
            return 0
        return None


def color_supports(
    edges: Iterable[tuple[int, Iterable[str]]],
) -> dict[int, ColorSupport]:
    vertices: dict[int, set[str]] = {}
    counts: dict[int, int] = {}
    for color, members in edges:
        vertices.setdefault(color, set()).update(members)
        counts[color] = counts.get(color, 0) + 1
    return {
        color: ColorSupport(frozenset(support), counts[color])
        for color, support in vertices.items()
    }
