"""Small oriented diagrams shared across link operations."""

from jacobian.math.topology.links import (
    LinkCrossing,
    OrientedDiagramArc,
    OrientedLinkDiagram,
)


def negative_hopf() -> OrientedLinkDiagram:
    return OrientedLinkDiagram(
        crossings=(
            LinkCrossing(
                crossing_id="c0",
                half_edges=("a0", "b0", "a1", "b1"),
                over_pair=(0, 2),
                under_pair=(1, 3),
                sign=-1,
            ),
            LinkCrossing(
                crossing_id="c1",
                half_edges=("a2", "b2", "a3", "b3"),
                over_pair=(0, 2),
                under_pair=(1, 3),
                sign=-1,
            ),
        ),
        arcs=(
            OrientedDiagramArc(tail="a1", head="b2"),
            OrientedDiagramArc(tail="a3", head="b0"),
            OrientedDiagramArc(tail="b1", head="a2"),
            OrientedDiagramArc(tail="b3", head="a0"),
        ),
    )


def negative_curl(crossing_id: str = "c0") -> OrientedLinkDiagram:
    return OrientedLinkDiagram(
        crossings=(
            LinkCrossing(
                crossing_id=crossing_id,
                half_edges=("h0", "h1", "h2", "h3"),
                over_pair=(0, 2),
                under_pair=(1, 3),
                sign=-1,
            ),
        ),
        arcs=(
            OrientedDiagramArc(tail="h0", head="h3"),
            OrientedDiagramArc(tail="h1", head="h2"),
        ),
    )
