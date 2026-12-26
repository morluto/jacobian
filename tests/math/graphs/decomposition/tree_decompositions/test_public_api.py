"""Required public API for jacobian.math.graphs.decomposition.tree_decompositions."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.graphs.decomposition import tree_decompositions


def test_required_public_api_symbols() -> None:
    expected = (
        "TreeDecomposition",
        "adhesions",
        "bag_intersection_graph",
        "reroot",
        "restrict",
        "verify_adhesions",
        "verify_bag_intersection_graph",
        "verify_reroot",
        "verify_vertex_occurrences",
        "verify_width",
        "vertex_occurrences",
        "width",
    )
    assert_public_exports(tree_decompositions, expected)
