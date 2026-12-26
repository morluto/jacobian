"""Required public API for jacobian.math.topology.combinatorial_maps."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.topology import combinatorial_maps


def test_required_public_api_symbols() -> None:
    expected = (
        "FacialWalk",
        "FiniteCombinatorialMap",
        "check_multigraph_embedding",
        "check_orientable_embedding",
        "check_signed_embedding",
        "connected_components",
        "connected_components_vertices",
        "dual_map",
        "euler_characteristic",
        "face_orbits",
        "find_rotation_system",
        "minimum_orientable_genus",
        "orientable_genus",
        "orientation_reverse",
        "rotation_successor",
        "verify_dual",
        "verify_minimum_orientable_genus",
        "verify_multigraph_embedding",
        "verify_orientable_embedding",
        "verify_orientation_reverse",
        "verify_rotation_system_find",
        "verify_signed_embedding",
        "verify_vertex_face_incidence",
        "vertex_face_incidence",
    )
    assert_public_exports(combinatorial_maps, expected)
