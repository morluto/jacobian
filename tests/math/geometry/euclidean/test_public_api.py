"""Required public API for ``jacobian.math.geometry.euclidean``."""

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.geometry import euclidean


def test_required_public_api_symbols() -> None:
    expected = (
        "Triangle",
        "angles_equal",
        "squared_segment_ratio",
        "triangles_similar",
        "verify_angle_equality",
        "verify_triangle_similarity",
    )

    assert_public_exports(euclidean, expected)
