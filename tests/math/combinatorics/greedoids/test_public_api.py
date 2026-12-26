"""Required public API for jacobian.math.combinatorics.greedoids."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.combinatorics import greedoids


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteFeasibleSetSystem",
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
    )
    assert_public_exports(greedoids, expected)
