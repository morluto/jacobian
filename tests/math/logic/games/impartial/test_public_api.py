"""Required public API for jacobian.math.logic.games.impartial."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic.games import impartial as impartial_games
from jacobian.math.logic.games.impartial import values


def test_required_public_api_symbols() -> None:
    expected = (
        "GameMove",
        "GrundyAnalysis",
        "ImpartialGame",
        "NimPosition",
        "SubtractionGrundyAnalysis",
        "birthdays",
        "grundy_classes",
        "grundy_table",
        "mex",
        "nim_options",
        "nim_sum",
        "outcome_profile",
        "position_grundy",
        "subtraction_game",
        "subtraction_grundy_prefix",
        "verify_disjunctive_sum",
        "verify_outcome_profile",
    )
    assert_public_exports(impartial_games, expected)


def test_nim_option_rows_are_not_public_canonical_values() -> None:
    """Option rows are context-dependent and stay behind the result boundary."""
    assert "NimOption" not in values.__all__
    assert "NimOption" not in impartial_games.__all__
