"""Required public API for jacobian.math.logic.term_rewriting."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic import term_rewriting


def test_required_public_api_symbols() -> None:
    expected = (
        "CriticalOverlapCandidate",
        "CriticalPair",
        "CriticalPairProfile",
        "RankedSignature",
        "RewriteApplication",
        "RewriteRule",
        "RewriteStepSelection",
        "Substitution",
        "Term",
        "apply_substitution",
        "critical_pairs",
        "critical_pairs_result",
        "match",
        "matching_result",
        "normal_form",
        "normal_form_result",
        "rewrite_step_result",
        "rewrite_steps",
        "selected_rewrite_step",
        "substitution_result",
        "term_at_position",
        "unification_result",
        "unify",
    )
    assert_public_exports(term_rewriting, expected)
