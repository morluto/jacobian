"""Required public API for jacobian.math.logic.languages.regular."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic.languages import regular as regular_languages


def test_required_public_api_symbols() -> None:
    expected = (
        "DFA",
        "NFA",
        "AutomatonTransition",
        "DFATransition",
        "FiniteLabeledAutomaton",
        "NFATransition",
        "SymbolParikhCell",
        "SymbolParikhProfileResult",
        "TransitionParikhCell",
        "TransitionParikhProfile",
        "count_accepted_words",
        "dfa_complement",
        "dfa_equivalence",
        "dfa_run",
        "dfa_subsequential_image",
        "dfa_subsequential_preimage",
        "dfa_transition_carrier",
        "nfa_membership",
        "nfa_subsequential_image",
        "symbol_parikh_profile",
        "transition_parikh_profile",
        "verify_accepted_word_count",
        "verify_dfa_run",
        "verify_transition_parikh_profile",
    )
    assert_public_exports(regular_languages, expected)
