"""Required public API for jacobian.math.logic.automata.tree."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.logic.automata import tree as tree_automata


def test_required_public_api_symbols() -> None:
    expected = (
        "AcceptedTreeHeightProfileResult",
        "BottomUpTreeAutomaton",
        "CompleteDeterministicBottomUpTreeAutomaton",
        "DeterministicBottomUpTreeAutomaton",
        "FiniteTreeContext",
        "NondeterministicRunCountsResult",
        "RankedTree",
        "RankedTreePositionsResult",
        "RankedTreeSubtreeResult",
        "ReachableStateProfile",
        "RegularTreeGrammar",
        "RegularTreeProduction",
        "TreeAutomatonBooleanProductResult",
        "TreeAutomatonComplementResult",
        "TreeAutomatonCompletionResult",
        "TreeAutomatonMinimizeResult",
        "TreeAutomatonToRegularTreeGrammarResult",
        "TreeAutomatonTransition",
        "TreeContextFrame",
        "TreeContextPlugResult",
        "TreeContextStateMapResult",
        "TreeContextTransformation",
        "TreeContextTransformationMonoidResult",
        "TreeLanguageProfile",
        "accepted_tree_count",
        "accepted_tree_height_profile",
        "boolean_product_tree_automata",
        "complement_tree_automaton",
        "complete_deterministic_tree_automaton",
        "deterministic_tree_automaton_state_algebra",
        "determinize_tree_automaton",
        "map_tree_context_states",
        "minimize_tree_automaton",
        "nondeterministic_run_counts",
        "plug_tree_context_operation",
        "ranked_tree_positions",
        "ranked_tree_subtree",
        "reachable_state_profile",
        "regular_tree_grammar_to_automaton",
        "run_tree_automaton",
        "tree_automaton_to_regular_tree_grammar",
        "tree_context_transformation_monoid",
        "tree_language_profile",
        "trim_tree_automaton",
        "verify_accepted_tree_count",
        "verify_determinization",
        "verify_reachable_state_profile",
        "verify_tree_run",
        "verify_trim_tree_automaton",
    )
    assert_public_exports(tree_automata, expected)
